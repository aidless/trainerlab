"""U2：多进程 DDP 等价性——手动梯度 allreduce 与 DistributedDataParallel 在多步训练下
应给出完全相同的平均梯度、参数更新与优化器状态。

教学要点：DDP 的本质就是在 backward 时对每个参数的梯度做 allreduce(SUM)/world_size。
为了验证的是**真 DDP 的平均**而不是各 rank 重复同一份 batch 的退化情形，每个 rank 吃
自己独有的数据分片（seed 同时依赖 rank 与 step），因此"局部梯度"与"同步后的平均梯度"
必然不同。参考有两层：① 本 rank 局部梯度 → allreduce(SUM)/world_size（对齐集合通信语义）；
② 单进程拼接所有等大分片后的**全局 batch**，不调用任何通信，并独立维护 SGD 参数与 momentum
状态跨步更新——用来核对完整训练轨迹，而不只是某一步的梯度。

进程组由 trainerlab.launch.run_distributed 的 worker 建好（gloo + FileStore），
本模块**不再**调用 init_process_group，也不再依赖任何环境变量。DDP 构造时会把 rank0 的
参数广播到所有 rank，所以两条路径的起点一致由 DDP 本身保证，而不只是靠同 seed。
"""

import copy

import torch
import torch.distributed as dist
import torch.nn as nn

INPUT_DIM = 8
TARGET_DIM = 4
PER_RANK_BATCH = 16


def _tiny_mlp() -> nn.Sequential:
    return nn.Sequential(nn.Linear(INPUT_DIM, 16), nn.ReLU(), nn.Linear(16, TARGET_DIM))


def _rank_shard(rank: int, step: int) -> tuple:
    """生成本 rank 本步独有的数据分片：seed 同时依赖 rank 与 step。"""
    gen = torch.Generator().manual_seed(20240517 + 1009 * rank + step)
    x = torch.randn(PER_RANK_BATCH, INPUT_DIM, generator=gen)
    y = torch.randn(PER_RANK_BATCH, TARGET_DIM, generator=gen)
    return x, y


def _loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((model(x) - y) ** 2).mean()


def _max_abs_diff(left: list, right: list) -> float:
    return max((a - b).abs().max().item() for a, b in zip(left, right))


def _sync_mean_(tensors: list) -> None:
    """就地做 allreduce(SUM) 再除以 world_size——DDP 在 backward 里替我们做的事。"""
    world_size = dist.get_world_size()
    for tensor in tensors:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size


def _local_gradients(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list:
    """本 rank 的局部梯度：独立 autograd 计算，不做任何通信。"""
    grads = torch.autograd.grad(_loss(model, x, y), list(model.parameters()))
    return [g.detach().clone() for g in grads]


def _single_process_gradients(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list:
    """单进程参考：普通 forward/backward，没有任何通信。

    多 rank 时喂进来的是**拼接后的全局 batch**，于是它就是"一个进程吃整个 batch"
    的梯度；world_size=1 时退化为本 rank 自己的 batch。
    """
    probe = copy.deepcopy(model)
    _loss(probe, x, y).backward()
    return [p.grad.detach().clone() for p in probe.parameters()]


def run_ddp_equivalence(
    rank: int,
    world_size: int,
    steps: int = 3,
    lr: float = 0.1,
    momentum: float = 0.9,
) -> dict:
    if not dist.is_initialized():
        raise RuntimeError("进程组未初始化：应由 run_distributed 的 worker 先建组")
    if dist.get_world_size() != world_size or dist.get_rank() != rank:
        raise RuntimeError(
            f"进程组状态与参数不符: rank={rank} world_size={world_size} "
            f"实际 rank={dist.get_rank()} world_size={dist.get_world_size()}"
        )

    # 同 seed → 三条路径同初始化（DDP 构造时还会把 rank0 的参数广播出去）
    torch.manual_seed(42)
    base = _tiny_mlp()
    manual = copy.deepcopy(base)
    full_batch = copy.deepcopy(base)   # 独立全局 batch 模型：只做前向/反向，不通信
    ddp = nn.parallel.DistributedDataParallel(copy.deepcopy(base))

    opt_manual = torch.optim.SGD(manual.parameters(), lr=lr, momentum=momentum)
    opt_full = torch.optim.SGD(full_batch.parameters(), lr=lr, momentum=momentum)
    opt_ddp = torch.optim.SGD(ddp.parameters(), lr=lr, momentum=momentum)

    data_fingerprints = []
    local_vs_synced_gap = []
    grad_err_manual = []
    grad_err_ddp = []
    grad_err_full_batch = []
    full_batch_param_errs = []
    full_batch_state_errs = []
    param_errs = []
    update_errs = []
    update_norms = []
    state_errs = []
    # 独立重建 momentum 递推：buf_k = momentum*buf_{k-1} + g_k（PyTorch SGD 无 dampening）
    first_step_buffers = None
    momentum_recurrence_err = None
    momentum_naive_gap = None

    for step in range(steps):
        x, y = _rank_shard(rank, step)
        data_fingerprints.append(float(x.sum() + y.sum()))

        # 参考梯度：本 rank 局部梯度 → allreduce(SUM)/world_size
        local_grads = _local_gradients(ddp.module, x, y)
        synced_grads = [g.clone() for g in local_grads]
        _sync_mean_(synced_grads)
        local_vs_synced_gap.append(_max_abs_diff(local_grads, synced_grads))
        # 单进程全局 batch 参考：把各 rank 本步的分片按 rank 顺序拼起来，一个进程算梯度。
        # 各 rank 分片等大（PER_RANK_BATCH），所以"各 rank 局部均值的平均"与"全局 batch 的
        # 均值"是同一个数；若分片大小不等就需要按样本数加权，本仓不处理那种情形。
        shards = [_rank_shard(r, step) for r in range(world_size)]
        global_x = torch.cat([sx for sx, _ in shards], dim=0)
        global_y = torch.cat([sy for _, sy in shards], dim=0)
        full_grads = _single_process_gradients(ddp.module, global_x, global_y)

        # 独立全局 batch 模型：同一全局 batch 上自己 backward + step，跨步累积 momentum
        opt_full.zero_grad(set_to_none=True)
        _loss(full_batch, global_x, global_y).backward()
        opt_full.step()

        # 路径 A：手动 allreduce(SUM)/N
        opt_manual.zero_grad(set_to_none=True)
        _loss(manual, x, y).backward()
        _sync_mean_([p.grad for p in manual.parameters()])
        grad_err_manual.append(
            _max_abs_diff([p.grad for p in manual.parameters()], synced_grads)
        )

        # 路径 B：DDP 包装（backward 时自动平均梯度）
        opt_ddp.zero_grad(set_to_none=True)
        _loss(ddp, x, y).backward()
        grad_err_ddp.append(
            _max_abs_diff([p.grad for p in ddp.parameters()], synced_grads)
        )
        grad_err_full_batch.append(
            _max_abs_diff([p.grad for p in ddp.parameters()], full_grads)
        )

        # 一步更新：带 momentum 的 SGD，优化器状态也要跟着走
        prev_manual = [p.detach().clone() for p in manual.parameters()]
        prev_ddp = [p.detach().clone() for p in ddp.parameters()]
        manual_grads_used = [p.grad.detach().clone() for p in manual.parameters()]
        opt_manual.step()
        opt_ddp.step()

        # 参数/更新量/优化器状态的比较只在 rank0 上做（不跨 rank 比张量）
        if rank == 0:
            param_errs.append(
                _max_abs_diff(list(manual.parameters()), list(ddp.parameters()))
            )
            update_errs.append(
                _max_abs_diff(
                    [p - q for p, q in zip(manual.parameters(), prev_manual)],
                    [p - q for p, q in zip(ddp.parameters(), prev_ddp)],
                )
            )
            full_batch_param_errs.append(
                _max_abs_diff(list(manual.parameters()), list(full_batch.parameters()))
            )
            full_batch_state_errs.append(
                _max_abs_diff(
                    [opt_manual.state[p]["momentum_buffer"] for p in manual.parameters()],
                    [opt_full.state[p]["momentum_buffer"] for p in full_batch.parameters()],
                )
            )
            update_norms.append(
                max(
                    (p - q).norm().item()
                    for p, q in zip(manual.parameters(), prev_manual)
                )
            )
            state_errs.append(
                _max_abs_diff(
                    [
                        opt_manual.state[p]["momentum_buffer"]
                        for p in manual.parameters()
                    ],
                    [opt_ddp.state[p]["momentum_buffer"] for p in ddp.parameters()],
                )
            )
            # 多步状态是否真的从上一部带过来：buf1 必须等于 momentum*buf0 + g1
            if step == 0:
                first_step_buffers = [
                    opt_manual.state[p]["momentum_buffer"].detach().clone()
                    for p in manual.parameters()
                ]
            elif step == 1:
                actual_buffers = [
                    opt_manual.state[p]["momentum_buffer"]
                    for p in manual.parameters()
                ]
                momentum_recurrence_err = _max_abs_diff(
                    actual_buffers,
                    [
                        momentum * b + g
                        for b, g in zip(first_step_buffers, manual_grads_used)
                    ],
                )
                # 若状态没有累积（buf1 就等于当前梯度），这个差值会掉到 0
                momentum_naive_gap = _max_abs_diff(actual_buffers, manual_grads_used)

    # 参数/更新/状态的比较全部在 rank0 本地完成；跨进程只回传标量误差与指纹，
    # 不比较任何跨 rank 的张量（各 rank 的梯度则由各 rank 自己的误差独立验证）。
    result = {
        "rank": rank,
        "world_size": world_size,
        "steps": steps,
        "data_fingerprints": data_fingerprints,
        "local_vs_synced_gap": local_vs_synced_gap,
        "grad_err_manual": grad_err_manual,
        "grad_err_ddp": grad_err_ddp,
        "grad_err_full_batch": grad_err_full_batch,
    }
    if rank == 0:
        result.update(
            {
                "param_errs": param_errs,
                "update_errs": update_errs,
                "update_norms": update_norms,
                "state_errs": state_errs,
                "full_batch_param_errs": full_batch_param_errs,
                "full_batch_state_errs": full_batch_state_errs,
                "momentum_recurrence_err": momentum_recurrence_err,
                "momentum_naive_gap": momentum_naive_gap,
                "momentum_norm": max(
                    opt_manual.state[p]["momentum_buffer"].norm().item()
                    for p in manual.parameters()
                ),
            }
        )
    return result
