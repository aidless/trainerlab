"""U5 ZeRO 分片账本：stage 0/1/2/3 的更新语义与显存/通信字节。

核心主张（可被测试逐步验证）：分片只改变**谁存哪一段**与**搬多少字节**，
不改变数学——每个 stage 的更新结果都与单进程 Adam 逐元素相等。
"""
import torch

OPTIM_BYTES_PER_PARAM = 12       # fp32 master 4 + Adam m/v 各 4


def _flatten(tensors):
    return torch.cat([t.detach().reshape(-1).float() for t in tensors])


def _shard_sizes(total: int, world_size: int) -> list:
    base, rem = divmod(total, world_size)
    return [base + (1 if r < rem else 0) for r in range(world_size)]


def adam_reference(params, grads, state=None, lr: float = 0.1,
                   betas=(0.9, 0.999), eps: float = 1e-8, step: int = 1):
    """单进程 Adam 参考实现（fp32），返回 (新参数列表, {'m','v'} 扁平态)。"""
    flat_p = _flatten(params)
    flat_g = _flatten(grads)
    m = state['m'].clone() if state else torch.zeros_like(flat_p)
    v = state['v'].clone() if state else torch.zeros_like(flat_p)
    m = betas[0] * m + (1 - betas[0]) * flat_g
    v = betas[1] * v + (1 - betas[1]) * flat_g * flat_g
    bias1 = 1 - betas[0] ** step
    bias2 = 1 - betas[1] ** step
    updated = flat_p - lr * (m / bias1) / (torch.sqrt(v / bias2) + eps)
    sizes = [t.numel() for t in params]
    return list(torch.split(updated, sizes)), {'m': m, 'v': v}


def comm_bytes(numel_total: int, stage: int, world_size: int,
               bytes_per_element: int = 4) -> int:
    """每 rank 的梯度/参数通信字节（客户端计数口径）。

    stage 0/1/2：allreduce 梯度 2N + 参数同步 N ⇒ 合计 2N（stage1/2 用 reduce-scatter + all-gather）。
    stage 3：前向 all-gather 参数 N + 反向 all-gather 参数 N + reduce-scatter 梯度 N ⇒ 3N。
    """
    nbytes = numel_total * bytes_per_element
    return (3 if stage >= 3 else 2) * nbytes


def memory_ledger(numel_total: int, world_size: int, stage: int,
                  param_bytes: int = 2, grad_bytes: int = 2) -> dict:
    """每 rank 的静态显存（字节）。"""
    shard = world_size if stage >= 1 else 1
    grad_shard = world_size if stage >= 2 else 1
    param_shard = world_size if stage >= 3 else 1
    return {
        'params': param_bytes * numel_total / param_shard,
        'grads': grad_bytes * numel_total / grad_shard,
        'optimizer': OPTIM_BYTES_PER_PARAM * numel_total / shard,
    }


def zero_step(params, grads, world_size: int, stage: int, lr: float = 0.1,
              betas=(0.9, 0.999), eps: float = 1e-8, step: int = 1) -> dict:
    """模拟 ZeRO 的一次更新：每个 rank 只在自己那段上跑 Adam，再「all-gather」拼回。

    返回 updated（与输入同形状的列表）、comm_bytes、per_rank_state_bytes。
    """
    if world_size < 1:
        raise ValueError('world_size 必须 >= 1')
    flat_p = _flatten(params)
    flat_g = _flatten(grads)
    total = flat_p.numel()
    sizes = _shard_sizes(total, world_size)

    updates = []
    state_bytes = OPTIM_BYTES_PER_PARAM * (max(sizes) if stage >= 1 else total) * 4
    offset = 0
    for r, size in enumerate(sizes):
        p_shard = flat_p[offset:offset + size]
        g_shard = flat_g[offset:offset + size]
        m = torch.zeros_like(p_shard)
        v = torch.zeros_like(p_shard)
        m = betas[0] * m + (1 - betas[0]) * g_shard
        v = betas[1] * v + (1 - betas[1]) * g_shard * g_shard
        bias1 = 1 - betas[0] ** step
        bias2 = 1 - betas[1] ** step
        new_shard = p_shard - lr * (m / bias1) / (torch.sqrt(v / bias2) + eps)
        updates.append(new_shard)
        offset += size

    gathered = torch.cat(updates)
    shapes = [tuple(t.shape) for t in params]
    updated = list(torch.split(gathered, [t.numel() for t in params]))
    updated = [t.reshape(shape) for t, shape in zip(updated, shapes)]
    return {
        'updated': updated,
        'shards': sizes,
        'comm_bytes': comm_bytes(total, stage, world_size),
        'per_rank_state_bytes': state_bytes,
        'stage': stage,
        'world_size': world_size,
    }
