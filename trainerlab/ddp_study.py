"""DDP 默认分桶与按 loss 归一化分母加权的机制实验。"""
import copy
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, ProfilerActivity


def _flat_grad(model):
    return torch.cat([p.grad.detach().flatten() for p in model.parameters()])


def _error(a, b):
    return (a - b).abs().max().item()


def _loss(model, x, y):
    return nn.functional.mse_loss(model(x), y)


def _shard(rank, step, count, width=8):
    gen = torch.Generator().manual_seed(20240517 + 1009 * rank + step)
    return torch.randn(count, width, generator=gen), torch.randn(count, 4, generator=gen)


def _mean_hook(state, bucket):
    # 同步 hook 只做机制观测，不用于通信重叠或耗时比较。
    state['bytes'][-1].append(bucket.buffer().numel() * bucket.buffer().element_size())
    dist.all_reduce(bucket.buffer())
    bucket.buffer().div_(dist.get_world_size())
    future = torch.futures.Future()
    future.set_result(bucket.buffer())
    return future


def run_bucket_study(rank, world_size):
    """固定模型和数据：默认 reducer 与会改变路径的 hook 分开实验，各3步。"""
    torch.set_num_threads(1)
    torch.manual_seed(61)
    base = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512),
                         nn.ReLU(), nn.Linear(512, 4))
    param_bytes = sum(p.numel() * p.element_size() for p in base.parameters())
    result = dict(rank=rank, param_bytes=param_bytes, default=[], hook=[])
    for mode in ('default', 'hook'):
        for cap in (25., .05):
            model = DDP(copy.deepcopy(base), bucket_cap_mb=cap)
            state = {'bytes': []}
            if mode == 'hook':
                model.register_comm_hook(state, _mean_hook)
            row = dict(cap_mb=cap, backend_calls=[], c10d_calls=[], python_calls=0,
                       gradient_errors=[], bucket_bytes=state['bytes'])
            original = dist.all_reduce

            def counted(*args, **kwargs):
                row['python_calls'] += 1
                return original(*args, **kwargs)

            dist.all_reduce = counted
            try:
                for step in range(3):
                    model.zero_grad(set_to_none=True)
                    state['bytes'].append([])
                    x, y = _shard(rank, step, 4, width=512)
                    # forward 也在 profiler 内；只统计 all_reduce，不计 broadcast。
                    with profile(activities=[ProfilerActivity.CPU]) as prof:
                        _loss(model, x, y).backward()
                    events = {e.key: e.count for e in prof.key_averages()}
                    row['backend_calls'].append(events.get('gloo:all_reduce', 0))
                    row['c10d_calls'].append(events.get('c10d::allreduce_', 0))
                    reference = copy.deepcopy(base)
                    shards = [_shard(r, step, 4, width=512) for r in range(world_size)]
                    _loss(reference, torch.cat([s[0] for s in shards]),
                          torch.cat([s[1] for s in shards])).backward()
                    row['gradient_errors'].append(_error(_flat_grad(model), _flat_grad(reference)))
            finally:
                dist.all_reduce = original
            result[mode].append(row)
            del model
    return result


def run_uneven_study(rank, world_size, sizes=(16, 8), steps=3):
    """同一步同参数下预测默认梯度偏差，并检验加权DDP的独立优化器轨迹。

    默认均值梯度 g_D = sum(g_r)/W；全局均值 g_G = sum(n_r*g_r)/sum(n_r)。
    偏差为 sum((1/W-n_r/N)*g_r)，按坐标保留符号再比较。
    固定输出维、无掩码 MSE，样本数与 loss 归一化分母成正比。
    """
    if len(sizes) != world_size or min(sizes) < 1 or steps < 1:
        raise ValueError('positive shard sizes must match world_size, steps >= 1')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    default, weighted = DDP(copy.deepcopy(base)), DDP(copy.deepcopy(base))
    global_model = copy.deepcopy(base)
    optimizers = [torch.optim.SGD(m.parameters(), lr=.1, momentum=.9)
                  for m in (default, weighted, global_model)]
    result = dict(rank=rank, sizes=list(sizes), steps=steps, default_grad_errors=[],
                  weighted_grad_errors=[], bias_prediction_errors=[],
                  default_param_errors=[], weighted_param_errors=[],
                  weighted_momentum_errors=[])
    total = sum(sizes)
    for step in range(steps):
        shards = [_shard(r, step, n) for r, n in enumerate(sizes)]
        x, y = shards[rank]
        gx, gy = torch.cat([s[0] for s in shards]), torch.cat([s[1] for s in shards])
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        # 参考必须从默认模型此刻的参数出发，否则跨步参数漂移会污染偏差归因。
        grads = []
        for sx, sy in shards:
            ref = copy.deepcopy(default.module)
            _loss(ref, sx, sy).backward()
            grads.append(_flat_grad(ref))
        ref_global = copy.deepcopy(default.module)
        _loss(ref_global, gx, gy).backward()
        expected_bias = sum((1. / world_size - n / total) * g
                            for n, g in zip(sizes, grads))
        _loss(default, x, y).backward()
        scale = world_size * sizes[rank] / total
        (_loss(weighted, x, y) * scale).backward()
        _loss(global_model, gx, gy).backward()
        actual_bias = _flat_grad(default) - _flat_grad(ref_global)
        result['default_grad_errors'].append(actual_bias.abs().max().item())
        result['bias_prediction_errors'].append(_error(actual_bias, expected_bias))
        result['weighted_grad_errors'].append(_error(_flat_grad(weighted), _flat_grad(global_model)))
        for opt in optimizers:
            opt.step()
        result['default_param_errors'].append(max(_error(a, b) for a, b in
                                                  zip(default.parameters(), global_model.parameters())))
        result['weighted_param_errors'].append(max(_error(a, b) for a, b in
                                                   zip(weighted.parameters(), global_model.parameters())))
        result['weighted_momentum_errors'].append(max(
            _error(optimizers[1].state[a]['momentum_buffer'], optimizers[2].state[b]['momentum_buffer'])
            for a, b in zip(weighted.parameters(), global_model.parameters())))
    return result
