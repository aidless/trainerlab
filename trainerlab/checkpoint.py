"""U7 容错恢复：分片 checkpoint 的字节账本、完整性校验与恢复代价。

语义（与 Gemini / Oobleck / ReCycle 的工程关注点对齐，但不复刻其实现）：
- 分片写：每个 rank 只写自己那段，总字节数不变，但墙钟按 world_size 并行下降；
- manifest 记 sha256，加载前重算并比对，坏一个字节就拒绝（fail-closed）；
- 恢复代价 = 重读字节的时间 + 从最近 checkpoint 重算的步数。
"""
import hashlib
import json
from pathlib import Path

import torch


def shard_sizes(numel: int, world_size: int) -> list:
    base, rem = divmod(numel, world_size)
    return [base + (1 if r < rem else 0) for r in range(world_size)]


def _flat(params):
    return torch.cat([p.detach().reshape(-1).float() for p in params])


def save_sharded(params, out_dir: Path | str, world_size: int) -> dict:
    """按 rank 分片写盘，返回字节与哈希账本。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flat = _flat(params)
    sizes = shard_sizes(flat.numel(), world_size)
    payload_bytes = flat.numpy().tobytes()
    digest = hashlib.sha256(payload_bytes).hexdigest()

    offset = 0
    for rank, size in enumerate(sizes):
        chunk = flat[offset:offset + size].clone()
        torch.save({'rank': rank, 'offset': offset, 'flat': chunk,
                    'shapes': [tuple(p.shape) for p in params]}, out / f'rank{rank}.pt')
        offset += size

    manifest = {
        'numel': flat.numel(),
        'world_size': world_size,
        'shard_sizes': sizes,
        'shapes': [list(p.shape) for p in params],
        'dtype': str(flat.dtype),
        'sha256': digest,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    total_bytes = flat.numel() * flat.element_size()
    return {
        'sha256': digest,
        'shard_sizes': sizes,
        'total_bytes': total_bytes,
        'per_rank_bytes': max(sizes) * flat.element_size(),
        'files': sorted(p.name for p in out.iterdir()),
    }


def load_sharded(out_dir: Path | str) -> list:
    """按 manifest 重建参数；哈希不符直接报错，不做「尽量恢复」。"""
    out = Path(out_dir)
    manifest = json.loads((out / 'manifest.json').read_text())
    chunks = []
    for rank in range(manifest['world_size']):
        payload = torch.load(out / f'rank{rank}.pt', weights_only=False)
        if payload['rank'] != rank:
            raise ValueError(f'rank 文件身份不符：期望 {rank}，实际 {payload["rank"]}')
        chunks.append(payload['flat'].float())
    flat = torch.cat(chunks)
    digest = hashlib.sha256(flat.numpy().tobytes()).hexdigest()
    if digest != manifest['sha256']:
        raise ValueError(f'checkpoint sha256/checksum 不符：{digest} != {manifest["sha256"]}')
    if flat.numel() != manifest['numel']:
        raise ValueError('checkpoint 元素数不符')
    shapes = [tuple(shape) for shape in manifest['shapes']]
    pieces = torch.split(flat, [int(torch.tensor(s).prod()) for s in shapes])
    return [piece.reshape(shape) for piece, shape in zip(pieces, shapes)]


def recovery_cost(numel: int, world_size: int, param_bytes: int = 2,
                  bandwidth_bps: float = 2.5e10,
                  checkpoint_interval_steps: int | None = None,
                  crashed_at_step: int | None = None) -> dict:
    """恢复代价：重读 checkpoint 的墙钟 + 从最近存档重算的步数。

    bandwidth_bps 是**声明值**（默认 25 GB/s，示意 200 Gbps 级互连），不是本机实测。
    """
    if world_size < 1:
        raise ValueError('world_size 必须 >= 1')
    total_bytes = numel * param_bytes
    per_rank = -(-total_bytes // world_size)        # ceil
    seconds = total_bytes / (world_size * bandwidth_bps)
    result = {
        'total_bytes': total_bytes,
        'per_rank_bytes': per_rank,
        'bandwidth_bps': bandwidth_bps,
        'seconds': seconds,
        'full_rank_seconds': total_bytes / bandwidth_bps,
    }
    if checkpoint_interval_steps is not None and crashed_at_step is not None:
        last = crashed_at_step - crashed_at_step % checkpoint_interval_steps
        result['last_checkpoint_step'] = last
        result['lost_steps'] = crashed_at_step - last
    return result
