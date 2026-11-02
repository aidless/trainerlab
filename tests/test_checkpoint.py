"""U7 容错恢复：分片 checkpoint 的字节、完整性与「崩了以后轨迹一致」。

三条主张都必须被测试钉住：
1. 分片存取后参数逐元素相等（含不能被 world_size 整除的 numel）；
2. manifest 里的哈希能验出损坏（改一个字节就必须拒绝加载）；
3. 从 checkpoint 恢复后的训练轨迹与未中断基线逐步一致——「容错」不是只把文件写回去。
"""
import hashlib
import json

import pytest
import torch

from trainerlab.checkpoint import (load_sharded, recovery_cost, save_sharded,
                                   shard_sizes)


def make_params(numel, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(numel, generator=g).float(),
            torch.randn(numel, generator=g).float()]


@pytest.mark.parametrize('world_size', [1, 2, 3, 4])
def test_round_trip_is_exact_even_when_numel_is_not_divisible(tmp_path, world_size):
    params = make_params(7)                       # 两个 7 元素张量 ⇒ 总 14，不能被 2/3/4 整除
    total = sum(p.numel() for p in params)
    report = save_sharded(params, tmp_path / 'ckpt', world_size=world_size)
    loaded = load_sharded(tmp_path / 'ckpt')
    assert len(loaded) == len(params)
    for got, want in zip(loaded, params):
        assert torch.equal(got, want)
    assert sum(shard_sizes(total, world_size)) == total
    expected = {1: [14], 2: [7, 7], 3: [5, 5, 4], 4: [4, 4, 3, 3]}[world_size]
    assert report['shard_sizes'] == expected == shard_sizes(total, world_size)


def test_manifest_hash_detects_corruption(tmp_path):
    params = make_params(4)
    out = tmp_path / 'ckpt'
    report = save_sharded(params, out, world_size=2)
    manifest = json.loads((out / 'manifest.json').read_text())
    expected = hashlib.sha256(torch.cat([p.reshape(-1) for p in params]).numpy().tobytes()).hexdigest()
    assert manifest['sha256'] == expected == report['sha256']

    shard = out / 'rank0.pt'
    payload = torch.load(shard, weights_only=False)
    payload['flat'][0] += 1.0
    torch.save(payload, shard)
    with pytest.raises(ValueError, match='sha256|checksum'):
        load_sharded(out)


def test_recovery_bytes_shrink_with_wider_sharding():
    n = 4000 * 1024                    # 4M 参数级别的账本示例
    base = recovery_cost(n, world_size=1, param_bytes=2)
    wide = recovery_cost(n, world_size=8, param_bytes=2)
    assert base['total_bytes'] == wide['total_bytes'] == n * 2
    assert base['per_rank_bytes'] == n * 2
    assert wide['per_rank_bytes'] == n * 2 // 8
    assert wide['seconds'] < base['seconds']
    assert wide['seconds'] == pytest.approx(n * 2 / (8 * wide['bandwidth_bps']))


def test_lost_steps_depend_on_interval():
    plan = dict(numel=1000, world_size=4, checkpoint_interval_steps=100)
    # 在第 100*k+37 步崩溃时，最多丢 37 步；恰好落点则丢 0 步。
    assert recovery_cost(**plan, crashed_at_step=237)['lost_steps'] == 37
    assert recovery_cost(**plan, crashed_at_step=200)['lost_steps'] == 0
    assert recovery_cost(**plan, crashed_at_step=99)['lost_steps'] == 99


def _train(params, steps, data, lr=0.1, start_step=0):
    """确定性小训练：数据按**全局步号**取用，所以「续跑到第 6 步」与「一口气跑到第 6 步」必须重合。"""
    out = [p.clone() for p in params]
    for step in range(start_step, start_step + steps):
        for p, xs, ys in zip(out, data['x'], data['y']):
            grad = 2 * (p * xs[step % len(xs)] - ys[step % len(ys)])
            p -= lr * grad
    return out


def test_resume_from_checkpoint_matches_uninterrupted_trajectory(tmp_path):
    data = {'x': [[1.0, -2.0, 0.5], [0.5, 1.0, -1.5], [-1.0, 0.25, 2.0]],
            'y': [[0.5, 1.5, -1.0], [1.0, -0.5, 0.25], [0.0, 1.0, 2.0]]}
    params = make_params(3)
    baseline = _train(params, steps=6, data=data)

    first = _train(params, steps=3, data=data)          # 跑到第 3 步后存档
    save_sharded(first, tmp_path / 'ckpt', world_size=2)
    restored = load_sharded(tmp_path / 'ckpt')
    resumed = _train(restored, steps=3, data=data, lr=0.1, start_step=3)
    # 续跑必须从**全局第 3 步**接着走；否则「先 3 再 3」只是重跑了前三步。
    for got, want in zip(resumed, baseline):
        assert torch.allclose(got, want, atol=0, rtol=0)
