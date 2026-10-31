"""U1：环形 AllReduce——算法正确性、通信量公式、真实 gloo 链路基准。"""

import inspect
import math

import pytest
import torch

from trainerlab.launch import run_distributed
from trainerlab.ring_allreduce import (
    bytes_moved_per_rank,
    bytes_moved_per_rank_padded,
    expected_sum,
    gloo_allreduce_bench,
    padded_chunk_elems,
    rank_input,
    ring_allreduce_distributed,
    ring_allreduce_local,
    ring_reduce_scatter_allgather,
)


class TestRingAllReduceLocal:
    def test_matches_mean_for_small_worlds(self):
        for world in (2, 3, 4, 5):
            torch.manual_seed(0)
            tensors = [torch.randn(24) for _ in range(world)]
            out = ring_allreduce_local(tensors)
            ref = torch.stack(tensors).mean(dim=0)
            assert len(out) == world
            for r in range(world):
                assert torch.allclose(out[r], ref, atol=1e-5), (
                    f"world={world} rank={r} max_err={(out[r] - ref).abs().max()}"
                )

    def test_handles_sizes_not_divisible_by_world(self):
        # 24 个元素分 4 份整除；6 个元素分 4 份必须处理余数
        for n in (6, 7, 24):
            torch.manual_seed(1)
            tensors = [torch.randn(n) for _ in range(4)]
            out = ring_allreduce_local(tensors)
            ref = torch.stack(tensors).mean(dim=0)
            for r in range(4):
                assert torch.allclose(out[r], ref, atol=1e-5), (
                    f"n={n} rank={r} max_err={(out[r] - ref).abs().max()}"
                )

    def test_world_one_returns_input(self):
        # world=1 时环上没有任何一步，均值就是输入本身
        torch.manual_seed(3)
        x = torch.randn(10)
        out = ring_allreduce_local([x])
        assert len(out) == 1
        assert torch.equal(out[0], x)

    def test_fewer_elements_than_ranks(self):
        # n < world：部分块为空，算法仍必须给出正确均值
        for n, world in ((1, 4), (3, 4), (2, 5)):
            torch.manual_seed(4)
            tensors = [torch.randn(n) for _ in range(world)]
            out = ring_allreduce_local(tensors)
            ref = torch.stack(tensors).mean(dim=0)
            for r in range(world):
                assert torch.allclose(out[r], ref, atol=1e-5), (
                    f"n={n} world={world} rank={r} max_err={(out[r] - ref).abs().max()}"
                )

    def test_does_not_mutate_inputs(self):
        torch.manual_seed(2)
        tensors = [torch.randn(8) for _ in range(3)]
        snapshot = [t.clone() for t in tensors]
        ring_allreduce_local(tensors)
        for t, s in zip(tensors, snapshot):
            assert torch.equal(t, s), "输入张量被就地修改了"

    def test_handles_multidim_tensors(self):
        # 按 numel 切块，输出必须还原成输入形状（不是按 dim0 切片）
        torch.manual_seed(5)
        tensors = [torch.randn(3, 8) for _ in range(4)]
        out = ring_allreduce_local(tensors)
        ref = torch.stack(tensors).mean(dim=0)
        for r in range(4):
            assert out[r].shape == (3, 8), f"rank={r} shape={tuple(out[r].shape)}"
            assert torch.allclose(out[r], ref, atol=1e-5)

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError):
            ring_allreduce_local([torch.zeros(4), torch.zeros(5)])

    def test_rejects_same_numel_different_shape(self):
        # numel 相同但形状不同也必须拒绝，否则输出形状对不上
        with pytest.raises(ValueError):
            ring_allreduce_local([torch.zeros(2, 4), torch.zeros(4, 2)])

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError):
            ring_allreduce_local([])


def test_bytes_moved_formula():
    # 经典结论：每个 rank 移动 2*(N-1)/N 倍张量字节（等长块、无 padding 的理想值）
    for world in (2, 4, 8):
        assert bytes_moved_per_rank(world, 1024) == 2 * (world - 1) * 1024 / world


def test_padded_chunk_elems_rounds_up():
    assert padded_chunk_elems(1024, 4) == 256
    assert padded_chunk_elems(1000, 3) == 334
    assert padded_chunk_elems(2, 4) == 1
    assert padded_chunk_elems(1, 5) == 1


def test_padded_bytes_equal_ideal_when_divisible():
    # n 能被 world 整除 → padding 为 0，实际字节 = 理想值
    world, numel = 4, 1024
    itemsize = torch.float32.itemsize
    assert bytes_moved_per_rank_padded(world, numel, itemsize) == bytes_moved_per_rank(
        world, numel * itemsize
    )


def test_padded_bytes_exceed_ideal_when_not_divisible():
    # 1000 元素分 3 份 → 每块 ceil(1000/3)=334，补齐到 1002 个元素，实际字节更大
    world, numel = 3, 1000
    itemsize = torch.float32.itemsize
    padded = bytes_moved_per_rank_padded(world, numel, itemsize)
    ideal = bytes_moved_per_rank(world, numel * itemsize)
    assert padded > ideal
    assert math.isclose(padded, 2 * (world - 1) * 334 * itemsize)
    # 多出来的比例 = 补齐后的块长 / 理想块长
    assert math.isclose(padded / ideal, 334 / (numel / world), rel_tol=1e-12)


def test_explicit_ring_uses_p2p_not_collective():
    """结构性守卫：环形实现必须是显式 p2p，不能偷偷退化成 dist.all_reduce。

    行为层区分不了（两者算出的和相同），只能查源码：源码里出现 all_reduce
    就说明这份「环形实现」可能是调内置集合通信冒充的。
    """
    src = inspect.getsource(ring_reduce_scatter_allgather)
    assert "dist.all_reduce" not in src
    assert "dist.isend" in src and "dist.irecv" in src


def test_bench_warms_up_outside_timing():
    """结构性守卫：bench 必须在计时前 warmup（建连开销不能算进 ms）。"""
    src = inspect.getsource(gloo_allreduce_bench)
    body = src.split('"""')[-1]  # 去掉 docstring，只看代码体
    assert "warmup" in body
    assert body.index("warmup") < body.index("_timed(")


class TestRankInputs:
    def test_rank_inputs_are_distinct(self):
        # rank-distinct 是基准有效性的前提：各 rank 数据相同会让正确性校验退化
        xs = [rank_input(r, 64) for r in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                assert not torch.equal(xs[i], xs[j]), f"rank {i} 与 rank {j} 输入相同"

    def test_expected_sum_is_plain_sum(self):
        world, numel = 3, 32
        manual = sum(rank_input(r, numel) for r in range(world))
        assert torch.allclose(expected_sum(world, numel), manual, atol=1e-6, rtol=1e-6)


class TestDistributedRing:
    def test_uneven_chunks_match_expected_sum(self):
        # 1000 元素分 3 份：每块 334，padding 到 1002 个元素
        world, numel = 3, 1000
        results = run_distributed(ring_allreduce_distributed, world_size=world, numel=numel)
        assert len(results) == world
        expected = expected_sum(world, numel)
        for r in results:
            assert r["max_err"] < 1e-4, f"rank={r['rank']} max_err={r['max_err']}"
            assert r["chunk_elems"] == 334
            assert r["padded_bytes_per_rank"] > r["ideal_bytes_per_rank"]
        # 所有 rank 看到同一个和
        checks = [r["sum_checksum"] for r in results]
        assert max(checks) - min(checks) < 1e-3
        # 分布式求和 == 本机模拟器的均值 * world（两条实现互证）
        local_mean = ring_allreduce_local([rank_input(r, numel) for r in range(world)])[0]
        assert torch.allclose(local_mean * world, expected, atol=1e-3)

    def test_world_one_and_fewer_elements_than_ranks(self):
        one = run_distributed(ring_allreduce_distributed, world_size=1, numel=5)
        assert len(one) == 1
        # world=1 时"求和"就是输入本身
        assert one[0]["max_err"] < 1e-12, f"max_err={one[0]['max_err']}"

        world, numel = 4, 2
        many = run_distributed(ring_allreduce_distributed, world_size=world, numel=numel)
        assert len(many) == world
        for r in many:
            assert r["max_err"] < 1e-6, f"rank={r['rank']} max_err={r['max_err']}"


class TestGlooBench:
    def test_bench_compares_three_implementations(self):
        world, numel = 2, 1024
        results = run_distributed(
            gloo_allreduce_bench, world_size=world, numel=numel, iters=2
        )
        assert len(results) == world
        for r in results:
            # 正确性用整张量 max error 校验，不是只看 checksum
            assert r["ring_max_err"] < 1e-4, f"ring max_err={r['ring_max_err']}"
            assert r["allreduce_max_err"] < 1e-4, f"all_reduce max_err={r['allreduce_max_err']}"
            assert r["allgather_max_err"] < 1e-4, f"all_gather max_err={r['allgather_max_err']}"
            # 三种实现的耗时都是真实测出来的正数
            assert r["ring_ms"] > 0
            assert r["allreduce_ms"] > 0
            assert r["allgather_ms"] > 0
            assert r["ring_busbw_GBps_ideal"] > 0
            # 整除时没有 padding 开销
            assert r["padding_overhead"] == 1.0
        # 所有 rank 的环形结果一致
        checks = [r["ring_checksum"] for r in results]
        assert max(checks) - min(checks) < 1e-3

    def test_bench_reports_padding_for_uneven_chunks(self):
        world, numel = 3, 1000
        results = run_distributed(
            gloo_allreduce_bench, world_size=world, numel=numel, iters=2
        )
        assert len(results) == world
        for r in results:
            assert r["chunk_elems"] == 334
            assert r["padding_overhead"] > 1.0
            assert r["padded_bytes_per_rank"] == (
                2 * (world - 1) * 334 * torch.float32.itemsize
            )
            assert r["ring_max_err"] < 1e-4
