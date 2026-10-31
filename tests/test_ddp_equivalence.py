"""U2：多进程 DDP——手动梯度同步与 DDP 包装器在多步训练下的等价性验证。

关键前提：每个 rank 吃**不同的数据分片**，所以 allreduce(SUM)/world_size 是真正的
"平均各 rank 的局部梯度"，而不是各 rank 重复算同一个 batch 的退化情形。
"""

import pytest
import torch

from trainerlab.ddp_equivalence import run_ddp_equivalence
from trainerlab.launch import run_distributed

WORLD = 2
STEPS = 3
TOL = 1e-6


@pytest.fixture(scope="module")
def two_rank():
    return run_distributed(run_ddp_equivalence, world_size=WORLD, steps=STEPS)


@pytest.fixture(scope="module")
def one_rank():
    return run_distributed(run_ddp_equivalence, world_size=1, steps=STEPS)


def test_results_carry_no_tensors_across_ranks(two_rank):
    """跨进程只回传标量：比较必须在本 rank 内做完，不能靠传张量。"""
    assert len(two_rank) == WORLD
    assert [r["rank"] for r in two_rank] == list(range(WORLD))
    for r in two_rank:
        for key, value in r.items():
            assert not isinstance(value, torch.Tensor), f"{key} 跨进程传了张量"
            if isinstance(value, list):
                for item in value:
                    assert not isinstance(item, torch.Tensor), f"{key} 里夹了张量"
                    assert isinstance(item, (int, float)), f"{key} 里夹了 {type(item)}"


def test_rank_shards_are_distinct_and_sync_changes_the_gradient(two_rank):
    """真 DDP 的前提：各 rank 分片不同，因此局部梯度 ≠ 同步后的平均梯度。"""
    prints = [tuple(r["data_fingerprints"]) for r in two_rank]
    assert len(set(prints)) == WORLD, f"各 rank 拿到同一份数据: {prints}"
    for r in two_rank:
        assert len(r["data_fingerprints"]) == STEPS
        for step, gap in enumerate(r["local_vs_synced_gap"]):
            assert gap > 1e-3, f"rank {r['rank']} step {step} 同步没有改变梯度: {gap}"


def test_ddp_equals_single_process_global_batch_gradient(two_rank):
    """核心断言：多 rank 的 DDP 平均梯度 == 把各 rank 分片拼成全局 batch 后单进程算的梯度。

    这条断的是"平均各 rank 局部梯度"到底等不等于"一个全局 batch 的梯度"——各 rank
    分片等大时，两者的损失都是逐样本均值，因此应当在浮点误差内相等。若实现悄悄拿
    本 rank 的局部梯度当参考（那正是要避免的退化），这里会差到 1e-1 量级。
    """
    for r in two_rank:
        assert r["grad_err_full_batch"] is not None, "多 rank 下全局 batch 参考没有计算"
        assert len(r["grad_err_full_batch"]) == STEPS
        for step, err in enumerate(r["grad_err_full_batch"]):
            assert err < TOL, (
                f"rank {r['rank']} step {step} DDP 与单进程全局 batch 梯度不一致: {err}"
            )


def test_global_batch_optimizer_trajectory_matches_ddp(two_rank):
    """独立全局 batch 模型跨步训练，抓住参数或 momentum 轨迹偏离。"""
    r0 = two_rank[0]
    for key in ("full_batch_param_errs", "full_batch_state_errs"):
        assert key in r0, f"缺少独立全局 batch 训练轨迹: {key}"
        assert len(r0[key]) == STEPS
        assert max(r0[key]) < TOL, (key, r0[key])


def test_manual_sync_and_ddp_match_local_allreduce_every_step(two_rank):
    """参考值 = 本 rank 局部梯度 allreduce(SUM)/world_size；两条路径逐步对齐。"""
    for r in two_rank:
        assert len(r["grad_err_manual"]) == STEPS
        assert len(r["grad_err_ddp"]) == STEPS
        for step, (err_manual, err_ddp) in enumerate(
            zip(r["grad_err_manual"], r["grad_err_ddp"])
        ):
            assert err_manual < TOL, f"rank {r['rank']} step {step} 手动同步: {err_manual}"
            assert err_ddp < TOL, f"rank {r['rank']} step {step} DDP: {err_ddp}"


def test_rank0_param_and_update_errors_stay_zero_over_steps(two_rank):
    """参数与更新量的比较只在 rank0 上做（不跨 rank 比张量）。"""
    r0 = two_rank[0]
    assert r0["rank"] == 0
    assert len(r0["param_errs"]) == STEPS
    assert len(r0["update_errs"]) == STEPS
    assert len(r0["update_norms"]) == STEPS
    for step in range(STEPS):
        assert r0["param_errs"][step] < TOL, f"step {step} 参数漂移: {r0['param_errs'][step]}"
        assert r0["update_errs"][step] < TOL, f"step {step} 更新量不一致: {r0['update_errs'][step]}"
        assert r0["update_norms"][step] > 0.0, f"step {step} 参数没有真的被更新"


def test_momentum_state_stays_in_sync_across_steps(two_rank):
    """多步训练下优化器状态（momentum buffer）也必须对齐，否则后续轨迹会分叉。"""
    r0 = two_rank[0]
    assert len(r0["state_errs"]) == STEPS
    for step, err in enumerate(r0["state_errs"]):
        assert err < TOL, f"step {step} momentum buffer 不一致: {err}"
    assert r0["momentum_norm"] > 0.0, "momentum buffer 为空，多步状态没有被检验"
    # 状态必须真的跨步累积：buf1 == momentum*buf0 + g1，且 buf1 不等于当前梯度
    assert r0["momentum_recurrence_err"] < TOL, r0["momentum_recurrence_err"]
    assert r0["momentum_naive_gap"] > 1e-3, r0["momentum_naive_gap"]
    # 有状态的优化器：第 2 步的更新量不该等于第 1 步（否则等于无状态 SGD）
    assert r0["update_norms"][1] != pytest.approx(r0["update_norms"][0])


def test_single_rank_matches_single_process_full_batch_gradient(one_rank):
    """world_size=1 时 allreduce 退化为除以 1，DDP 必须等于单进程全 batch 梯度。"""
    assert len(one_rank) == 1
    r = one_rank[0]
    assert r["rank"] == 0
    assert len(r["grad_err_full_batch"]) == STEPS
    for step in range(STEPS):
        assert r["grad_err_ddp"][step] < TOL, f"step {step} DDP: {r['grad_err_ddp'][step]}"
        assert r["grad_err_full_batch"][step] < TOL, (
            f"step {step} 与单进程全 batch 梯度不一致: {r['grad_err_full_batch'][step]}"
        )
        assert r["local_vs_synced_gap"][step] == 0.0
