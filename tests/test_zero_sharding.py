"""U5 ZeRO 分片：更新语义必须与单进程 Adam 相等，账本必须与推导公式相等。"""
import pytest
import torch

from trainerlab.zero_sharding import (adam_reference, comm_bytes, memory_ledger,
                                      zero_step)


def make_params(seed=0, numel=6):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(numel, generator=g) * 0.1,
            torch.randn(numel, generator=g) * 0.1]


def make_grads(seed=1, numel=6):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(numel, generator=g), torch.randn(numel, generator=g)]


@pytest.mark.parametrize('world_size', [1, 2, 4])
@pytest.mark.parametrize('stage', [0, 1, 2, 3])
def test_zero_step_matches_single_process_adam(world_size, stage):
    params, grads = make_params(), make_grads()
    reference, _ = adam_reference(params, grads, lr=0.1, step=1)
    out = zero_step(params, grads, world_size=world_size, stage=stage, lr=0.1, step=1)
    for got, want in zip(out['updated'], reference):
        assert torch.allclose(got, want, atol=1e-6), (world_size, stage, got, want)


def test_comm_bytes_follow_client_side_accounting():
    numel = 8
    params, grads = make_params(numel=numel), make_grads(numel=numel)
    nbytes = sum(t.numel() * 4 for t in params)
    for stage, factor in ((0, 2), (1, 2), (2, 2), (3, 3)):
        out = zero_step(params, grads, world_size=4, stage=stage)
        assert out['comm_bytes'] == factor * nbytes, (stage, out['comm_bytes'])
        assert comm_bytes(numel_total=sum(t.numel() for t in params), stage=stage,
                          world_size=4, bytes_per_element=4) == factor * nbytes


def test_memory_ledger_exact_and_monotone():
    n, world = 1000, 4
    led = {s: memory_ledger(n, world, s) for s in range(4)}
    assert led[0]['optimizer'] == 12 * n
    assert led[1]['optimizer'] == 12 * n / world
    assert led[2]['grads'] == 2 * n / world
    assert led[3]['params'] == 2 * n / world
    totals = [sum(led[s].values()) for s in range(4)]
    assert totals == sorted(totals, reverse=True) and len(set(totals)) == 4


def test_optimizer_state_bytes_are_sharded_from_stage_one():
    params, grads = make_params(numel=12), make_grads(numel=12)
    total = sum(t.numel() for t in params)
    world = 4
    for stage in (1, 2, 3):
        out = zero_step(params, grads, world_size=world, stage=stage)
        # 12 字节/参数（fp32 master + Adam m/v），从 stage1 起只保留本 rank 那段。
        assert out['per_rank_state_bytes'] == 12 * total * 4 // world
    full = zero_step(params, grads, world_size=world, stage=0)
    assert full['per_rank_state_bytes'] == 12 * total * 4
