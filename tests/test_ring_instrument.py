"""观测真实 p2p API 载荷；漏计消息、漏算 padding 或 dtype 字节都会失败。"""
import pytest
from trainerlab import ring_allreduce as ring
from trainerlab.launch import run_distributed


def collect(rank, world_size):
    import torch
    torch.set_num_threads(1)
    assert hasattr(ring, 'ring_traffic_stats'), 'missing actual p2p traffic instrument'
    return [ring.ring_traffic_stats(rank, world_size, n, dtype=dtype)
            for n, dtype in ((12, torch.float32), (10, torch.float32),
                             (1, torch.float64))]


@pytest.fixture(scope='module')
def measured():
    assert hasattr(ring, 'ring_traffic_stats'), 'missing actual p2p traffic instrument'
    return run_distributed(collect, world_size=3)


def test_actual_message_payload_and_padding(measured):
    # N=3: 两阶段各2消息。n=12或10都发4个元素/消息；n=1发1元素/消息。
    for rank_rows in measured:
        for row, want_bytes in zip(rank_rows, (64, 64, 32)):
            assert row['messages_sent'] == row['messages_recv'] == 4
            assert row['bytes_sent'] == row['bytes_recv'] == want_bytes
            assert row['max_err'] < 1e-6
            assert row['phase_send_counts'] == {'101': 2, '102': 2}
        assert rank_rows[1]['bytes_sent'] > rank_rows[1]['ideal_bytes']


def test_one_rank_sends_nothing():
    assert hasattr(ring, 'ring_traffic_stats'), 'missing actual p2p traffic instrument'
    row = run_distributed(ring.ring_traffic_stats, world_size=1, numel=7)[0]
    assert row['messages_sent'] == row['messages_recv'] == 0
    assert row['bytes_sent'] == row['bytes_recv'] == 0
    assert row['max_err'] == 0
