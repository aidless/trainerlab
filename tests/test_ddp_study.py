"""实测默认DDP首轮/稳态和不等分片；漏warmup、漏加权、错误预测符号会失败。"""
import pytest
from trainerlab import ddp_study as study
from trainerlab.launch import run_distributed


@pytest.fixture(scope='module')
def buckets():
    assert hasattr(study, 'run_bucket_study'), 'missing bucket study'
    return run_distributed(study.run_bucket_study, world_size=2)


def test_default_bucket_counts_change_after_first_backward(buckets):
    for rank in buckets:
        large, small = rank['default']
        assert large['backend_calls'] == [1, 1, 1]
        assert small['backend_calls'][0] == 1
        assert min(small['backend_calls'][1:]) > 1
        assert small['python_calls'] == 0
        assert small['c10d_calls'] == small['backend_calls']


def test_hook_payload_closes_and_gradients_match(buckets):
    for rank in buckets:
        for row in rank['hook']:
            assert max(row['gradient_errors']) < 1e-6
            for sizes in row['bucket_bytes']:
                assert sum(sizes) == rank['param_bytes']
            assert [len(x) for x in row['bucket_bytes']] == row['backend_calls']
        assert len(rank['hook'][1]['bucket_bytes'][1]) > 1


@pytest.mark.parametrize('sizes', [(8, 8), (16, 8)])
def test_weighted_ddp_tracks_global_model(sizes):
    assert hasattr(study, 'run_uneven_study'), 'missing weighted DDP study'
    ranks = run_distributed(study.run_uneven_study, world_size=2, sizes=sizes)
    for row in ranks:
        assert max(row['weighted_grad_errors']) < 1e-6
        assert max(row['weighted_param_errors']) < 1e-6
        assert max(row['weighted_momentum_errors']) < 1e-6
        assert max(row['bias_prediction_errors']) < 1e-6
        if sizes[0] == sizes[1]:
            assert max(row['default_grad_errors']) < 1e-6
            assert max(row['default_param_errors']) < 1e-6
        else:
            assert min(row['default_grad_errors']) > 1e-3
            assert row['default_param_errors'][-1] > 1e-3
