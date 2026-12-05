"""U4 性能建模：解析公式必须与真实 torch 张量/算子逐值对上。"""
import math

import pytest
import torch
from torch import nn

from trainerlab.perf_model import (HardwareSpec, ParallelPlan, TransformerSpec,
                                   memory_bytes, ring_allreduce_seconds, step_time)


class TinyTransformer(nn.Module):
    """只有被解析模型计数的那些矩阵参数：无 LayerNorm、无输出投影（embedding 共享）。"""

    def __init__(self, n_layer, d_model, d_ff, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'qkv': nn.Linear(d_model, 3 * d_model, bias=False),
                'proj': nn.Linear(d_model, d_model, bias=False),
                'fc1': nn.Linear(d_model, d_ff, bias=False),
                'fc2': nn.Linear(d_ff, d_model, bias=False),
            })
            for _ in range(n_layer)
        ])

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            q, k, v = b['qkv'](x).chunk(3, dim=-1)
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
            x = x + b['proj'](att @ v)
            x = x + b['fc2'](torch.relu(b['fc1'](x)))
        return x


SPEC = dict(n_layer=2, d_model=32, d_ff=64, n_head=4, vocab=100, seq_len=16, micro_batch=2)


def test_param_count_matches_torch_module():
    spec = TransformerSpec(**SPEC)
    model = TinyTransformer(SPEC['n_layer'], SPEC['d_model'], SPEC['d_ff'], SPEC['vocab'])
    measured = sum(p.numel() for p in model.parameters())
    # 解析式：每层 4d² + 2·d·d_ff，另加一份共享 embedding vocab·d。
    hand = SPEC['n_layer'] * (4 * SPEC['d_model'] ** 2 + 2 * SPEC['d_model'] * SPEC['d_ff']) \
        + SPEC['vocab'] * SPEC['d_model']
    assert spec.total_params() == hand == measured


def test_forward_flops_match_flop_counter():
    from torch.utils.flop_counter import FlopCounterMode
    spec = TransformerSpec(**SPEC)
    model = TinyTransformer(SPEC['n_layer'], SPEC['d_model'], SPEC['d_ff'], SPEC['vocab']).eval()
    idx = torch.randint(0, SPEC['vocab'], (SPEC['micro_batch'], SPEC['seq_len']))
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(idx)
    measured = counter.get_total_flops()
    tokens = SPEC['micro_batch'] * SPEC['seq_len']
    analytic = tokens * spec.forward_flops_per_token()
    # 逐 token 的 matmul 计数应完全相等：注意力两项由 4·seq·d 给出，无 softmax 计入。
    assert measured == analytic


def test_train_flops_is_three_times_forward():
    spec = TransformerSpec(**SPEC)
    assert spec.train_flops_per_token() == 3 * spec.forward_flops_per_token()


def test_memory_ledger_shrinks_with_zero_stage():
    spec = TransformerSpec(**SPEC)
    hw = HardwareSpec(peak_flops=1e12, intra_bw=1e9, inter_bw=1e8, latency=1e-5)
    mus = {}
    for stage in (0, 1, 2, 3):
        plan = ParallelPlan(dp=4, tp=1, pp=1, zero_stage=stage, micro_batches=1)
        mus[stage] = sum(memory_bytes(spec, plan).values())
    assert mus[0] > mus[1] > mus[2] > mus[3]


def test_memory_formulas_are_exact():
    spec = TransformerSpec(**SPEC)
    n = spec.total_params()
    plan = ParallelPlan(dp=4, tp=2, pp=1, zero_stage=3, micro_batches=1)
    led = memory_bytes(spec, plan)
    world = plan.dp * plan.tp
    # ZeRO-3：参数、梯度、优化器状态都被 tp·dp 分片（12 = fp32 主权重 4 + Adam m/v 8）。
    assert led['params'] == 2 * n / plan.tp / plan.dp
    assert led['grads'] == 2 * n / plan.tp / plan.dp
    assert led['optimizer'] == 12 * n / plan.tp / plan.dp
    assert world == 8


def test_ring_allreduce_time_matches_analytic_form():
    hw = HardwareSpec(peak_flops=1e12, intra_bw=1e9, inter_bw=1e8, latency=2e-5)
    nbytes = 8 * 1024 * 1024
    got = ring_allreduce_seconds(nbytes, world_size=8, hw=hw, bandwidth='inter')
    expected = 2 * (8 - 1) / 8 * nbytes / hw.inter_bw + 2 * (8 - 1) * hw.latency
    assert got == pytest.approx(expected, rel=1e-12)


def test_step_time_grows_with_data_parallel_width():
    spec = TransformerSpec(**SPEC)
    hw = HardwareSpec(peak_flops=1e12, intra_bw=1e9, inter_bw=1e8, latency=1e-5)
    small = step_time(spec, ParallelPlan(dp=2, tp=1, pp=1, zero_stage=1, micro_batches=4), hw)
    large = step_time(spec, ParallelPlan(dp=16, tp=1, pp=1, zero_stage=1, micro_batches=4), hw)
    assert large['dp_comm_s'] > small['dp_comm_s']
    assert 0 < large['mfu_effective'] <= hw.mfu
    assert large['total_s'] >= large['compute_s']


def test_bubble_factor_follows_gpipe_form():
    spec = TransformerSpec(**SPEC)
    hw = HardwareSpec(peak_flops=1e12, intra_bw=1e9, inter_bw=1e8, latency=1e-5)
    plan = ParallelPlan(dp=1, tp=1, pp=4, zero_stage=0, micro_batches=12)
    out = step_time(spec, plan, hw)
    assert out['bubble_factor'] == pytest.approx((4 - 1) / (12 + 4 - 1))


def test_ring_calibration_reads_committed_evidence():
    from pathlib import Path
    from trainerlab.perf_model import calibrate_ring
    root = Path(__file__).resolve().parents[1]
    fit = calibrate_ring(root / 'benchmarks/study_timing.json')
    assert fit['n_points'] == 6
    assert fit['physical_valid'] is True
    assert 0 < fit['alpha_s'] < 0.01          # 亚毫秒级截距
    assert 1e-9 < fit['beta_s_per_byte'] < 1e-8
    assert fit['r2'] > 0.99


def test_pipeline_parallelism_divides_per_rank_memory():
    """PP 把层切给 pp 个 rank：每 rank 显存必须按 pp 缩小。

    旧实现里 params/grads/optimizer/activations 完全不除 pp，于是 dp2_pp4 与
    dp2_tp2_pp2 的静态显存被报成 91.89 / 45.95 GB（真值都是 22.97 GB），
    比 pp=1 还大——流水线明明切走了层，账本却一分不省。
    """
    spec = TransformerSpec(**SPEC)
    base = memory_bytes(spec, ParallelPlan(dp=2, tp=1, pp=1, zero_stage=1))
    for pp in (2, 4, 8):
        got = memory_bytes(spec, ParallelPlan(dp=2, tp=1, pp=pp, zero_stage=1))
        for key in base:
            assert got[key] == pytest.approx(base[key] / pp, rel=1e-12), (key, pp)


def test_invalid_parallel_plan_is_refused_not_silently_nonsense():
    """非法并行度必须报错：旧实现在 dp=-1 时返回 tokens=-1024 且 mfu 仍是 0.450（看着完全正常）。"""
    spec, hw = TransformerSpec(**SPEC), HardwareSpec(peak_flops=1e12, intra_bw=1e9,
                                                     inter_bw=1e8, latency=1e-5)
    for kw in (dict(dp=0), dict(tp=0), dict(pp=0), dict(dp=-1), dict(tp=-2),
               dict(micro_batches=0), dict(micro_batches=-3), dict(zero_stage=4)):
        with pytest.raises(ValueError):
            step_time(spec, ParallelPlan(**kw), hw)
        with pytest.raises(ValueError):
            memory_bytes(spec, ParallelPlan(**kw))


def test_ring_affine_cannot_extrapolate_to_large_sizes():
    """把「主题大尺寸外推不可信」从文档文字钉成回归门：留出 R² 必须为负。

    依据是 benchmarks/study_timing.json 里 12 轮 × 6 尺寸的实测中位数：
    用最小的 4 档拟合、后 2 档留出，显式环的留出 R² = −0.836（不如直接用均值）。
    """
    import json
    from pathlib import Path
    from trainerlab.cost_model import evaluate, fit_affine
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / 'benchmarks/study_timing.json').read_text())
    pts = [(r['nbytes'], r['median_s']) for r in data['analysis']['summaries'] if r['method'] == 'ring']
    pts.sort()
    fit = fit_affine(pts[:4])
    err = evaluate(fit, pts[4:])
    assert err['r2'] < 0, f'外推 R² 竟然转正了：{err["r2"]}'
    assert err['mape'] > 0.4
