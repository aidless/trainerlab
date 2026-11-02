"""U4/U5/U6 的联合账本：把解析模型与真实 torch、真实调度轨迹对表，落盘可复算的数字。

诚实边界（写进 JSON，也写进文档）：
- 参数量/FLOPs 的「实测」侧是真的 torch（nn.Module 与 FlopCounterMode），不是手算复述。
- step 时间里的 hardware 参数是**声明值**（不是本机实测带宽），只用于展示模型形状与排序。
- 气泡的「实测」侧是 U6 调度器跑出来的轨迹，不是公式自证。
"""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from trainerlab.perf_model import (HardwareSpec, ParallelPlan, TransformerSpec,
                                   calibrate_ring, memory_bytes, step_time)
from trainerlab.pipeline_schedule import schedule, trace_stats
from trainerlab.zero_sharding import memory_ledger

ROOT = Path(__file__).resolve().parents[1]


class TinyTransformer(nn.Module):
    """与解析模型同构（无 LayerNorm、共享 embedding、无输出投影）。"""

    def __init__(self, n_layer, d_model, d_ff, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'qkv': nn.Linear(d_model, 3 * d_model, bias=False),
                'proj': nn.Linear(d_model, d_model, bias=False),
                'fc1': nn.Linear(d_model, d_ff, bias=False),
                'fc2': nn.Linear(d_ff, d_model, bias=False),
            }) for _ in range(n_layer)
        ])

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            q, k, v = b['qkv'](x).chunk(3, dim=-1)
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
            x = x + b['proj'](att @ v)
            x = x + b['fc2'](torch.relu(b['fc1'](x)))
        return x


def torch_cross_check():
    """解析式 vs 真实 torch：参数量逐值、FLOPs 逐值。"""
    small = dict(n_layer=2, d_model=32, d_ff=64, n_head=4, vocab=100, seq_len=16, micro_batch=2)
    spec = TransformerSpec(**small)
    model = TinyTransformer(small['n_layer'], small['d_model'], small['d_ff'], small['vocab']).eval()
    measured_params = sum(p.numel() for p in model.parameters())
    idx = torch.randint(0, small['vocab'], (small['micro_batch'], small['seq_len']))
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(idx)
    measured_flops = counter.get_total_flops()
    tokens = small['micro_batch'] * small['seq_len']
    analytic_flops = tokens * spec.forward_flops_per_token()
    return {
        'spec': small,
        'params': {'analytic': spec.total_params(), 'measured': measured_params,
                   'equal': spec.total_params() == measured_params},
        'forward_flops': {'analytic': analytic_flops, 'measured': measured_flops,
                          'equal': analytic_flops == measured_flops},
        'train_flops_ratio': spec.train_flops_per_token() / spec.forward_flops_per_token(),
    }


def bubble_grid():
    """气泡：解析式 vs 调度轨迹（同一 P/M 下两条独立算出来的数）。"""
    rows = []
    for stages in (2, 4, 8):
        for micros in (4, 8, 16, 32):
            trace = trace_stats(schedule(stages, micros, policy='gpipe'), stages)
            analytic = (stages - 1) / (micros + stages - 1)
            rows.append({'stages': stages, 'micro_batches': micros,
                         'analytic_bubble': analytic, 'trace_bubble': trace['bubble'],
                         'makespan_units': trace['makespan'],
                         'abs_diff': abs(analytic - trace['bubble'])})
    return rows


def ledger_rows():
    """ZeRO 四级账本：7B 规格、world=8 为参照。"""
    spec = TransformerSpec(n_layer=32, d_model=4096, d_ff=11008, n_head=32,
                           vocab=32000, seq_len=2048, micro_batch=1)
    rows = []
    for stage in (0, 1, 2, 3):
        led = memory_ledger(spec.total_params(), 8, stage)
        rows.append({'stage': stage, **led, 'total_gb': sum(led.values()) / 2 ** 30})
    return {'params': spec.total_params(), 'world_size': 8, 'rows': rows}


def step_table():
    """一 step 的时间账本：同规格下不同并行组合（hardware 为声明值）。"""
    hw = HardwareSpec(peak_flops=3.12e14, intra_bw=2.0e11, inter_bw=2.5e10,
                      latency=1e-5, mfu=0.45)
    spec = TransformerSpec(n_layer=32, d_model=4096, d_ff=14336, n_head=32,
                           vocab=128256, seq_len=8192, micro_batch=1)
    plans = [
        ('dp8_zero0', ParallelPlan(dp=8, tp=1, pp=1, zero_stage=0, micro_batches=8)),
        ('dp8_zero1', ParallelPlan(dp=8, tp=1, pp=1, zero_stage=1, micro_batches=8)),
        ('dp8_zero3', ParallelPlan(dp=8, tp=1, pp=1, zero_stage=3, micro_batches=8)),
        ('tp8_zero1', ParallelPlan(dp=1, tp=8, pp=1, zero_stage=1, micro_batches=8)),
        ('dp2_pp4_zero1', ParallelPlan(dp=2, tp=1, pp=4, zero_stage=1, micro_batches=8)),
        ('dp2_tp2_pp2_zero1', ParallelPlan(dp=2, tp=2, pp=2, zero_stage=1, micro_batches=8)),
    ]
    rows = []
    for name, plan in plans:
        out = step_time(spec, plan, hw)
        led = memory_bytes(spec, plan)
        rows.append({'name': name, 'plan': plan.__dict__, **out,
                     'static_mem_gb': sum(led.values()) / 2 ** 30})
    return {'spec': spec.__dict__, 'hardware': hw.__dict__, 'rows': rows}


def main():
    result = {
        'torch_cross_check': torch_cross_check(),
        'bubble_grid': bubble_grid(),
        'zero_ledger': ledger_rows(),
        'step_table': step_table(),
        'ring_calibration': calibrate_ring(ROOT / 'benchmarks/study_timing.json'),
    }
    out = ROOT / 'benchmarks/perf_study.json'
    out.write_text(json.dumps(result, indent=2, default=float) + '\n')
    cc = result['torch_cross_check']
    print('params', cc['params']['analytic'], cc['params']['measured'], cc['params']['equal'])
    print('flops', cc['forward_flops']['analytic'], cc['forward_flops']['measured'],
          cc['forward_flops']['equal'])
    for row in result['bubble_grid']:
        print('bubble', row['stages'], row['micro_batches'],
              round(row['analytic_bubble'], 6), round(row['trace_bubble'], 6), row['abs_diff'])
    for row in result['zero_ledger']['rows']:
        print('zero', row['stage'], round(row['total_gb'], 3))
    for row in result['step_table']['rows']:
        print('step', row['name'], round(row['total_s'], 3), round(row['mfu_effective'], 4))
    print('ring', {k: v for k, v in result['ring_calibration'].items() if k != 'source'})
    print('written', out)


if __name__ == '__main__':
    main()
