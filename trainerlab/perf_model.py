"""U4 性能建模：把「一 step 要多少算力、通信、显存、多久」写成可被真实算子验证的账本。

口径（全部显式写死，不靠默认值猜）：
- 参数量 = 每层 4d² 注意力投影 + 2·d·d_ff MLP，加一份共享 embedding（vocab·d）。
- 前向 FLOPs/token = 2·body_params + 4·L·seq·d（QK^T 与 AV 两项，softmax 与 layernorm 不计 matmul）。
- 训练 FLOPs/token = 3× 前向（反向按 2× 前向的业界惯例假设，不声称这一点被本仓实测）。
- 显存：参数/梯度按 dtype_bytes，优化器状态固定 12 字节/参数（fp32 主权重 4 + Adam m/v 8）。
- 通信：环式 allreduce 时间 = 2(W-1)/W · bytes/BW + 2(W-1)·latency（α-β 模型，见 v0.2 研究的一手来源）。
"""
from dataclasses import dataclass
from pathlib import Path

PARAM_BYTES_DEFAULT = 2          # bf16 参数/梯度
OPTIM_BYTES_PER_PARAM = 12       # fp32 master + Adam m + v


@dataclass(frozen=True)
class TransformerSpec:
    n_layer: int = 12
    d_model: int = 768
    d_ff: int = 3072
    n_head: int = 12
    vocab: int = 50257
    seq_len: int = 1024
    micro_batch: int = 1

    def body_params(self) -> int:
        d, d_ff = self.d_model, self.d_ff
        return self.n_layer * (4 * d * d + 2 * d * d_ff)

    def total_params(self) -> int:
        return self.body_params() + self.vocab * self.d_model

    def forward_flops_per_token(self) -> int:
        return 2 * self.body_params() + 4 * self.n_layer * self.seq_len * self.d_model

    def train_flops_per_token(self) -> int:
        return 3 * self.forward_flops_per_token()

    def step_tokens(self, plan: 'ParallelPlan') -> int:
        return self.micro_batch * self.seq_len * plan.micro_batches * plan.dp


@dataclass(frozen=True)
class HardwareSpec:
    peak_flops: float = 1e12
    intra_bw: float = 1e9
    inter_bw: float = 1e8
    latency: float = 1e-5
    mfu: float = 0.45


@dataclass(frozen=True)
class ParallelPlan:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    zero_stage: int = 0
    micro_batches: int = 1

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp


def _validate_plan(plan: 'ParallelPlan') -> None:
    """并行度必须都是正整数、micro_batches 至少 1、zero_stage 在 0..3。

    不校验的后果实测过：dp=-1 会返回 tokens=-1024 而 mfu 仍显示 0.450（看起来完全正常），
    micro_batches=-3 会给出气泡 −0.5 与负吞吐，dp=0 抛裸 ZeroDivisionError。
    """
    for name in ('dp', 'tp', 'pp'):
        value = getattr(plan, name)
        if not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive int (got {value!r})')
    if not isinstance(plan.micro_batches, int) or plan.micro_batches < 1:
        raise ValueError(f'micro_batches must be a positive int (got {plan.micro_batches!r})')
    if plan.zero_stage not in (0, 1, 2, 3):
        raise ValueError(f'zero_stage must be 0..3 (got {plan.zero_stage!r})')


def ring_allreduce_seconds(nbytes: float, world_size: int, hw: HardwareSpec,
                           bandwidth: str = 'inter') -> float:
    """环式 allreduce 的 α-β 时间（2(N-1) 步，每步搬 n/N 字节）。"""
    if world_size <= 1:
        return 0.0
    bw = hw.intra_bw if bandwidth == 'intra' else hw.inter_bw
    return (2 * (world_size - 1) / world_size * nbytes / bw
            + 2 * (world_size - 1) * hw.latency)


def memory_bytes(spec: TransformerSpec, plan: ParallelPlan,
                 dtype_bytes: int = PARAM_BYTES_DEFAULT) -> dict:
    """每 rank 的显存账本（字节）。分片按 ZeRO 语义：stage1 分优化器，stage2 再分梯度，stage3 再分参数；
    张量并行把每层权重按 tp 切开，流水线并行把层按 pp 切开（两者都只留 1/(tp·pp) 的层）。"""
    _validate_plan(plan)
    n = spec.total_params()
    tp, dp, pp, stage = plan.tp, plan.dp, plan.pp, plan.zero_stage
    per_rank_params = n / (tp * pp)       # TP 切每层宽度，PP 切层数
    params = dtype_bytes * per_rank_params / (dp if stage >= 3 else 1)
    grads = dtype_bytes * per_rank_params / (dp if stage >= 2 else 1)
    optimizer = OPTIM_BYTES_PER_PARAM * per_rank_params / (dp if stage >= 1 else 1)
    # 激活：每层 2 份 d×seq 的中间量（注意力输出与 MLP 中间），按 micro-batch 计，同样只留 1/pp 的层。
    activations = dtype_bytes * plan.micro_batches * spec.micro_batch * spec.seq_len \
        * spec.d_model * spec.n_layer * 2 / (tp * pp)
    return {'params': params, 'grads': grads, 'optimizer': optimizer,
            'activations': activations}


def step_time(spec: TransformerSpec, plan: ParallelPlan, hw: HardwareSpec,
              param_bytes: int = PARAM_BYTES_DEFAULT) -> dict:
    """一 step 的墙钟分解：算力 + DP 通信 + TP 通信，再按气泡系数放大。"""
    _validate_plan(plan)
    tokens = spec.step_tokens(plan)
    flops = spec.train_flops_per_token() * tokens
    world = plan.world_size
    compute_s = flops / (world * hw.peak_flops * hw.mfu)

    # DP 通信：梯度缓冲 = 每 rank 的 tp 分片；stage3 多一次参数 all-gather（3N 口径）。
    grad_bytes = param_bytes * spec.total_params() / plan.tp
    dp_factor = 3 if plan.zero_stage >= 3 else 2
    dp_comm_s = ring_allreduce_seconds(dp_factor * grad_bytes, plan.dp, hw, 'inter')

    # TP 通信：每层两次激活 allreduce（前向 + 反向），走机内带宽。
    if plan.tp > 1:
        act_bytes = param_bytes * plan.micro_batches * spec.micro_batch * spec.seq_len \
            * spec.d_model * spec.n_layer * 2
        tp_comm_s = ring_allreduce_seconds(act_bytes, plan.tp, hw, 'intra')
    else:
        tp_comm_s = 0.0

    bubble = (plan.pp - 1) / (plan.micro_batches + plan.pp - 1) if plan.pp > 1 else 0.0
    working = compute_s + dp_comm_s + tp_comm_s
    total_s = working / (1 - bubble) if bubble < 1 else float('inf')
    mfu_effective = flops / (world * hw.peak_flops * total_s) if total_s > 0 else 0.0
    return {
        'tokens': tokens,
        'flops': flops,
        'compute_s': compute_s,
        'dp_comm_s': dp_comm_s,
        'tp_comm_s': tp_comm_s,
        'bubble_factor': bubble,
        'total_s': total_s,
        'tokens_per_s': tokens / total_s if total_s > 0 else 0.0,
        'mfu_effective': mfu_effective,
    }


def calibrate_ring(study_json: Path | str) -> dict:
    """从 v0.2 的计时证据里拟合本机 loopback 的 α（延迟）与 β（每字节）。

    只作本机参考：该拟合的外推有效性在 v0.2 已实测为负 R²，不能当真实集群带宽。
    OLS 复用 `cost_model.fit_affine` / `evaluate`（本函数原来内联了一份逐位相同的实现）。
    """
    from .cost_model import evaluate, fit_affine
    import json

    path = Path(study_json)
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text())
    points = [(row['nbytes'], row['median_s']) for row in data['analysis']['summaries']
              if row['method'] == 'ring']
    fit = fit_affine(points)
    errors = evaluate(fit, points)
    return {'alpha_s': fit['intercept_s'], 'beta_s_per_byte': fit['slope_s_per_byte'],
            'r2': errors['r2'], 'n_points': len(points),
            'physical_valid': fit['physical_valid'], 'source': str(path)}
