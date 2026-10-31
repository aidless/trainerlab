"""U3：张量并行 MiniGPT 块——列并行 + 行并行 + head 并行注意力，CPU/Gloo 两进程验证。

一张表记住"哪里要通信"（x 是层输入，W 是完整权重，下标 _local 是本 rank 的分片）：

    层              前向                                    反向
    列并行(切输出维) y_local = x W_local^T + b_local           dX = allreduce(SUM)(dY_local W_local)
                    x 复制、y 分片，**无通信**                 dW_local = dY_local^T x，db_local 同理，**无通信**
    行并行(切输入维) y = allreduce(SUM)(x_local W_local^T)     dX_local = dY W_local        **无通信**
                    + b（b 复制，只加一次）                     dW_local = dY^T x_local      **无通信**

于是"列并行 → 激活 → 行并行"这一个 MLP：前向 1 次 allreduce、反向 1 次 allreduce。
注意力按 head 切：每个 rank 只算自己的 head（序列维不切分），head 之间**不需要通信**；
最后靠行并行的输出投影把各 head 的部分和加到一起。LayerNorm 复制、不切分。

权重布局约定：qkv 权重按 head 交错排列——每个 head 占连续 3*head_dim 行 [q_h; k_h; v_h]。
这样"沿输出维连续切一段"正好切出若干个完整 head（Megatron 的 qkv 交错布局同理）；
若按 [q_all; k_all; v_all] 排，连续切分就会把 q 和 k 劈开，必须再 permute。

本单元不覆盖：序列并行（Megatron 的 sequence_parallel，会把 LayerNorm/Dropout 也切分）、
fp16/bf16、流水线并行、通信与计算的重叠（overlap）。
"""

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 通信原语

def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """就地做 SUM allreduce 并返回该张量（gloo/CPU）。

    进程组由 launch.run_distributed 建好，本模块**从不建组**。
    world_size==1 或未初始化时是空操作，方便单进程调试。
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        tensor = tensor.contiguous()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def identity_reduce(tensor: torch.Tensor) -> torch.Tensor:
    """不做任何通信——只用于教学反证（证明 allreduce 是承重的，不是装饰）。"""
    return tensor


def gather_full(shard: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
    """把各 rank 的分片按 dim 拼回完整张量。

    只用于对比/调试/存 checkpoint，不在训练路径上——训练路径上每个 rank 只碰自己的分片。
    """
    if world_size == 1 or not dist.is_initialized():
        return shard
    shard = shard.contiguous()
    parts = [torch.empty_like(shard) for _ in range(world_size)]
    dist.all_gather(parts, shard)
    return torch.cat(parts, dim=dim)


# ---------------------------------------------------------------- 列并行

class _ColumnParallelFn(torch.autograd.Function):
    """前向恒等，反向对 dX 做一次 allreduce(SUM)。"""

    @staticmethod
    def forward(ctx, x, weight, bias, reduce_fn):
        ctx.save_for_backward(x, weight)
        ctx.reduce_fn = reduce_fn
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        # 每个 rank 只拿到自己那段输出维的梯度，所以 dX 是各 rank 的部分和，必须加起来。
        grad_x = ctx.reduce_fn(grad_out @ weight)
        flat_grad = grad_out.reshape(-1, grad_out.shape[-1])
        # dW/db 天然就是本 rank 的输出维分片：输入 x 是复制的，不需要任何通信。
        grad_weight = flat_grad.t() @ x.reshape(-1, x.shape[-1])
        grad_bias = flat_grad.sum(dim=0)
        return grad_x, grad_weight, grad_bias, None


class ColumnParallelLinear(nn.Module):
    """切输出维：输入复制、输出分片。等价于 nn.Linear 的一个"横向切片"。

    out_features 必须能被 world_size 整除（教学假设：不做 padding）。
    """

    def __init__(self, in_features, out_features, world_size, rank, reduce_fn=all_reduce_sum):
        super().__init__()
        assert out_features % world_size == 0, "输出维必须能被 world_size 整除"
        self.in_features = in_features
        self.out_features = out_features
        self.world_size = world_size
        self.rank = rank
        self.out_per_rank = out_features // world_size
        self.reduce_fn = reduce_fn
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features))
        self.bias = nn.Parameter(torch.empty(self.out_per_rank))
        self._reset_parameters()

    def _reset_parameters(self):
        """与 nn.Linear 一致的初始化（分片上的 fan_in 仍是 in_features）。"""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return _ColumnParallelFn.apply(x, self.weight, self.bias, self.reduce_fn)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"out_per_rank={self.out_per_rank}, rank={self.rank}/{self.world_size}"
        )


# ---------------------------------------------------------------- 行并行

class _RowParallelFn(torch.autograd.Function):
    """前向把各 rank 的部分和加起来（1 次 allreduce），反向完全恒等。"""

    @staticmethod
    def forward(ctx, x_local, weight, bias, reduce_fn):
        ctx.save_for_backward(x_local, weight)
        # 各 rank 只算自己那一段输入维的乘积，加起来才是完整的 y。
        partial = reduce_fn(x_local @ weight.t())
        # bias 是复制的（不切分），所以只在 allreduce 之后加一次。
        return partial + bias

    @staticmethod
    def backward(ctx, grad_out):
        x_local, weight = ctx.saved_tensors
        # 反向全是恒等：dY 在两个 rank 上完全相同（前向已 allreduce），
        # 各自乘自己的权重分片就得到自己那段 dX；dW 也只用到自己那段输入。
        grad_x_local = grad_out @ weight
        flat_grad = grad_out.reshape(-1, grad_out.shape[-1])
        grad_weight = flat_grad.t() @ x_local.reshape(-1, x_local.shape[-1])
        grad_bias = flat_grad.sum(dim=0)
        return grad_x_local, grad_weight, grad_bias, None


class RowParallelLinear(nn.Module):
    """切输入维：输入分片、输出复制。等价于 nn.Linear 的一个"纵向切片"。

    in_features 必须能被 world_size 整除（教学假设：不做 padding）。
    """

    def __init__(self, in_features, out_features, world_size, rank, reduce_fn=all_reduce_sum):
        super().__init__()
        assert in_features % world_size == 0, "输入维必须能被 world_size 整除"
        self.in_features = in_features
        self.out_features = out_features
        self.world_size = world_size
        self.rank = rank
        self.in_per_rank = in_features // world_size
        self.reduce_fn = reduce_fn
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank))
        self.bias = nn.Parameter(torch.empty(out_features))  # 复制，不切分
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.in_per_rank)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_local):
        return _RowParallelFn.apply(x_local, self.weight, self.bias, self.reduce_fn)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"in_per_rank={self.in_per_rank}, rank={self.rank}/{self.world_size}"
        )


# ---------------------------------------------------------------- 单设备参考模型

def _causal_mask(seq_len: int, device) -> torch.Tensor:
    """上三角（不含对角线）为 True 的因果掩码。"""
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


class ReferenceMiniGPTBlock(nn.Module):
    """单设备参考：pre-LN 的 MiniGPT 块（注意力 + MLP），不切分、不通信。

    权重布局与并行版本完全一致（qkv 按 head 交错），差别只在"切不切、通不通信"。
    """

    def __init__(self, d_model: int, d_hidden: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 head 数整除"
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)  # 每个 head 连续 3*head_dim 行 [q;k;v]
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)

    def forward(self, x):
        x = x + self._attention(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    def _attention(self, x):
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, self.n_heads, 3, self.head_dim)
        q, k, v = qkv.unbind(dim=3)                                  # 各 (B, T, H, hd)
        q = q.transpose(1, 2)                                        # (B, H, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)  # (B, H, T, T)
        scores = scores.masked_fill(_causal_mask(seq_len, x.device), torch.finfo(scores.dtype).min)
        out = scores.softmax(dim=-1) @ v                             # (B, H, T, hd)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        return self.out_proj(out)


# ---------------------------------------------------------------- 并行版 MiniGPT 块

class TensorParallelMiniGPTBlock(nn.Module):
    """张量并行版：2 个 head 切 2 个 rank（每 rank 1 个 head），MLP 走列并行→行并行。"""

    def __init__(self, d_model, d_hidden, n_heads, world_size, rank, reduce_fn=all_reduce_sum):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 head 数整除"
        assert n_heads % world_size == 0, "head 数必须能被 world_size 整除（按 head 切分）"
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.n_heads = n_heads
        self.world_size = world_size
        self.rank = rank
        self.head_dim = d_model // n_heads
        self.heads_per_rank = n_heads // world_size
        self.ln1 = nn.LayerNorm(d_model)  # 复制，不切分：两个 rank 各存一份完整参数
        self.qkv = ColumnParallelLinear(d_model, 3 * d_model, world_size, rank, reduce_fn)
        self.out_proj = RowParallelLinear(d_model, d_model, world_size, rank, reduce_fn)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = ColumnParallelLinear(d_model, d_hidden, world_size, rank, reduce_fn)
        self.fc2 = RowParallelLinear(d_hidden, d_model, world_size, rank, reduce_fn)

    def forward(self, x):
        x = x + self._attention(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    def _attention(self, x):
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x)                                            # (B, T, 3*hd*hpr)
        qkv = qkv.view(batch, seq_len, self.heads_per_rank, 3, self.head_dim)
        q, k, v = qkv.unbind(dim=3)                                  # 各 (B, T, hpr, hd)
        q = q.transpose(1, 2)                                        # (B, hpr, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(_causal_mask(seq_len, x.device), torch.finfo(scores.dtype).min)
        out = scores.softmax(dim=-1) @ v                             # (B, hpr, T, hd)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.head_dim * self.heads_per_rank)
        # 每个 rank 只算了自己那几个 head 的部分和；行并行的输出投影把它们 allreduce 合并。
        return self.out_proj(out)


# ---------------------------------------------------------------- 权重布局与载入

# (参数名, 切分维)：None = 复制不切分；0 = 切输出维（列并行）；1 = 切输入维（行并行）
PARAM_LAYOUT = (
    ("ln1.weight", None),
    ("ln1.bias", None),
    ("qkv.weight", 0),
    ("qkv.bias", 0),
    ("out_proj.weight", 1),
    ("out_proj.bias", None),
    ("ln2.weight", None),
    ("ln2.bias", None),
    ("fc1.weight", 0),
    ("fc1.bias", 0),
    ("fc2.weight", 1),
    ("fc2.bias", None),
)


def _param(model: nn.Module, dotted: str) -> torch.Tensor:
    """按 "fc1.weight" 这种点号路径取参数。"""
    module_name, _, attr = dotted.partition(".")
    return getattr(getattr(model, module_name), attr)


def load_reference_into_tp(ref: ReferenceMiniGPTBlock, tp: TensorParallelMiniGPTBlock) -> None:
    """单设备权重 → 并行模型权重。这一步就是一次 TP checkpoint 转换。"""
    world_size, rank = tp.world_size, tp.rank
    with torch.no_grad():
        tp.ln1.weight.copy_(ref.ln1.weight)  # LayerNorm 复制
        tp.ln1.bias.copy_(ref.ln1.bias)

        # qkv：输出维按 head 交错 → 连续切一段正好是若干个完整 head 的 [q;k;v]
        start = rank * tp.qkv.out_per_rank
        end = start + tp.qkv.out_per_rank
        tp.qkv.weight.copy_(ref.qkv.weight[start:end])
        tp.qkv.bias.copy_(ref.qkv.bias[start:end])

        # out_proj：切输入维，每个 head 占连续 head_dim 列
        start = rank * tp.out_proj.in_per_rank
        end = start + tp.out_proj.in_per_rank
        tp.out_proj.weight.copy_(ref.out_proj.weight[:, start:end])
        tp.out_proj.bias.copy_(ref.out_proj.bias)  # bias 复制

        tp.ln2.weight.copy_(ref.ln2.weight)
        tp.ln2.bias.copy_(ref.ln2.bias)

        start = rank * tp.fc1.out_per_rank
        end = start + tp.fc1.out_per_rank
        tp.fc1.weight.copy_(ref.fc1.weight[start:end])
        tp.fc1.bias.copy_(ref.fc1.bias[start:end])

        start = rank * tp.fc2.in_per_rank
        end = start + tp.fc2.in_per_rank
        tp.fc2.weight.copy_(ref.fc2.weight[:, start:end])
        tp.fc2.bias.copy_(ref.fc2.bias)


# ---------------------------------------------------------------- spawn 子进程入口

def run_tp_forward(
    rank: int,
    world_size: int,
    d_model: int = 8,
    d_hidden: int = 16,
    n_heads: int = 2,
    batch: int = 4,
    seq_len: int = 6,
    seed: int = 0,
    disable_comm: bool = False,
) -> dict:
    """并行块 vs 单设备参考：比前向输出、12 个参数梯度、输入梯度。

    进程组由 launch.run_distributed 的 worker 建好，这里**绝不再建**（重复建会 RuntimeError）。
    disable_comm=True 把 allreduce 换成恒等函数，用于反证测试。
    """
    reduce_fn = identity_reduce if disable_comm else all_reduce_sum

    torch.manual_seed(seed)
    ref = ReferenceMiniGPTBlock(d_model, d_hidden, n_heads)
    tp = TensorParallelMiniGPTBlock(d_model, d_hidden, n_heads, world_size, rank, reduce_fn)
    load_reference_into_tp(ref, tp)

    torch.manual_seed(seed + 1)
    x_ref = torch.randn(batch, seq_len, d_model)
    x_tp = x_ref.detach().clone()
    x_ref.requires_grad_(True)
    x_tp.requires_grad_(True)
    torch.manual_seed(seed + 2)
    # 用随机的固定上游梯度，而不是 sum(out^2) 这种对称损失：后者会掩盖符号/置换错误。
    upstream = torch.randn(batch, seq_len, d_model)

    out_ref = ref(x_ref)
    out_tp = tp(x_tp)
    out_err = (out_tp - out_ref).abs().max().item()

    (out_ref * upstream).sum().backward()
    (out_tp * upstream).sum().backward()
    dx_err = (x_tp.grad - x_ref.grad).abs().max().item()

    result = {
        "rank": rank,
        "world_size": world_size,
        "n_heads": n_heads,
        "head_dim": tp.head_dim,
        "heads_per_rank": tp.heads_per_rank,
        "qkv_out_per_rank": tp.qkv.out_per_rank,
        "pg_initialized": dist.is_initialized(),
        "pg_world_size": dist.get_world_size() if dist.is_initialized() else 0,
        "out_err": out_err,
        "dx_err": dx_err,
        "out_max_abs": out_ref.abs().max().item(),
        "disable_comm": disable_comm,
    }

    # 12 个参数逐个比：分片的先拼回完整形状，再对参考模型的完整梯度。
    for name, dim in PARAM_LAYOUT:
        ref_grad = _param(ref, name).grad
        tp_grad = _param(tp, name).grad
        full_grad = gather_full(tp_grad, dim, world_size) if dim is not None else tp_grad
        result[f"{name}_err"] = (full_grad - ref_grad).abs().max().item()

    # 旧接口别名：最早那版测试就是按 dW1/db1/dW2/db2 取的
    result["dW1_err"] = result["fc1.weight_err"]
    result["db1_err"] = result["fc1.bias_err"]
    result["dW2_err"] = result["fc2.weight_err"]
    result["db2_err"] = result["fc2.bias_err"]
    return result


def run_tp_layer_compare(
    rank: int,
    world_size: int,
    batch: int = 4,
    seed: int = 0,
    disable_comm: bool = False,
) -> dict:
    """单独验两个层：列并行 in=8/out=16，行并行 in=16/out=8，各自对上 nn.Linear。

    返回 8 个误差：每层的输出、输入梯度、权重梯度、偏置梯度。
    """
    reduce_fn = identity_reduce if disable_comm else all_reduce_sum
    col_in, col_out = 8, 16  # 列并行：输入 8 维、输出 16 维
    row_in, row_out = 16, 8  # 行并行：输入 16 维、输出 8 维（正好接得上列并行那层的输出）

    torch.manual_seed(seed)
    ref_col = nn.Linear(col_in, col_out)
    ref_row = nn.Linear(row_in, row_out)
    torch.manual_seed(seed + 1)
    x_col = torch.randn(batch, col_in)
    x_row = torch.randn(batch, row_in)
    torch.manual_seed(seed + 2)
    upstream_col = torch.randn(batch, col_out)
    upstream_row = torch.randn(batch, row_out)

    # ---- 列并行：输入复制、输出分片 ----
    col = ColumnParallelLinear(col_in, col_out, world_size, rank, reduce_fn)
    col_start = rank * col.out_per_rank
    col_end = col_start + col.out_per_rank
    with torch.no_grad():
        col.weight.copy_(ref_col.weight[col_start:col_end])
        col.bias.copy_(ref_col.bias[col_start:col_end])

    ref_x_col = x_col.clone().requires_grad_(True)
    tp_x_col = x_col.clone().requires_grad_(True)
    ref_y_col = ref_col(ref_x_col)
    tp_y_col = col(tp_x_col)
    (ref_y_col * upstream_col).sum().backward()
    (tp_y_col * upstream_col[:, col_start:col_end]).sum().backward()

    # ---- 行并行：输入分片、输出复制 ----
    row = RowParallelLinear(row_in, row_out, world_size, rank, reduce_fn)
    row_start = rank * row.in_per_rank
    row_end = row_start + row.in_per_rank
    with torch.no_grad():
        row.weight.copy_(ref_row.weight[:, row_start:row_end])
        row.bias.copy_(ref_row.bias)

    ref_x_row = x_row.clone().requires_grad_(True)
    tp_x_row = x_row[:, row_start:row_end].clone().requires_grad_(True)
    ref_y_row = ref_row(ref_x_row)
    tp_y_row = row(tp_x_row)
    (ref_y_row * upstream_row).sum().backward()
    (tp_y_row * upstream_row).sum().backward()

    return {
        "rank": rank,
        "world_size": world_size,
        "pg_initialized": dist.is_initialized(),
        "disable_comm": disable_comm,
        "col_out_err": (tp_y_col - ref_y_col[:, col_start:col_end]).abs().max().item(),
        "col_dx_err": (tp_x_col.grad - ref_x_col.grad).abs().max().item(),
        "col_dW_err": (col.weight.grad - ref_col.weight.grad[col_start:col_end]).abs().max().item(),
        "col_db_err": (col.bias.grad - ref_col.bias.grad[col_start:col_end]).abs().max().item(),
        "row_out_err": (tp_y_row - ref_y_row).abs().max().item(),
        "row_dx_err": (tp_x_row.grad - ref_x_row.grad[:, row_start:row_end]).abs().max().item(),
        "row_dW_err": (
            row.weight.grad - ref_row.weight.grad[:, row_start:row_end]
        ).abs().max().item(),
        "row_db_err": (row.bias.grad - ref_row.bias.grad).abs().max().item(),
    }
