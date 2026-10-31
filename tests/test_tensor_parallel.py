"""U3：张量并行——行/列切分 MiniGPT 块的前向与梯度等价于单设备参考。

三层验证，缺一不可：
1. 单层：ColumnParallelLinear / RowParallelLinear 各自对上 nn.Linear，
   并分别钉住"前向要不要通信""反向要不要通信"这两个结论；
2. 整块：head 并行注意力 + MLP，对单设备参考比输出、12 个参数梯度、输入梯度；
3. 反证：把 allreduce 换成恒等函数后必须**明显不等价**——否则等价性测试是空的。
"""

import inspect

import pytest

from trainerlab import tensor_parallel as tp_mod
from trainerlab.launch import run_distributed
from trainerlab.tensor_parallel import run_tp_forward, run_tp_layer_compare

TOL = 1e-5           # fp32 + gloo 的等价性容差（实测误差在 1e-7 量级）
SABOTAGE_TOL = 1e-2  # 关掉通信后误差必须超过这个量级，否则说明对比没咬住

PARAM_NAMES = (
    "ln1.weight", "ln1.bias",
    "qkv.weight", "qkv.bias",
    "out_proj.weight", "out_proj.bias",
    "ln2.weight", "ln2.bias",
    "fc1.weight", "fc1.bias",
    "fc2.weight", "fc2.bias",
)


@pytest.fixture(scope="module")
def block():
    """正常两进程跑一次，模块内所有测试共用（spawn 一次约 5 秒，不重复付）。"""
    return run_distributed(run_tp_forward, world_size=2, d_model=8, d_hidden=16, n_heads=2)


@pytest.fixture(scope="module")
def broken_block():
    """把 allreduce 换成恒等函数：用来证明通信是承重的。"""
    return run_distributed(
        run_tp_forward, world_size=2, d_model=8, d_hidden=16, n_heads=2, disable_comm=True
    )


@pytest.fixture(scope="module")
def layers():
    return run_distributed(run_tp_layer_compare, world_size=2)


@pytest.fixture(scope="module")
def broken_layers():
    return run_distributed(run_tp_layer_compare, world_size=2, disable_comm=True)


# ---------------------------------------------------------------- 整块等价性

def test_tp_forward_and_grads_match_reference_two_ranks(block):
    """前向输出 + 12 个参数梯度 + 输入梯度，全部对齐单设备参考。"""
    assert len(block) == 2
    for r in block:
        assert r["out_err"] < TOL, f"前向不等价: {r}"
        assert r["dx_err"] < TOL, f"输入梯度不等价: {r}"
        for name in PARAM_NAMES:
            assert r[f"{name}_err"] < TOL, f"{name} 梯度不等价: {r}"


def test_legacy_aliases_still_exposed(block):
    """旧接口 dW1/db1/dW2/db2 仍是 fc1/fc2 的别名，数值必须与主键一致。"""
    for r in block:
        assert r["dW1_err"] == r["fc1.weight_err"]
        assert r["db1_err"] == r["fc1.bias_err"]
        assert r["dW2_err"] == r["fc2.weight_err"]
        assert r["db2_err"] == r["fc2.bias_err"]


def test_ranks_agree_on_every_error(block):
    """两个 rank 算的是同一份完整结果，误差必须逐位一致（没有 rank 局部发散）。"""
    names = ("out_err", "dx_err") + tuple(f"{n}_err" for n in PARAM_NAMES)
    for name in names:
        assert abs(block[0][name] - block[1][name]) < 1e-12, name


def test_head_parallel_shard_is_exactly_one_head(block):
    """2 个 head 切 2 个 rank：每 rank 恰好 1 个 head 的 [q;k;v]（3*head_dim 行）。"""
    for r in block:
        assert r["world_size"] == 2
        assert r["n_heads"] == 2
        assert r["heads_per_rank"] == 1
        assert r["head_dim"] == 4
        assert r["qkv_out_per_rank"] == 3 * r["head_dim"] * r["heads_per_rank"]


def test_worker_never_reinitialises_process_group(block):
    """进程组由 launch.run_distributed 建好；worker 再 init 会直接 RuntimeError。

    两条独立证据：① 模块没把 launch 的建组函数引进自己的命名空间；
    ② 子进程里 dist 已经初始化且 world_size==2（真被 init 两次，spawn 会先崩掉）。
    """
    assert not hasattr(tp_mod, "_init_process_group"), "worker 不该自己建组（U2 就是在这挂的）"
    for r in block:
        assert r["pg_initialized"] is True
        assert r["pg_world_size"] == 2


# ---------------------------------------------------------------- 单层等价性

def test_column_parallel_linear_matches_reference(layers):
    """列并行：前向恒等（各算各的），反向 dX 需 allreduce，dW/db 天然是分片。"""
    for r in layers:
        assert r["col_out_err"] < TOL, r
        assert r["col_dx_err"] < TOL, r
        assert r["col_dW_err"] < TOL, r
        assert r["col_db_err"] < TOL, r


def test_row_parallel_linear_matches_reference(layers):
    """行并行：前向 allreduce 才得到完整输出；反向 dX/dW/db 全是恒等。"""
    for r in layers:
        assert r["row_out_err"] < TOL, r
        assert r["row_dx_err"] < TOL, r
        assert r["row_dW_err"] < TOL, r
        assert r["row_db_err"] < TOL, r


# ---------------------------------------------------------------- 反证（门必须能红）

def test_sabotage_row_parallel_without_allreduce_is_wrong(broken_layers):
    """反证 1：行并行前向去掉 allreduce → 只剩自己那一半，误差必须很大。"""
    for r in broken_layers:
        assert r["row_out_err"] > SABOTAGE_TOL, r
        # 列并行前向本来就不通信 → 关掉通信后依旧正确
        assert r["col_out_err"] < TOL, r


def test_sabotage_column_parallel_backward_without_allreduce_is_wrong(broken_layers):
    """反证 2：列并行反向去掉 allreduce → dX 只剩本 rank 的部分和。"""
    for r in broken_layers:
        assert r["col_dx_err"] > SABOTAGE_TOL, r


def test_sabotage_whole_block_without_comm_is_wrong(broken_block):
    """反证 3：整块关通信后，输出与输入梯度都必须明显不等价。"""
    for r in broken_block:
        assert r["out_err"] > SABOTAGE_TOL, r
        assert r["dx_err"] > SABOTAGE_TOL, r
