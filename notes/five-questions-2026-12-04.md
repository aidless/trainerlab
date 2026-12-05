# 五问审计 · trainerlab（2026-12-04）

> 对象：`/home/liuzewen/F:\deepseek/trainerlab`，入库 HEAD `bf2a4f3`。
> 体量：`trainerlab/` 11 个模块 1,760 行、`tests/` 11 个文件 1,068 行、`scripts/` 6 个 605 行，合计 **3,433 行**（`wc -l` 逐文件相加），7 个单元（U1–U7）+ v0.2 通信语义研究。
> **资源护栏**：`python3 scripts/resource-guard.py --check` → **exit 2**，唯一红维度是磁盘（95.89% 用量，报告自述「磁盘 crit：只告警，不熔断 CPU」），CPU/内存/GPU 三维绿。本报告**未跑 GPU、未装依赖、未 push**；所有命令 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15`，最长一条是整套 pytest（实测 90.5 s、峰值 RSS 1.03 GB），其余 <10 s。
> 本次交付：3 个 bug 修复 + 3 条回归测试（其中 1 条把文档结论变成门），`trainerlab/` 净 **−18 行**、测试 96→99。

---

## 第 1 节 性能能否 100×（先给基线；这个仓的「性能」是模型不是框架）

**先说清楚对象**：本仓没有 GPU、没有真实集群，`README` 与 `docs/performance-model.md` 自己写明「step 时间是**模型**，硬件参数是**声明值**」。所以 100× 的墙钟对象只有两个，逐一说。

### 1.1 整套验收（真墙钟，可复现）

```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q
99 passed  (WALL 90.51 s, MAXRSS 1057188 KB，单线程)
# 本次三次整跑均 exit 0；--collect-only 逐文件计数合计 99 = 96 旧 + 3 新
```
单线程 CPU、gloo，7 个单元 99 个用例。**没有可 100× 的空间**：耗时是 `torch.distributed` spawn + 训练循环本身，本仓是教学介质，不是性能对象。

### 1.2 唯一有「模型预测 vs 实测」的地方：环式 allreduce 的 α–β

实测数据 = `benchmarks/study_timing.json`（2 rank × 216 观测 = **432 条**，12 轮 × 6 尺寸 × 3 实现）。我按 `docs/communication-study.md` 的两种切分**独立复算**了中位数与留出误差：

```
sizes: [1024, 4096, 16384, 65536, 262144, 1048576]
ring 中位数(ms): [0.455, 0.52, 0.489, 0.515, 0.885, 3.063]
ring   interpolation             rmse=  0.151ms mape=19.7% r2=+0.317 slope=2.519e-09
ring   large_size_extrapolation  rmse=  1.475ms mape=49.2% r2=-0.836 slope=4.869e-10
归档 vs 复算 逐字段一致: True
```

**三个可以直接引用的坏消息**（这就是「预测偏差」）：
1. **大尺寸外推低估 67.5%**：用最小 4 档拟合，预测 1 MB = **0.995 ms**，实测 **3.063 ms**；留出 R² = **−0.836**（不如直接用均值）。
2. **系数不稳定 4.17×**：同一批数据两种切分给出 slope `2.519e-09` vs `4.869e-10` s/byte。
3. **区间内预测也没多强**：内插 R² 只有 **0.317**（RMSE 0.151 ms / MAPE 19.7%）。

样本内拟合（`trainerlab/perf_model.py:149 calibrate_ring`）：
```
$ python3 -c "from trainerlab.perf_model import calibrate_ring; print(calibrate_ring('benchmarks/study_timing.json'))"
{'alpha_s': 0.0004084047028262628, 'beta_s_per_byte': 2.4875645926843355e-09, 'r2': 0.9905949860146996, 'n_points': 6, 'physical_valid': True, ...}
```
与 `docs/performance-model.md:90` 写的 α=0.408405 ms / β=2.4875646e-09 / R²=0.990595 **一致到全部显示位**。

### 1.3 100× 在实现层的可能性（实测否决）

W=2 时环形算法在数学上就是「一步交换」（2(N−1)=2 段），但纯 Python 实现仍比内置慢：

```
$ 中位数（1 MB，12 轮，配对符号检验 p=0.0059/Holm 0.0059）
显式环 3.063 ms  内置 all_reduce 1.832 ms  gather+求和 5.213 ms
```
瓶颈是每次集合通信调用的固定开销 α≈0.408 ms（1 KB 档 0.455 ms ≈ 纯开销），不是带宽。要 100× 只能换 C++/NCCL 后端——那正好抹掉本仓的教学价值（「环上到底传了什么」）。

**裁决**：第 1 条**不采纳为性能目标**（本项目没有 100× 对象，硬凑只能靠换基线）。采纳的是把它变成**可引用的预测误差表**：外推 −67.5%（1 MB）/ R² −0.836 / slope 不稳定 4.17×，并已在本次把「外推无效」钉成回归门（见第 5 节第 1 条）。

---

## 第 2 节 能否删掉一半代码保留功能

**功能清单 = README 的三表七行**：U1 环式 allreduce、U2 DDP 等价性、U3 张量并行、U4 性能建模、U5 ZeRO 账本、U6 流水线调度、U7 容错恢复，外加 v0.2 通信语义研究（含 5 个变异反证）。每个单元各自带等价性测试：

```
$ OMP_NUM_THREADS=1 python3 -m pytest -q     # 改前
96 passed            # 7 单元 / 11 个测试文件；删任一单元 = 删对应测试与结论
```

**能删的只有重复实现，实测量级 1%**：`perf_model.calibrate_ring` 原先内联了一份 OLS（α/β/R²），与 `cost_model.fit_affine` + `evaluate` **逐位相同**：

```
cost_model: 0.00040840470282626281 2.4875645926843355e-09 0.99059498601469964
calibrate : 0.00040840470282626281 2.4875645926843355e-09 0.99059498601469964
完全一致: True
```
→ 本次把 `calibrate_ring` 改成复用 `cost_model`（`trainerlab/perf_model.py:149`，返回字段与数值全部不变，`r2` 用 `evaluate` 算），净减 18 行；函数仍满足原有断言（`test_ring_calibration_reads_committed_evidence` 未改一行、仍绿）。

**为什么不能真删一半**：3,433 行里 1,068 行是「等价性证明」本身（`tests/`），删测试=删功能（题面明令禁止）；1,760 行模块代码按单元一一对应，删一半意味着 U4–U7 里丢掉两三个单元，README 的七行功能表直接失效。没有更弱基线可换——它的「基线」就是 `torch.distributed` 自己的 DDP / 单进程 Adam，已经是标准答案。

**裁决**：**不采纳「删一半」**（做不到，且任何做法都是删功能）。实际采纳：删掉唯一那 18 行重复 OLS，收益是「α/β 只有一处实现」，代价 0（数值逐位不变，测试全绿）。

---

## 第 3 节 所有边界与漏洞（`path:line` + 可复现命令）

枚举方法：①并行度/调度参数的**非法取值** ②数值退化的**语义边界**（0 步、负气泡、空集）③**账本口径**（各并行维度是否都被算进 per-rank）④失败注入（checkpoint 改字节）⑤外部证据读取（JSON 缺字段）。

### 3.1 已修 bug A：`memory_bytes` 完全不除 `pp`，pp4 的静态显存被高估 4×

`trainerlab/perf_model.py:92`（改前）只按 `tp` 与 `zero_stage` 切分，`plan.pp` 一次没用到。实测：

```
pp=1: params=0.23GiB activations=0.04GiB total=1.88GiB
pp=2: params=0.23GiB activations=0.04GiB total=1.88GiB      ← 与 pp=1 完全相同
pp=4: params=0.23GiB activations=0.04GiB total=1.88GiB
pp=8: params=0.23GiB activations=0.04GiB total=1.88GiB
```
后果（`docs/performance-model.md:52-53` 的表，规格 n_layer=32/d=4096/vocab=128256）：

| 组合 | 改前静态显存 | 改后 |
|---|---|---|
| dp2 pp4 zero1 | 91.89 GB | **22.97 GB** |
| dp2 tp2 pp2 zero1 | 45.95 GB | **22.97 GB** |

两行世界大小都是 8、都是 zero1，每 rank 分片本就该相同——**修完它们才相等**，这是自检。更坏的是改前 pp4 的账本比 pp1 还大（流水线切走了层，显存却一分不省），会让「pp 省显存」的直觉被数据否定。

**修法**：`trainerlab/perf_model.py:99` `per_rank_params = n / (tp * pp)`，激活同步 `/ (tp * pp)`；`benchmarks/perf_study.json` 仅 2 行变化（`91.89→22.97`、`45.95→22.97`，其余 step 时间/MFU/ring 标定**逐字不变**）：

```
$ python3 scripts/run_perf_study.py && git diff --stat benchmarks/perf_study.json
 benchmarks/perf_study.json | 4 ++--          # 2 insertions(+), 2 deletions(-)
```
**回归测试**：`tests/test_perf_model.py:131 test_pipeline_parallelism_divides_per_rank_memory`（旧代码上必红：`pp=1` 与 `pp=4` 的 params 完全相同 → 实测 `旧实现 pp=1 vs pp=4 的 params 相等? True`）。

### 3.2 已修 bug B：非法并行度不报错，反而给出**看起来正常**的数字

```
$ python3 -c "from trainerlab.perf_model import *; print(step_time(TransformerSpec(), ParallelPlan(dp=-1), HardwareSpec()))"   # 旧代码
{'tokens': -1024, 'flops': -637802643456, 'compute_s': 1.417, 'dp_comm_s': 0.0, 'tp_comm_s': 0.0,
 'bubble_factor': 0.0, 'total_s': 1.417, 'tokens_per_s': -722.481, 'mfu_effective': 0.45}
```
`mfu_effective` 仍是 **0.450**（默认 mfu），负吞吐藏在中间字段里；`micro_batches=-3` 给出**负气泡 −0.5** 与 `tokens_per_s=-3273.5`；`dp=0/tp=0/pp=0` 抛裸 `ZeroDivisionError`（无信息）。

**修法**：`trainerlab/perf_model.py:66 _validate_plan`，在 `memory_bytes`（:92）与 `step_time`（:110）入口统一校验 `dp/tp/pp/micro_batches ≥ 1`、`zero_stage ∈ {0,1,2,3}`，报 `ValueError` 并指出字段。
**回归测试**：`tests/test_perf_model.py:146 test_invalid_parallel_plan_is_refused_not_silently_nonsense`（8 组非法输入 × 两个函数全部必须抛）。

### 3.3 未修但已确认的边界（写清为什么不动）

| 边界 | 实测 | 结论 |
|---|---|---|
| `micro_batches=0` 且 `pp>1` | `total_s=inf`、`bubble=1.0`、`tps=0.0` | 数学上一致（气泡 100%），保留为显式 inf；`_validate_plan` 反而把它拒了（0 不是正数）——若有人真要「零气泡外」的语义，需显式走 `bubble` 参数，见待办 |
| 空点集 `evaluate([])` / 字节数重复 `fit_affine` | `ValueError` | 已经是 fail-closed，不动 |
| 配对符号检验全零差 | `two_sided_p=1.0` | 正确（无非零对） |
| `holm` 单调性 | `running=max(...)` | 正确 |
| checkpoint 改一个字节 | 已有测试拒绝加载 | 正确，不重复 |
| `calibrate_ring` 读缺 `analysis` 的 JSON | `KeyError`（裸异常） | 同类问题，但它是研究脚本入口，优先级低；待办里给了修法 |

### 3.4 「把结论钉成门」这条本身也是边界

`docs/communication-study.md:157` 写「外推不可信」，但**此前没有任何测试会红**。本次新增 `tests/test_perf_model.py:158 test_ring_affine_cannot_extrapolate_to_large_sizes`：从 `benchmarks/study_timing.json` 取 ring 的 6 个中位数，用前 4 档拟合、后 2 档留出，断言 **留出 R² < 0 且 MAPE > 40%**。若未来有人「优化」出正 R²，门会红并强制改文档而不是悄悄改结论。

---

## 第 4 节 假设无限时间：重审方案，最贵的那个决定是什么

**最贵的决定：把「时间模型」建立在声明值硬件 + 本机 loopback 回填的 α/β 上，并且**在文档里如实标注**它不可外推。** 这个决定同时决定了三件事：

1. 所有 `total_s` / `mfu_effective` / 静态显存数字**只能用于排序**，不能当预测（`docs/performance-model.md:13-14` 已声明：`step 时间 = 解析模型 + 声明的硬件参数，不是本机实测带宽`）；
2. α/β 只在本机 world=2 有意义（`corr` 与 `latency=1e-5` 都是声明值），换集群必须重标定；
3. 一旦有人把表中的 24.355 s 当成「这台机器上 dp8 一步多久」，就会错 67.5% 量级（1 MB 那档已实测低估 67.5%）。

**回滚点与迁移成本**：
- 最小回滚：改 `HardwareSpec` 默认值（`trainerlab/perf_model.py:44`）+ `docs/performance-model.md` §3 表，30 分钟；模型公式不动。
- 结构性替代（更贵，1–2 天）：把「时间模型」拆成 `declared` 与 `measured` 两套账本——`measured` 侧只允许写进 `benchmarks/*.json` 里有观测的量（本仓已有：432 条 allreduce 观测、12 组调度轨迹、19,584 参数/1,179,648 FLOPs 逐值对表），`declared` 侧明确标注假设。**收益**：读者不可能再把声明值误读成实测；**代价**：多一层结构，教学仓反而不直观。
- 第二贵决定：**选 CPU+gloo 作为教学介质**。换来「零依赖可复现 + 语义可钉死」，代价是所有带宽/延迟结论与真实 GPU 集群无关（本仓对此完全诚实，没有一条 GPU 结论）。

**区分「真该改」与「只是更优雅」**：
- 真该改 = `memory_bytes` 漏 `pp`（已改，是错数不只是难读）；非法并行度静默给数（已改，是错数）；「外推无效」无门把守（已加门）。
- 只是更优雅 = 把 7 个账本合成统一 `Ledger` API、把 `HardwareSpec` 换成 dataclass 校验；它们不改变任何结论。

---

## 第 5 节 顶级工程师会怎么打磨（现状 → 改法 → 判据）

1. **已有：「外推无效」现在有门**。现状 = 只有文档一句话；改法 = 已加 `test_ring_affine_cannot_extrapolate_to_large_sizes`；判据 = 人为把 slope 改成 2.5e-9（外推切分）就该红——可用 `pytest -k extrapolate` 反向验证。
2. **`calibrate_ring` 的 α/β 应有单位断言**。现状 = 只断 `0 < alpha < 0.01`（`tests/test_perf_model.py:119`）；改法 = 同时断 `beta*n/…` 的物理量级并打印「每字节约 402 MB/s」的一致性；判据 = 用 1 KB 点外推得 ≤0.5 ms。
3. **`benchmarks/perf_study.json` 的 `static_mem_gb` 应有测试读它**。现状 = 只有生成脚本写、没有测试读；改法 = 断言 `dp2_pp4` 与 `dp2_tp2_pp2` 的 `static_mem_gb` 相等（本次自检的机读版）；判据 = 把 pp 修复回滚即红。
4. **校验前移到 `ParallelPlan.__post_init__`**。现状 = 到 `step_time`/`memory_bytes` 才校验；改法 = frozen dataclass 里 `__post_init__` 校验，构造即失败；判据 = `ParallelPlan(dp=0)` 在构造行就抛。
5. **`calibrate_ring` 的读入契约**。现状 = 缺 `analysis` 键 → 裸 `KeyError`；改法 = 与 `--config` 类似走显式 `ValueError('study JSON 缺 analysis.summaries')`；判据 = 造 3 种坏 JSON 必须给出可读错误（参考 roofline-lint 的同款修复）。
6. **把七单元的「声明的」与「实测的」列进同一张表**（README 已部分做到），并给每个声明值一个 `source` 字段；判据 = 任一 `total_s` 都能追到「哪几个数是实测、哪几个是声明」。
7. **`scripts/check_unit_mutations.py` 的变异反证跑进 `make eval`**。现状 = 独立脚本、需手动跑；改法 = `make eval` 追加 `python3 scripts/check_unit_mutations.py`；判据 = 注入一个已知变异必须 exit≠0。

---

## 待办

- [ ] **P0** 把整套 pytest 的耗时与用例数写进 README（本次实测 96→99 用例、exit 0；README 仍写「96 个用例、45–75 s」）。
- [ ] **P0** `micro_batches=0` 的语义定稿：要么明确拒绝（当前 `_validate_plan` 已拒），要么允许并输出 `bubble=1.0` 的显式 inf；文档同步一句。
- [ ] **P1** `calibrate_ring` 的坏 JSON 报错改成显式 `ValueError`（当前裸 `KeyError`）。
- [ ] **P1** 新增测试：读 `benchmarks/perf_study.json` 断言两个 pp 行的 `static_mem_gb` 相等（把本次自检变成门）。
- [ ] **P1** `ParallelPlan` 校验前移到 `__post_init__`。
- [ ] **P2** `make eval` 串上 `scripts/check_unit_mutations.py`，让「门必须能红」有 CI 证据。
- [ ] **P2** 若要做「声明值 vs 实测值」双账本，先在 `docs/performance-model.md` 加一列 `source` 再改代码（先纸面后实现）。

## 五条裁决一览

| 问题 | 裁决 | 关键证据 |
|---|---|---|
| 性能 ×100 | **不采纳**（无 100× 对象）；采纳把预测偏差量化 | 外推低估 **67.5%**（0.995 vs 3.063 ms）、R²=−0.836、slope 两种切分差 **4.17×** |
| 删一半代码 | **不采纳**；实删唯一重复 OLS（净 −18 行） | `calibrate_ring` 与 `cost_model` 输出 17 位相同；`tests/` 1,068 行就是功能证明本身 |
| 边界与漏洞 | **采纳并已修 2 个真 bug**（pp 漏算、非法并行度静默给数）+ 未修项给理由 | `91.89/45.95→22.97/22.97`；`dp=-1` 旧代码 mfu 仍 0.450 |
| 无限时间重审 | 最贵决定 = 时间模型建立在声明值硬件上 | 回滚点 `HardwareSpec` + 文档 §3；结构替代 1–2 天 |
| 顶级工程师打磨 | 7 条，全部带判据 | 见第 5 节 |

**一句话**：这个仓的数学与文档诚实度都很高（99 个等价性测试、GFLOPS/参数逐值对表、R²<0 自己写进文档），但「账本口径」这一层有真漏洞——**`pp` 维度根本没进显存账本**（91.89 GB 的静态显存，真值 22.97 GB），而非法并行度会让 MFU 显示正常的 0.450；本次都修了并给了必红的回归测试，另外把「外推不可信」从一句话变成了会红的门。
