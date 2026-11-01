# 通信语义研究（v0.2）：环形载荷、DDP 分桶与不等分片加权

本报告只写三件能在本机重算的事：真实 p2p 载荷、默认 DDP 的集合通信次数、不等分片下的梯度偏差。
全部数字来自 `benchmarks/study_semantics.json` 与 `benchmarks/study_timing.json`；复算命令在文末。
**不包含**任何真实集群互连、GPU/NCCL 或吞吐结论。

## 1. 环形 AllReduce：公式 vs 实际发出的字节

`trainerlab/ring_allreduce.py:ring_traffic_stats` 临时包装 `dist.isend` / `dist.irecv`，
在调用原函数的同时累计 `tensor.numel() * tensor.element_size()`，`finally` 恢复原函数。
计数口径是**应用层 tensor 载荷**，不含协议头、重传或物理链路字节。

文献给的理想量是每个 rank 发送 `2(N-1)ceil(m/N)` 个元素（Patarasuk & Yuan 2009, JPDC，
"Bandwidth optimal all-reduce algorithms"，https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf ；
本仓 `bytes_moved_per_rank` 即其无 padding 形式 `2(N-1)/N * nbytes`）。

实测（world=2，两阶段各 1 条消息）：

| 张量 | 元素数 / dtype | 实测每条消息 | 实测总字节/rank | 公式理想字节 | 结论 |
|---|---|---|---|---|---|
| `float32` | 12 | 2 × 24 B | 48 B | 48 B | 整除，无 padding |
| `float32` | 10 | 2 × 20 B | 40 B | 40 B | world=2 时 10 可整除，无 padding |
| `float64` | 1 | 2 × 8 B | 16 B | 8 B | 补零到 2 个元素，**2 倍**开销 |

world=3、numel=12/10/1 的用例里每 rank 发出 4 条消息（两阶段各 2 条），
`12 → 4 × 4 元素 × 4 B = 64 B`，`10 → 64 B`（10 补到 12），`1 → 4 × 1 元素 × 8 B = 32 B`
（`tests/test_ring_instrument.py` 断言这三组精确值，并断言 `bytes_sent > ideal_bytes`）。
`world_size=1` 时消息数与字节数均为 0——环上没有一步。

这一步纠正了 v0.1 的一个表述：README 原写「rank 数增加时通信量不增长」，
正确说法是每 rank 通信量 **有界增长** `2*(N-1)/N`（N=2 为 1 倍，N→∞ 趋近 2 倍）。

## 2. 默认 DDP 到底发几次：首轮 ≠ 稳态

`trainerlab/ddp_study.py:run_bucket_study` 用 2 个 rank、固定数据、3 个 backward，
统计 `torch.profiler` 的 `gloo:all_reduce` 事件 `count`（同名事件会被 `key_averages` 聚合成一条，
必须读 `e.count` 才是真实调用次数）。模型 6 个参数共 **2,109,456 字节**（≈2.01 MiB）。

| 模式 | bucket_cap_mb | 每步 allreduce 次数 | 该步 hook 观测到的 bucket 字节 |
|---|---|---|---|
| 默认 reducer | 25 | 1 / 1 / 1 | —（C++ 侧，Python 钩子看不到） |
| 默认 reducer | 0.05 | **1 / 2 / 2** | — |
| comm hook | 25 | 1 / 1 / 1 | 2,109,456 / 2,109,456 / 2,109,456 |
| comm hook | 0.05 | **1 / 2 / 2** | 2,109,456 / (1,058,832 + 1,050,624) / 同左 |

三条读数：

1. **首轮只有 1 次**。安装的 torch 2.14.1 在 `torch/nn/parallel/distributed.py:153-154` 里
   `if static_graph or not find_unused_parameters: bucket_size_limits = [sys.maxsize]`，
   即首轮所有梯度进一个桶；后续迭代才按 `bucket_cap_mb` 重建（同文件 `reducer._rebuild_buckets()`，1776 行）。
   v0.1 时期只测了第一个 backward，于是「cap 改小也不变」被误读成「模型太小、参数少于最小桶」——
   实际是首轮根本不按 cap 分桶。**这是本轮最需要记下的方法论错误：单轮采样把稳态结论读成了机制结论。**
2. **稳态次数是 2 而不是 6**。单个参数超过 cap 时**不会被切开**，它与后续的小参数仍装在同一桶里，
   直到再加就超 cap 才封桶。本例两个 512×512 权重各 1,048,576 字节，都远超 0.05 MiB 的 cap
   （52,428.8 字节）；实测两桶 1,058,832 与 1,050,624 都不是「一个权重」的整数倍：
   `1,058,832 = 1,048,576 + 8,192 + 16 + 2,048`，`1,050,624 = 1,048,576 + 2,048`，
   合计恰为参数总字节 2,109,456。所以「集合通信次数 = 桶数」成立，但桶数既不是参数个数（6），
   也不是 `ceil(参数总字节/cap)`（本例为 41）——后者隐含了「大参数会被切成很多桶」的错误前提。
   桶内具体如何分组由 C++ reducer 决定，本仓只记录桶字节、未记录逐桶参数清单。
3. **默认路径的 Python 层拦不到**：`monkeypatch dist.all_reduce` 在默认 reducer 下计数为 **0**，
   而 hook 模式（hook 里自己调 `dist.all_reduce`）计数为 3（cap=25，1/步）与 5（cap=0.05，1+2+2）。
   要对默认路径计数只能用 profiler。已知 5 次显式 `all_reduce` 的控制实验给出
   `gloo:all_reduce = 5`、`c10d::allreduce_ = 5`，证明计数器本身能分辨多次调用。

注意：hook 模式会改变归约路径，只用于观测桶的字节切分；其耗时不可与默认 reducer 比较。
四种配置的梯度误差都在 1.49e-08 ~ 2.98e-08，说明换路径没有破坏语义。

## 3. 不等分片：默认均值梯度的偏差是可算的

设 rank r 的分片样本数为 `n_r`，总样本数 `N = Σ n_r`，分片梯度 `g_r`（与参数同形、按坐标）。
默认 DDP 的均值梯度是

    g_DDP = (1/W) Σ g_r

而全局 batch 梯度是

    g_GLOBAL = (1/N) Σ n_r g_r

两者之差（偏差）为

    bias = g_DDP - g_GLOBAL = Σ_r (1/W - n_r/N) g_r

**按坐标保留符号**再比较——v0.1 的探测里先取绝对值再比，会把正负抵消的坐标算错，
这条公式必须逐坐标验证。固定输出维、无掩码 MSE 时，样本数与 loss 归一化分母成正比，
所以「按样本数加权 loss」等价于按 `n_r/N` 加权梯度。

`run_uneven_study` 的做法：两个 rank 的分片互不相同；同一个步里，参考梯度都从**默认模型此刻的参数**
出发（否则跨步参数漂移会污染偏差归因）；加权版把本 rank 的 loss 乘以 `W * n_r / N` 再 backward，
使 `allreduce(SUM)/W` 后正好等于全局均值。

实测（sizes=(16,8)，3 步 SGD lr=0.1 momentum=0.9，逐项最大绝对误差）：

| 量 | 第 1 步 | 第 2 步 | 第 3 步 |
|---|---|---|---|
| 默认梯度 vs 全局 batch 梯度（实际偏差） | 5.403e-02 | 7.374e-02 | 8.356e-02 |
| 偏差公式预测 vs 实测偏差 | 2.61e-08 | 2.98e-08 | 2.05e-08 |
| 加权梯度 vs 全局 batch 梯度 | 1.49e-08 | 2.98e-08 | 2.24e-08 |
| 默认参数 vs 全局模型参数（累积偏差） | 5.403e-03 | 1.735e-02 | 2.788e-02 |
| 加权参数 vs 全局模型参数 | 1.49e-08 | 1.49e-08 | 1.49e-08 |
| 加权 momentum vs 全局模型 momentum | 1.49e-08 | 2.98e-08 | 2.98e-08 |

对照组 sizes=(8,8)（等大分片）：默认梯度 vs 全局、加权 vs 全局、参数与 momentum 全部在 1e-8 量级，
即等大时默认 DDP 本来就是对的——这排除了「加权代码本身在起作用」的假象。

三点结论：

- 偏差不是噪声，随步累积：第 3 步参数偏差 2.79e-02，比第 1 步大 5 倍。
- 加权 loss 修的是**语义**（等价于全局 batch），不保证收敛更好——本实验不测收敛质量。
- 等大分片是 Goyal et al. 2017（https://arxiv.org/abs/1706.02677）讨论的常见前提；
  不等大时的加权扩展是**本仓推导**，该文并未显式给出。

## 4. 重复测量与仿射成本模型：能外推多远

`scripts/measure_collectives.py` 单进程组建组一次，12 轮、每轮 2 次迭代、6 个尺寸 × 3 种实现，
每轮**随机化执行顺序**（各 rank 同 seed 以保证集合通信顺序一致），每种组合先预热一次不计入样本；
计时区只包住 Python 操作本身，`dist.barrier()` 与跨 rank 汇总都在计时区外；每个样本取
**各 rank 耗时的最大值**，原始逐 rank 数据全部落盘（每 rank 216 条观测 = 12 轮 × 6 尺寸 × 3 实现，墙钟 3.49 s）。

中位数（ms，仅作分布位置，不作性能排序）：

| 字节 | 显式环 | 内置 all_reduce | all_gather+求和 |
|---|---|---|---|
| 1 KB | 0.455 | 0.391 | 0.293 |
| 4 KB | 0.520 | 0.437 | 0.368 |
| 16 KB | 0.489 | 0.414 | 0.440 |
| 64 KB | 0.515 | 0.463 | 0.417 |
| 256 KB | 0.885 | 0.653 | 1.113 |
| 1 MB | 3.063 | 1.832 | 5.213 |

单发读数不可用：同一配置 12 轮里 16 KB 显式环出现 0.395 ~ 2.273 ms，64 KB 出现 0.396 ~ 4.002 ms。
所以下面只报**配对符号检验**（同轮同尺寸的两两差值），并按 Holm 校正 12 次比较：

| 字节 | 对比 | 中位差值 | 原始 p | Holm p |
|---|---|---|---|---|
| 1 MB | 显式环 − 内置 | +1.336 ms | 4.88e-04 | **0.0059** |
| 1 MB | gather+求和 − 内置 | +3.096 ms | 4.88e-04 | **0.0059** |
| 256 KB | gather+求和 − 内置 | +0.284 ms | 0.0386 | 0.386（不显著） |
| 1–64 KB | 显式环 − 内置 | — | 0.3877（四个尺寸相同） | 1.0（不显著） |
| 1–64 KB | gather+求和 − 内置 | — | 0.1460 ~ 0.3877 | 1.0（不显著） |

即：在本机 loopback 上，只有 1 MB 这一档能把「显式环比内置慢」与噪声分开，其余档分辨不出。
且 12 轮同属一个进程组会话、样本相关，符号检验只当**探索性**读数。

仿射模型 `t = a + b * bytes`（`trainerlab/cost_model.py:fit_affine`）按两种切分分别留出：

| 实现 | 切分 | 留出 RMSE | 留出 MAPE | 留出 R² | 测集 range |
|---|---|---|---|---|---|
| 显式环 | 区间内插值 | 0.151 ms | 19.7% | 0.317 | 0.366 ms |
| 显式环 | 大尺寸外推 | **1.475 ms** | **49.2%** | **−0.836** | 2.178 ms |
| 内置 | 区间内插值 | 0.074 ms | 12.6% | 0.525 | 0.215 ms |
| 内置 | 大尺寸外推 | 0.396 ms | 17.4% | 0.550 | 1.179 ms |
| gather+求和 | 区间内插值 | 0.277 ms | 29.8% | 0.448 | 0.745 ms |
| gather+求和 | 大尺寸外推 | **2.536 ms** | **53.7%** | **−0.530** | 4.100 ms |

读法（三条硬约束）：

1. **外推不可信**。显式环与 gather 方案的大尺寸外推 R² 为负，即不如直接用均值预测；
   只有内置实现的外推勉强为正（0.550）。任何「按拟合斜率预测更大张量」的说法都不成立。
2. **系数不可当带宽**。显式环区间内拟合的斜率是 2.52e-9 s/byte（≈397 MB/s），
   而大尺寸外推切分给出 4.87e-10 s/byte，差 5 倍；同一数据两种切分的系数不稳定。
   截距 0.42 ms 里混着 Python 解释、张量分配、clone 与本地拷贝，并不等于纯网络延迟。
   Thakur/Rabenseifner/Gropp 2005（IJHPCA，https://www.mcs.anl.gov/~thakur/papers/ijhpca-coll.pdf）
   的 alpha-beta 模型是 `T = α + nβ`（环上还多一项 `(p-1)/p * n * γ` 的归约代价）；
   本机固定 world 下，α、β、γ 与内存/拷贝/解释开销**不可分离**，所以本仓只报「仿射拟合的适用范围」，
   不声称测到了 α/β/γ。
3. **R² 不单独引用**。区间内显式环 R²=0.317 很低，说明线性模型解释不了大部分方差；
   报告同时给了测集 range 与方差，避免用 R² 掩盖量级。

## 5. 对实际训练的三条含义

1. **小桶的代价出现在第 2 步之后**。若在小模型上量「bucket 数」，测第一个 backward 会得到 1 次，
   与 cap 无关；要看稳态必须跑到第 2 次反向。这也是为什么 `bucket_cap_mb` 的调参不能靠单步 profiling。
2. **cap 不是参数切片大小**。桶按完整参数分组；本例两个大权重都超过 cap，实际每桶还包含其他小参数。
   所以直接用 `ceil(参数总字节/cap)` 估算通信次数会在本例高估：它隐含了大参数可被拆成很多桶的错误前提。
3. **不等分片不是免费的**。若各 rank 的样本数不等而仍用默认均值，梯度偏差与步数成累积关系
   （本实验 3 步到 2.79e-02 参数偏差）；要么按 `n_r/N` 加权 loss，要么保证分片等大。
   注意 `DistributedSampler(drop_last=False)` 会**补齐**到各 rank 样本数相同（可能重复少量样本），
   所以它本身不会造成这里的分片不等；真正会造成不等的是「自己按 rank 切数据而不补齐」，
   以及变长序列按 token 数而非样本数归一化的情形。

## 6. 边界与反证

- **环境**：CPU + gloo，world=2，单机 loopback；GPU/NCCL/多机**未验证**。
- **计时有噪声**：loopback 上同配置极差可达 10 倍（64 KB 档 0.396 ~ 4.002 ms）；中位数表只示分布位置，
  方向性结论只取下方配对符号检验，不做性能排序。
- **反证**（`scripts/check_study_mutations.py`，在临时副本跑真实 pytest，事后校验源码 sha256 未变）：
  注入「不累计发送字节」「去掉加权系数」「把偏差公式取绝对值」「把 allreduce 次数写死为 1」
  「把负斜率截断为 0」，5 个变异全部让**目标断言**变红（exit 1 且命中对应测试文件），
  正对照（未变异）exit 0。证据：`benchmarks/study_mutations.json`，`source_unchanged: true`。
  该文件**逐字节可复现**：落盘前抹掉 pytest 墙钟秒数与 profiler 的 USDT 时间戳/pid，
  两次独立运行得到同一 sha256；`tests/test_study_evidence.py` 守着这条性质（注入噪声必须变红）。
- **未覆盖**：通信与计算重叠、梯度累积、`find_unused_parameters=True` 或 `static_graph=True`
  下的分桶差异、fp16/bf16、PP/SP/EP、多 bucket 的显式构造、真实集群带宽。

## 7. 复算

```bash
cd trainerlab
python3 scripts/run_semantics_study.py     # → benchmarks/study_semantics.json（约 5 s）
python3 scripts/measure_collectives.py     # → benchmarks/study_timing.json（约 4 s）
python3 scripts/check_study_mutations.py   # → benchmarks/study_mutations.json（约 50 s，6 次 pytest）
python3 -m pytest                           # 全套件
```
