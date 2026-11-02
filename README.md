# trainerlab

**CPU 可跑的分布式训练教学仓。** 没有 GPU、没有多机也能跑通并验证的分布式训练核心机制，每个单元都配可复现的等价性测试与实测数字。

> 定位：不是训练框架，也不是性能模拟器。每个单元只回答一个问题，并用测试证明答案是对的。
> 为什么在 CPU 上做：分布式训练的教学难点在**语义**（谁同步了什么、切分后为什么还等价），
> 不在算力。用 gloo + 2 个本地进程就能把语义钉死，任何人 clone 下来装好 torch 就能复现。

## 三个单元（v0.1）

| 单元 | 回答的问题 | 文件 | 验证方式 |
|---|---|---|---|
| U1 环形 AllReduce | 环上到底传了什么？每个 rank 搬多少字节？实测延迟多少？ | `trainerlab/ring_allreduce.py` | 进程内模拟 vs `mean`；真实 gloo 点对点环 vs 内置 `all_reduce` vs `all_gather`+求和，三种实现整张量对比；`ring_traffic_stats` 另测每条消息的实际载荷字节 |
| U2 DDP 等价性 | DDP 到底做了什么？手动同步能不能复现它？ | `trainerlab/ddp_equivalence.py` | 手动 `allreduce(SUM)/N` vs `DistributedDataParallel` vs **单进程全局 batch**（含独立优化的参数/momentum 轨迹）逐步对比 |
| U3 张量并行 MiniGPT | 行/列切分后前向为什么还等价？梯度靠谁补齐？ | `trainerlab/tensor_parallel.py` | 2 进程切分模型 vs 单设备参考：输出、12 个权重梯度、输入梯度逐项对比，外加关通信反证 |
| 通信语义研究（v0.2） | 默认 DDP 首轮与稳态各发几次？不等分片偏差多大？仿射模型能外推吗？ | [docs/communication-study.md](docs/communication-study.md) | profiler 事件计数、comm-hook 桶字节、逐坐标偏差公式、12 轮随机顺序配对符号检验与留出拟合，5 个变异反证 |
| U4 性能建模 | 一 step 要多少 FLOPs、多少显存、多久？ | `trainerlab/perf_model.py` | 参数量与前向 FLOPs 对真实 torch 模型和 `FlopCounterMode` **逐值相等**（19,584 / 1,179,648） |
| U5 ZeRO 分片账本 | stage 1/2/3 省多少显存、多搬多少字节？还是同一个数学吗？ | `trainerlab/zero_sharding.py` | 三级分片的更新结果与单进程 Adam 逐元素相等；字节计数与推导式相等 |
| U6 流水线调度 | 气泡到底有多少？换调度能拿回多少？ | `trainerlab/pipeline_schedule.py` | 调度轨迹 vs 解析式 `(P-1)/(M+P-1)`，12 组配置差 ≤5.6e-17；GPipe P=2,M=2 另有手推锚点 |
| U7 容错恢复 | 分片存档多写字节吗？坏了怎么办？恢复后轨迹还一致吗？ | `trainerlab/checkpoint.py` | `numel` 不整除也逐元素往返相等；改一个字节必须拒绝加载；从全局步号续跑与未中断基线 `atol=0` 相等 |

U4–U6 的数字与限制见 [性能账本](docs/performance-model.md)；U7 的容错语义见 [容错账本](docs/fault-tolerance.md)；候选演进方向（含已核对文献）见 [v0.3 路线](docs/roadmap-v0.3.md)。

## 快速开始

```bash
# 1) 装 CPU 版 torch（有 GPU 也可以直接用自己的 torch）
pip install torch --index-url https://download.pytorch.org/whl/cpu
# 2) 装测试依赖（项目本身不需要打包安装，扁平布局直接可 import）
pip install -r requirements.txt
# 3) 跑全部单元
python3 -m pytest
```

七个单元共 **96 个用例**。本机 CPU、torch 2.14.1+cu130、gloo，固定
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 时整套约 **45–75 s**（本机三次观察，机器负载不同差别明显）。
分桶的具体次数依赖 PyTorch 版本；研究结果见 [通信语义研究](docs/communication-study.md)。
无需 GPU、无需网络、无需下载模型；后端是 gloo。

跑基准（可选，会起 2/4 个进程、约 20 秒）：

```bash
python3 scripts/bench_allreduce.py --out benchmarks/allreduce_loopback.json
```

## 实测数字（本机 CPU + gloo loopback，仅供参考）

**U2 DDP 等价性**（2 rank × 3 步，逐项最大绝对误差）：

| 对照项 | 第 1 步 | 第 2 步 | 第 3 步 |
|---|---|---|---|
| 手动同步 vs 局部梯度归约 | 0.0 | 0.0 | 0.0 |
| DDP vs 局部梯度归约 | 0.0 | 0.0 | 0.0 |
| DDP vs **单进程全局 batch 梯度** | 1.49e-08 | 1.49e-08 | 2.98e-08 |
| 参数 / 更新量 / momentum 状态（rank0） | 0.0 | 0.0 | 0.0 |
| 全局 batch 独立模型的参数 / 状态轨迹 | 9.31e-10 | 1.49e-08 | 1.49e-08 |

同时报出"局部梯度"与"同步后平均梯度"的差距（9.14e-02 / 1.81e-01 / 1.26e-01），
用来证明各 rank 数据确实不同——否则上面的等号是退化情形下白拿的。

**U3 张量并行**（2 rank，fp32）：

| 场景 | 输出误差 | 输入梯度误差 | 权重梯度最坏 |
|---|---|---|---|
| 正常（列并行 + 行并行 + head 并行） | 2.38e-07 | 4.77e-07 | 9.54e-07 |
| 反证：把 allreduce 换成恒等函数 | **0.5687** | **1.7498** | — |

反证那一行是这套测试可信的关键：关掉通信后误差必须大 6 个数量级，否则"等价"只是没在测。

**U1 环形 AllReduce**（一次实测，见 `benchmarks/allreduce_loopback.json`）：

| world / 张量字节 | 显式环 | 内置 all_reduce | all_gather+求和 |
|---|---|---|---|
| 2 / 4 KB | 0.95 ms | 2.16 ms | 1.59 ms |
| 2 / 256 KB | 30.07 ms | 11.32 ms | 6.42 ms |
| 4 / 4 KB | 1.09 ms | 1.37 ms | 1.15 ms |
| 4 / 256 KB | 66.35 ms | 29.41 ms | 15.51 ms |

⚠️ **这些耗时不要当成性能排序读。** loopback 上同一配置重复跑能差 2 倍以上（实测同一个
4-rank/256KB 用例出现过 48 ms 与 66 ms），且 gloo 的 `all_reduce` 用的算法由后端自选、本仓
**未验证**它是不是环。测试只断言"正确 + 耗时为正常数"，不断言谁快。

## 教学要点（每单元一句）

**U1 环形 AllReduce**：把张量切成 N 块，scatter-reduce（N-1 步，每步各 rank 累加一个块）+
allgather（N-1 步，每步转发已完整的块）。每个 rank 的通信量是 `2*(N-1)/N` 倍张量字节——
随 N **有界增长**（N=2 为 1 倍，N→∞ 趋近 2 倍），这是环形算法能扩展的根本原因。仓库里同时给了进程内算法模拟、
真实 gloo 点对点环形实现（`isend`/`irecv`，不用集合通信）、以及内置 `all_reduce` 与朴素
`all_gather`+求和的对照基准。补零（padding）只在元素数不能被 rank 数整除时才发生，
对应开销 `ceil(n/N)/(n/N)`。

**U2 DDP 等价性**：DDP 在 backward 时对梯度做 `allreduce(SUM)/world_size`，归约单位是 **bucket** 而不是单个参数。
仓库用同一份初始化、各 rank 不同的数据分片，逐步对比"手动同步"与"DDP 包装"的梯度与参数；
更关键的是再和一个**单进程吃全局 batch** 的模型对照（它自己独立做 SGD + momentum 更新），
证明"平均各 rank 局部梯度"就是"全局 batch 的梯度"——DDP 只是把这步藏进了 autograd 钩子。
**等大分片**时这个等号成立；分片不等大时默认均值有偏差，需按样本数加权（见研究文档第 3 节）。

**U3 张量并行**：列并行层（切输出维）前向各算各的、反向需要对 `dX` 做一次 allreduce；
行并行层（切输入维）前向得到部分和、需要一次 allreduce 才能变成完整输出，反向则是恒等。
多头注意力按 head 切分（每 rank 只算自己的 head，无需通信），最后靠行并行的输出投影把各
head 的部分和合并。**LayerNorm 是复制的，不切分**。qkv 权重按 head 交错排布，
所以"沿输出维连续切一段"正好切出若干个完整 head。

## 已知坑

- **多进程脚本必须写 `if __name__ == "__main__":`**，否则 `mp.spawn` 会在子进程重新执行
  主模块，报 `An attempt has been made to start a new process before the current process
  has finished its bootstrapping phase`。直接用 `python3 -c` 或 heredoc 跑也会踩到。
- 用 `FileStore`（临时目录）建组，避免 TCP 端口竞争；结果按 rank 落盘再读回，因为
  多进程队列的取出顺序不保证等于 rank 顺序。
- 进程组只在 `trainerlab/launch.py` 里建一次；worker 函数里再调 `init_process_group` 会崩
  （U2 最初就是在这里挂的，现在有测试守着"worker 不自己建组"）。

## Roadmap（未实现，勿当作已支持）

完整候选清单（13 个单元、每条都带已核对的 DOI/arXiv 号）见 [docs/roadmap-v0.3.md](docs/roadmap-v0.3.md)。近期三个：

- **U8 环形注意力 / 序列并行**：blockwise ring attention 的数值等价与 KV 流转字节（Ring Attention arXiv 2310.01889）。
- **U13 并行策略规划器**：用 U4–U6 的成本模型在显存/带宽预算下搜索组合（Alpa arXiv 2201.12023）。

v0.2 时代的 B/C/D 三项中，B（性能建模）已由 U4–U6 落地；C（通信库模拟）与 D（容错）分别对应 U11 与 U7。

## 边界声明

- 所有单元在 **CPU + gloo** 上验证；GPU/NCCL 上的行为与性能**未在本仓验证**，不要据此推断。
- 基准耗时来自单机 loopback（共享内存/TCP 环回），**不代表真实集群互连**，且噪声很大。
- 只覆盖 dense 全参数训练的主要并行语义；流水线只到**调度模型**层面（单位时间的 op 排程），
  没有真实的前向/反向执行；不覆盖 fp16/bf16 数值、序列并行、通信与计算重叠、梯度累积、多机。
- U4 的 step 时间是**解析模型 + 声明的硬件参数**，不是 benchmark；U6 的调度器是简化模型，
  不复现 Zero Bubble 论文的最优调度（实测反例见性能账本文档）。
- 仓库不是任何上游框架的分支或复刻；算法描述参考公开文献与 PyTorch 文档。

## 许可

MIT，见 [LICENSE](LICENSE)。
