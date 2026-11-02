# trainerlab v0.3 演进路线：从「语义等价」到「系统账本」

> 生成于 2026-11-01。所有条目的一手来源都已按 DOI/arXiv 号核对过元数据（见每条的引用）；
> 未核实的说法一律标注「待核实」，不写进结论。

## 为什么扩：现在缺的是「系统账本」

v0.2 证明了四件事：环上到底搬多少字节、DDP 首轮与稳态各发几次、不等分片偏差多大、
loopback 计时能分辨到什么程度。但这四个问题都在**单个机制内部**。
真实训练框架的岗位问题（JD 职责 1–4）要的是**跨机制的账本**：

- 给定模型和集群，一 step 要多少 FLOPs、多少通信字节、多少显存、多久？
- ZeRO 到第几级划算？省下的显存换来多少通信？
- 流水线的气泡占多少？换调度（1F1B / zero-bubble）能拿回多少？
- 崩了以后回滚多少时间？checkpoint 打多频？

这四个问题都能在**纯 CPU** 上做出可复现的数值答案，且每个都能被独立公式或真实张量交叉验证。

## 候选单元（按「可验证性 × JD 相关性」排序）

| 编号 | 单元 | 交付什么 | 交叉验证方式 | 一手来源 |
|---|---|---|---|---|
| **U4 ✅ 已完成** | 性能建模 `perf_model` | 参数量/FLOPs/通信字节/显存/step 时间的解析模型 | 参数量与前向 FLOPs 对真实 torch 模型与 `FlopCounterMode` **逐值相等**（19,584 / 1,179,648） | PALEO（ICLR 2017, openalex W2752512710）、Megatron-LM（arXiv 1909.08053） |
| **U5 ✅ 已完成** | ZeRO 分片账本 `zero_sharding` | stage 1/2/3 的显存与通信字节，且**更新结果与单进程 Adam 逐元素相等** | 逐元素等价（world∈{1,2,4}×stage∈{0..3}）+ 字节/显存公式精确比对 | ZeRO（SC'20, doi 10.1109/sc41405.2020.00024）、PyTorch FSDP（VLDB 2023, doi 10.14778/3611540.3611569） |
| **U6 ✅ 已完成** | 流水线调度 `pipeline_schedule` | GPipe / 1F1B / 拆分反向（B 优先 / W 优先）的轨迹与气泡账本 | 轨迹依赖合法性与计数不变量；解析气泡与轨迹气泡 12 组差 ≤5.6e-17；P=2,M=2 手推 makespan=9 | GPipe（arXiv 1811.06965）、Megatron 大规模训练（SC'21, doi 10.1145/3458817.3476209）、Zero Bubble（arXiv 2401.10241） |
| U7 | 容错与恢复 `checkpoint_recovery` | 分片 checkpoint 的写入/恢复字节，崩一次的回滚步数与墙钟 | 恢复后训练轨迹与未中断基线逐步一致 | Gemini（SOSP'23, doi 10.1145/3600006.3613145）、Oobleck（SOSP'23, doi 10.1145/3600006.3613152）、ReCycle（SOSP'24, doi 10.1145/3694715.3695960） |
| U8 | 环形注意力 / 序列并行 `ring_attention` | blockwise ring attention 的数值等价与 KV 传递字节 | 与单设备 full attention 逐元素比对；字节计数器 | Ring Attention（arXiv 2310.01889）、StarTrail（NeurIPS 2025, doi 10.52202/085713-3796）、LASP（arXiv 2404.02882） |
| U9 | MoE 专家并行 `moe_ep` | token 路由、capacity factor、all-to-all 字节、负载不均衡度量 | 路由结果与参考实现一致；字节计数与容量溢出行为 | DeepSeek-V3（arXiv 2412.19437）、MoE 训练系统综述（Tsinghua 2025, doi 10.26599/tst.2025.9010169）、LAER-MoE（ASPLOS'26, doi 10.1145/3779212.3790180） |
| U10 | 低精度训练 `fp8_scaling` | FP8 e4m3/e5m2 的量化误差、per-tensor vs per-block 缩放、延迟缩放 | 与 bf16 基线逐元素比误差；缩放溢出/下溢边界 | FP8-LM（arXiv 2310.18313）、μnit Scaling（arXiv 2502.05967）、FP8-Flow-MoE（arXiv 2511.02302） |
| U11 | 集合通信调度合成 `collective_synth` | 给定拓扑合成 allreduce/alltoall 调度，与环形对比 | 调度合法性（每步每链路不超带宽）；端到端时间 vs 环 | TACCL（arXiv 2111.04867）、TACOS（MICRO'24, doi 10.1109/micro61859.2024.00068）、SyCCL（SIGCOMM'25, doi 10.1145/3718958.3750499） |
| U12 | 低通信训练 `diloco` | 内层多步 + 外层动量聚合，通信量下降倍数与收敛差距 | 与同步 SGD 在同等 FLOPs 下比对 loss 曲线 | DiLoCo（arXiv 2311.08105）、Decoupled DiLoCo（arXiv 2604.21428） |
| U13 | 并行策略规划器 `planner` | 在给定显存/带宽预算下搜索 DP/TP/PP/ZeRO 组合 | 用 U4–U6 的成本模型打分，与穷举最优比对 | Alpa（arXiv 2201.12023）、MegaScale（arXiv 2402.15627）、Mist（UofT 2024） |

## 本轮先做 U4 / U5 / U6 的理由

1. 三者互为输入：U4 的 step 时间要用 U5 的显存账本和 U6 的气泡系数；先做底层再做集成。
2. 三者都能被**真实张量或真实 torch 算子**交叉验证，不是自说自话的公式。
3. 做完这三个，「一 step 多久、显存够不够、气泡多大」这条主链就通了，U7/U13 才有落脚点。

## 本轮（U4/U5/U6）的实测结论

1. **对表是逐值的**：小模型参数量 19,584、前向 FLOPs 1,179,648，解析与 torch 完全相等；
   气泡解析式与调度轨迹在 12 组配置上最大差 5.55e-17。
2. **ZeRO 省的是谁**：7B 规格 world=8 的静态显存 76.95（stage0）→ 26.45（stage1）→ 18.04（stage2）
   → 9.62 GB（stage3）；stage1 省下的几乎全是优化器状态。
3. **气泡由优先级决定**：把反向拆成两个可调度单元，能让 P=4,M=8 的气泡从 0.2727 降到 0.1111；
   但「W 优先」的贪心反而比「B 优先」更差（makespan 30 vs 27）。所以本仓**不声称**复现
   Zero Bubble 的最优调度，只把它当作一个可测量的排程问题。
4. **一个模型的自我限制**：ZeRO-1/2 在本仓按 2N 计通信，与 stage0 的字节相同——省显存、不省字节，
   文档里已显式标注，避免被读成「ZeRO 免费」。

## 明确不做

- 不做真实多机、GPU、NCCL 实验（本机无 GPU 计算能力，见 README 边界声明）。
- 不把解析模型当带宽结论：拟合系数只用于本机 loopback，外推有效性在 v0.2 已实测为负 R²。
- 不追新框架的 API 复刻（Megatron/DeepSpeed 内部实现），只复刻**机制与其账本**。
