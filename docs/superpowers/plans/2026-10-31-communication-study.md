# Communication semantics study Implementation Plan

> **For agentic workers:** Use executing-plans for parent-owned tasks. Follow RED → GREEN before implementation.

**Goal:** 将教学实现推进到可复算的机制研究：测量发送载荷、检验 DDP 分桶、推导并修正不等分片偏差、检验简单通信成本模型的适用范围。

**Architecture:** 保留原有三单元。增加独立实验模块、结构化原始结果与中文推导报告；默认 DDP profiler 与改变归约路径的 hook 对照分开记录。

**Tech Stack:** Python、PyTorch CPU/gloo、pytest、stdlib。

**Spec:** 本文的 Global Constraints 和各任务接口构成本轮规格；用户反馈为“研究不够深入”。

## Global Constraints

- BASE: `2192d3a4e9ceca3c6b456602fd683789d4040b52`；本地分支 `study/communication-semantics`；不推送。
- 不把 loopback 数据当集群互连性能，不把拟合系数当纯网络延迟/带宽。
- 每次本地实验仅小范围 smoke；不启动长扫描。
- 字节计数口径是应用层发送/接收 tensor payload，不含协议头、重传或物理链路字节。
- mean loss 的加权按真实归一化分母；本实验固定输出维时可用样本数。
- 模型拟合保留负系数并标记物理不可解释，不挑最小耗时作为无噪真值。

## Review Focus

- 分桶首轮不能代替稳态；各步单独记录。
- 不等分片偏差必须比较有符号坐标，不能用绝对值替代向量推导。
- world=1 计数应为零；padding 及 float64 的载荷要按实际 tensor 统计。
- 时间测量采用各 rank 最大耗时；barrier 和跨 rank 汇总不在计时区。
- 插值留出和大尺寸外推分别报告，零方差测集不输出伪 R²。

## Task 1: Ring payload instrument

Files: `trainerlab/ring_allreduce.py`, `tests/test_ring_instrument.py`。

Produces: `ring_traffic_stats(rank: int, world_size: int, numel: int) -> dict`。

- [x] 测试先失败：缺少实际消息/载荷统计。
- [x] 在真实 isend/irecv 外包装记录 tensor.numel()*element_size，调用原函数，finally 恢复；与原始输出核对。
- [x] 验证整除、不整除、小张量、world=1、载荷类型；注入漏计和错误公式反证。

## Task 2: DDP mechanism study

Files: `trainerlab/ddp_study.py`, `tests/test_ddp_study.py`。

Produces: `run_bucket_study(rank, world_size) -> dict`, `run_uneven_study(rank, world_size, sizes=(16,8), steps=3) -> dict`。

- [x] RED：缺少实验接口。
- [x] 默认 DDP：大/小 cap 各测 3 步，按 profiler event.count 统计 backend allreduce，验证 Python 调用钩子不能观测默认 C++ 路径。
- [x] hook 对照：记录实际 bucket bytes，执行 SUM/world；逐步核对梯度及参数字节闭合，不用于性能结论。
- [x] 真实 DDP 默认/加权/独立全局模型三步 SGD momentum，逐 rank 校验梯度、参数、状态；有符号公式预测默认偏差。
- [x] GREEN 与去除加权的反证。

## Task 3: Measurement and cost model

Files: `trainerlab/cost_model.py`, `tests/test_cost_model.py`, `scripts/measure_collectives.py`。

Produces: affine fit/evaluate、重复耗时摘要与配对符号检验；JSON 原始观测。

- [x] 合成精确直线、负斜率、留出失配、配对差异的 RED。
- [x] 实现 OLS 及插值/外推留出，不以训练误差宣称推广能力。
- [x] 单次进程组、随机顺序、多轮采样、线程数固定、warmup、整张量正确性、记录 rank 最大耗时。
- [x] tiny smoke 落盘；仅给本机小样本探索结果。

## Task 4: Evidence and handoff

Files: `docs/communication-study.md`, `benchmarks/study_*.json`, `scripts/run_semantics_study.py`, README。

- [x] 把推导、已核验一手来源、探测纠错与边界写入报告。
- [x] 报告数字逐项回指 JSON；README 纠正 ring 扩展性、按 bucket 通信与不等分片边界。
- [x] 全套件、最终 BASE→HEAD 审查、本地提交。

## Rulings

- 子代理 c635cf9d 与 ca4c8274 因沙箱启动失败，无交付；主会话接手，不把空返回当完成。
- 本轮采用已有独立 trainerlab 仓内新分支；没有并发写者，避免另建路径导致脚本入口漂移。
