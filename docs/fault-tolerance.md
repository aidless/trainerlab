# U7 容错恢复：字节、完整性与「崩了以后轨迹一致」

U7 只做一件可验证的事：把「训练容错」从口号变成三条能在 CPU 上重算的性质。

```bash
python3 -m pytest -q tests/test_checkpoint.py
```

## 1. 分片写不等于多写字节

`save_sharded(params, out_dir, world_size)` 把所有参数拼成一维后按 rank 切片，
每个 rank 只落自己那段，`manifest.json` 记形状、分片大小与**整份参数的 sha256**。

| 量 | 公式 | 谁在验 |
| --- | --- | --- |
| 总字节 | `numel × dtype_bytes`（与分片数无关） | `test_recovery_bytes_shrink_with_wider_sharding` |
| 每 rank 字节 | `ceil(总字节 / world_size)` | 同上 |
| 重读墙钟 | `总字节 / (world_size × bandwidth)` | 同上（`bandwidth` 是**声明值** 25 GB/s） |
| 分片大小 | `divmod` 余数分给前几个 rank | 四个 world_size 的往返测试 |

`numel` 不被 `world_size` 整除时照样工作：14 个元素分 3 片是 `[5, 5, 4]`，
往返后逐元素相等（`torch.equal`，不是 `allclose`）。

## 2. 坏一个字节就拒绝加载

`load_sharded` 先重算拼回的字节的 sha256，再与 manifest 比对，不符直接抛 `ValueError`。
测试里把 `rank0.pt` 里的第一个元素 `+1.0` 后写回，加载必须失败——
这是「fail-closed」，不是「尽量恢复」。

## 3. 恢复后的轨迹必须与未中断基线一致

最容易被糊弄的一条：文件写回去了，但训练从第 0 步重来，看上去也能跑。
测试让数据按**全局步号**取用：

- 基线：从初始参数一口气跑 6 步；
- 中断：跑 3 步 → 存档 → 重新加载 → 从**全局第 3 步**再跑 3 步；
- 断言两条轨迹逐元素**完全相等**（`atol=0, rtol=0`）。

如果恢复时把步号重置为 0，这条测试立刻红——这也是 `assume_divisible_shards` 之外
第二个「改坏必须红」的变异靶子。

## 4. 丢步数与检查点间隔

`recovery_cost(..., checkpoint_interval_steps, crashed_at_step)` 给出最近存档位置与丢步数：

- 间隔 100，第 237 步崩 ⇒ 回到 200，丢 37 步；
- 正好在第 200 步崩 ⇒ 丢 0 步；
- 第 99 步崩 ⇒ 丢 99 步（还没存过档）。

## 边界（别把这些当实测）

- 写盘是**单进程串行写多个文件**，不是真实的 rank 并行 I/O；`per_rank_bytes` 与并行墙钟
  是按带宽声明值算的账本，不是本机实测吞吐。
- 没有进程组、没有集合通信、没有异步/增量 checkpoint；`torchsnapshot`、Gemini、Oobleck、ReCycle
  的流水线与拓扑感知写入均**未实现**。
- 哈希校验是单机完整性检查，不覆盖静默数据损坏的端到端检测（没有 scrub、没有副本）。
