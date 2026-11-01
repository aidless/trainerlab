"""U1：环形 AllReduce——进程内算法模拟 + 真实 gloo 显式 p2p 环形通信基准。

教学要点：
1. 环形 allreduce = reduce-scatter（N-1 步）+ allgather（N-1 步）；
2. 每步每个 rank 只发一块、只收一块，理想通信量 2*(N-1)/N 倍张量字节，
   与 rank 数无关地渐进摊平；
3. 真实环形用 isend/irecv 成对挂起再 wait，否则同步发送会死锁；
4. 块长不能被 rank 数整除时必须补齐（padding），多出的字节要如实计入；
5. gloo 自带的 dist.all_reduce 只是**不透明基线**：它的内部算法由后端自行选择、
   不对外承诺，本模块不声称它是 ring 实现，也不拿它代表环形算法。

索引推导（本文件的正确性核心，两条公式都化简成「收到自己同号块」）：
- scatter-reduce 第 s 步：rank r 发第 (r-s) 块，从左邻收到第 (r-s-1) 块并累加。
  左邻发的正是它的第 (left-s) = (r-1-s) = (r-s-1) 块，所以收到的块号就是自己的块号。
- allgather 第 s 步：rank r 发第 (r-s+1) 块，从左邻收到第 (r-s) 块。
  左邻发的正是它的第 (left-s+1) = (r-s) 块，同样同号。
"""

from time import perf_counter

import torch
import torch.distributed as dist

# 两个阶段各用一个 p2p tag：reduce-scatter 与 allgather 的消息不会串台
_RS_TAG = 101
_AG_TAG = 102


def _chunk_bounds(n: int, world: int) -> list:
    """把 n 个元素切成 world 份，余数摊给前面的块（块长差不超过 1）。"""
    base, rem = divmod(n, world)
    sizes = [base + (1 if i < rem else 0) for i in range(world)]
    bounds, start = [], 0
    for s in sizes:
        bounds.append((start, start + s))
        start += s
    return bounds


def padded_chunk_elems(numel: int, world: int) -> int:
    """等长分块时每块的元素数 ceil(numel/world)——真实环形通信要求各块等长。"""
    return -(-numel // world)


def rank_input(rank: int, numel: int) -> torch.Tensor:
    """每个 rank 一份互不相同的输入（各 rank 数据相同会让正确性校验退化）。"""
    g = torch.Generator().manual_seed(1000 + rank)
    return torch.randn(numel, generator=g)


def expected_sum(world: int, numel: int) -> torch.Tensor:
    """所有 rank 输入的逐元素和——环形 allreduce 的正确结果（求和语义）。"""
    return sum(rank_input(r, numel) for r in range(world))


def ring_allreduce_local(tensors: list) -> list:
    """在进程内模拟环形 allreduce，返回每个 rank 的**均值**结果。

    逐步快照模拟真实的环上传递（rank r 的左邻是 (r-1)%N，数据向右流动）。
    支持 n 不能被 world 整除、world=1、n<world（部分块为空）与多维张量
    （按 numel 切块，输出还原成输入形状）。输入张量不被修改。
    """
    if not tensors:
        raise ValueError("至少需要一个张量")
    shape = tensors[0].shape
    for i, t in enumerate(tensors):
        if t.shape != shape:
            raise ValueError(f"rank {i} 形状 {tuple(t.shape)} 与 rank 0 的 {tuple(shape)} 不一致")
    world = len(tensors)
    n = tensors[0].numel()
    bounds = _chunk_bounds(n, world)
    chunks = [[t.reshape(-1)[a:b].clone() for (a, b) in bounds] for t in tensors]

    # 阶段一：scatter-reduce，共 world-1 步
    for s in range(1, world):
        prev = [[c.clone() for c in chunks[r]] for r in range(world)]
        for r in range(world):
            recv_i = (r - s - 1) % world
            left = (r - 1) % world
            chunks[r][recv_i] = chunks[r][recv_i] + prev[left][recv_i]

    # 阶段二：allgather，共 world-1 步
    for s in range(1, world):
        prev = [[c.clone() for c in chunks[r]] for r in range(world)]
        for r in range(world):
            recv_i = (r - s) % world
            left = (r - 1) % world
            chunks[r][recv_i] = prev[left][recv_i]

    return [torch.cat(chunks[r]).reshape(shape) / world for r in range(world)]


def bytes_moved_per_rank(world: int, nbytes: int) -> float:
    """理想通信量：2*(N-1)/N * 张量字节（每个 rank 的发送字节数）。

    推导：reduce-scatter 与 allgather 各 N-1 步，每步只发一个 nbytes/N 的等长块，
    合计 2*(N-1)*(nbytes/N)。

    这是**理想值**：它假定张量能被 N 整除、块等长、不需要 padding。
    n 不能被 N 整除时，真实实现要把张量补齐到 ceil(n/N)*N 个元素，
    多出的零元素也要跟着环走一遍，实际字节见 bytes_moved_per_rank_padded。
    """
    return 2 * (world - 1) * nbytes / world


def bytes_moved_per_rank_padded(world: int, numel: int, itemsize: int) -> float:
    """考虑 padding 后每个 rank 实际发送的字节：2*(N-1)*ceil(n/N)*itemsize。

    推导：每一步发一个等长块，块长必须是 ceil(n/N)（元素），两阶段共
    2*(N-1) 步。所以实际字节 = 2*(N-1)*ceil(n/N)*itemsize。

    与理想值的关系：padding 把张量从 n 补到 world*ceil(n/N) 个元素，
    多补的 (world*ceil(n/N) - n) 个零元素同样要走环。
    - n 能被 world 整除时 ceil(n/N)=n/N，两者相等（无开销）；
    - 不能整除时实际字节严格更大，倍数 = ceil(n/N) / (n/N)，
      即 padded_bytes_per_rank / bytes_moved_per_rank（见 bench 的 padding_overhead）。
    """
    return 2 * (world - 1) * padded_chunk_elems(numel, world) * itemsize


def ring_reduce_scatter_allgather(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """在已初始化的 gloo 进程组上，用显式 p2p（isend/irecv）跑环形 allreduce，返回**和**。

    - 等长块：先 flatten，再 padding 到 world*ceil(n/world) 个元素，因此 n 不能被
      world 整除（含 n < world）也能跑；padding 出的零元素不影响求和（末尾截断）；
    - world_size=1 时环上没有一步，直接返回输入副本；
    - 返回值与 x 同形，是各 rank 输入之和（不是均值）。
    """
    flat = x.reshape(-1)
    n = flat.numel()
    if world_size == 1:
        return flat.clone().reshape(x.shape)

    chunk = padded_chunk_elems(n, world_size)
    buf = torch.zeros(chunk * world_size, dtype=flat.dtype)
    buf[:n] = flat
    chunks = [buf[i * chunk : (i + 1) * chunk].clone() for i in range(world_size)]

    right = (rank + 1) % world_size
    left = (rank - 1) % world_size

    # 阶段一：scatter-reduce，发第 (r-s) 块，收第 (r-s-1) 块并累加
    for s in range(1, world_size):
        send_i = (rank - s) % world_size
        recv_i = (rank - s - 1) % world_size
        recv_buf = torch.empty(chunk, dtype=flat.dtype)
        send_req = dist.isend(chunks[send_i], dst=right, tag=_RS_TAG)
        recv_req = dist.irecv(recv_buf, src=left, tag=_RS_TAG)
        recv_req.wait()
        send_req.wait()
        chunks[recv_i] = chunks[recv_i] + recv_buf

    # 阶段二：allgather，发第 (r-s+1) 块，收第 (r-s) 块
    for s in range(1, world_size):
        send_i = (rank - s + 1) % world_size
        recv_i = (rank - s) % world_size
        recv_buf = torch.empty(chunk, dtype=flat.dtype)
        send_req = dist.isend(chunks[send_i], dst=right, tag=_AG_TAG)
        recv_req = dist.irecv(recv_buf, src=left, tag=_AG_TAG)
        recv_req.wait()
        send_req.wait()
        chunks[recv_i] = recv_buf

    return torch.cat(chunks)[:n].reshape(x.shape)


def ring_allreduce_distributed(rank: int, world_size: int, numel: int) -> dict:
    """真实 gloo 链路上的环形 allreduce（isend/irecv），返回与期望和的误差。"""
    x = rank_input(rank, numel)
    itemsize = x.element_size()
    total = ring_reduce_scatter_allgather(x, rank, world_size)
    expected = expected_sum(world_size, numel)
    return {
        "rank": rank,
        "max_err": (total - expected).abs().max().item(),
        "chunk_elems": padded_chunk_elems(numel, world_size),
        "padded_bytes_per_rank": bytes_moved_per_rank_padded(world_size, numel, itemsize),
        "ideal_bytes_per_rank": bytes_moved_per_rank(world_size, numel * itemsize),
        "sum_checksum": total.sum().item(),
    }


def _timed(fn, iters: int) -> tuple:
    """跑 iters 次取平均，返回 (平均秒, 末次输出)。"""
    if iters < 1:
        raise ValueError("iters 必须 >= 1")
    out = None
    t0 = perf_counter()
    for _ in range(iters):
        out = fn()
    return (perf_counter() - t0) / iters, out


def _gloo_ring(x: torch.Tensor, world_size: int) -> torch.Tensor:
    """在已建好的进程组上跑一次环形 allreduce（显式 p2p），返回结果张量。"""
    return ring_reduce_scatter_allgather(x, dist.get_rank(), world_size)


def gloo_allreduce_bench(rank: int, world_size: int, numel: int = 4096, iters: int = 5) -> dict:
    """三种实现的正确性与耗时对比：环形(isend/irecv) / 内置 all_reduce / all_gather+求和。

    设计要点：
    - 输入是 rank-distinct（见 rank_input）：各 rank 数据不同，结果无法靠「抄自己」蒙对；
    - 计时前先 warmup 各跑一遍（建连、缓冲分配），warmup 不计入任何 ms；
    - 正确性用**整张量的 max error** 对照 expected_sum，而不是只看 checksum
      （checksum 相同不代表每个元素都对）；
    - 内置 all_reduce 的算法由 gloo 后端自行选择、不对外承诺，这里只当不透明基线
      测时间，**不声称它是 ring 实现**；
    - 环形实现要求等长块，n 不能被 world 整除时会 padding，所以另外报出
      padded_bytes_per_rank 与 padding_overhead（= 实际字节 / 理想字节）。
    """
    x = rank_input(rank, numel)
    expected = expected_sum(world_size, numel)

    # warmup：先把建连/缓冲分配做掉，warmup 不计入任何计时
    _gloo_ring(x, world_size)
    _clone_all_reduce(x)
    _all_gather_sum(x, world_size)
    dist.barrier()

    # 注意：_timed 返回的是**秒**（变量名带 _s），下面输出时才换算成毫秒
    ring_s, ring_out = _timed(lambda: _gloo_ring(x, world_size), iters)

    dist.barrier()
    allreduce_s, allreduce_out = _timed(lambda: _clone_all_reduce(x), iters)

    dist.barrier()
    allgather_s, allgather_out = _timed(lambda: _all_gather_sum(x, world_size), iters)

    itemsize = x.element_size()
    padded = bytes_moved_per_rank_padded(world_size, numel, itemsize)
    ideal = bytes_moved_per_rank(world_size, numel * itemsize)
    return {
        "rank": rank,
        "world_size": world_size,
        "numel": numel,
        "ring_max_err": (ring_out - expected).abs().max().item(),
        "allreduce_max_err": (allreduce_out - expected).abs().max().item(),
        "allgather_max_err": (allgather_out - expected).abs().max().item(),
        "ring_ms": ring_s * 1e3,
        "allreduce_ms": allreduce_s * 1e3,
        "allgather_ms": allgather_s * 1e3,
        "ring_busbw_GBps_ideal": (ideal / ring_s / 1e9) if ring_s > 0 else 0.0,
        "padding_overhead": (padded / ideal) if ideal > 0 else 1.0,
        "chunk_elems": padded_chunk_elems(numel, world_size),
        "ideal_bytes_per_rank": ideal,
        "padded_bytes_per_rank": padded,
        "ring_checksum": ring_out.sum().item(),
    }


def _clone_all_reduce(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    dist.all_reduce(y)
    return y


def _all_gather_sum(x: torch.Tensor, world_size: int) -> torch.Tensor:
    parts = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(parts, x.clone())
    return torch.stack(parts).sum(dim=0)


def ring_traffic_stats(rank: int, world_size: int, numel: int,
                       dtype=torch.float32) -> dict:
    """记录真实 p2p API 的 tensor payload；不代表包含协议开销的线上字节。

    仅用于单线程实验进程：临时包装 dist.isend/irecv，仍调用原始函数，finally 恢复。
    计数独立于通信量公式；默认不在性能计时路径启用。
    """
    if numel < 1:
        raise ValueError('numel must be positive')
    original_send, original_recv = dist.isend, dist.irecv
    stats = dict(messages_sent=0, messages_recv=0, bytes_sent=0, bytes_recv=0)
    phases = {}

    def send(tensor, *args, **kwargs):
        request = original_send(tensor, *args, **kwargs)
        stats['messages_sent'] += 1
        stats['bytes_sent'] += tensor.numel() * tensor.element_size()
        tag = str(kwargs.get('tag', 0))
        phases[tag] = phases.get(tag, 0) + 1
        return request

    def receive(tensor, *args, **kwargs):
        request = original_recv(tensor, *args, **kwargs)
        stats['messages_recv'] += 1
        stats['bytes_recv'] += tensor.numel() * tensor.element_size()
        return request

    x = rank_input(rank, numel).to(dtype)
    reference = sum(rank_input(r, numel).to(dtype) for r in range(world_size))
    dist.isend, dist.irecv = send, receive
    try:
        total = ring_reduce_scatter_allgather(x, rank, world_size)
    finally:
        dist.isend, dist.irecv = original_send, original_recv
    return dict(stats, rank=rank, world_size=world_size, numel=numel,
                dtype=str(dtype), phase_send_counts=phases,
                ideal_bytes=bytes_moved_per_rank(world_size, numel * x.element_size()),
                max_err=(total - reference).abs().max().item())
