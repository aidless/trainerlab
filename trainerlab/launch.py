"""分布式测试启动器：spawn world_size 个进程，FileStore 建组，按 rank 收集返回值。

设计要点（都是踩过的坑）：
1. 进程组只在这里初始化一次——worker 函数**不得**再调用 init_process_group；
2. 结果按 rank 落盘再读回，因为 multiprocessing 队列的取出顺序不保证等于 rank 顺序；
3. 用 FileStore（临时目录）而非 TCP，避免端口竞争与随机失败。
"""

import os
import shutil
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _init_process_group(rank: int, world_size: int, store_path: str) -> None:
    """用 FileStore（临时目录）建 gloo 进程组。"""
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
    )


def _worker(rank: int, world_size: int, tmpdir: str, user_fn, user_kwargs) -> None:
    _init_process_group(rank, world_size, os.path.join(tmpdir, "filestore"))
    try:
        result = user_fn(rank, world_size, **user_kwargs)
        torch.save(result, os.path.join(tmpdir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def run_distributed(fn, world_size: int, **kwargs) -> list:
    """在 world_size 个 CPU 进程上跑 fn(rank, world_size, **kwargs)，按 rank 顺序返回结果。

    子进程通过 spawn 启动，因此 fn 必须是包内模块级函数（可被 pickle）。
    fn 内部不要再初始化进程组——本函数已经建好 gloo 组。
    """
    tmpdir = tempfile.mkdtemp(prefix="trainerlab-")
    try:
        mp.spawn(
            _worker,
            args=(world_size, tmpdir, fn, kwargs),
            nprocs=world_size,
            join=True,
        )
        return [
            torch.load(os.path.join(tmpdir, f"rank{r}.pt"), weights_only=False)
            for r in range(world_size)
        ]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
