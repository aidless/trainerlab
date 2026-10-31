"""U1 基准：在本机 loopback 上实测三种 allreduce 实现的耗时与有效带宽。

用途是**验证语义与量级**，不是给真实集群定性能预期——loopback 没有网络，数字只反映
"CPU + gloo + 本地传输"这一种配置。

用法：
    python3 scripts/bench_allreduce.py                       # 默认 2/4 rank × 4KB/256KB
    python3 scripts/bench_allreduce.py --worlds 2 --numels 65536 --iters 10
    python3 scripts/bench_allreduce.py --out benchmarks/allreduce_loopback.json
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from trainerlab.launch import run_distributed  # noqa: E402
from trainerlab.ring_allreduce import (  # noqa: E402
    bytes_moved_per_rank,
    gloo_allreduce_bench,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--numels", type=int, nargs="+", default=[1024, 65536])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=None, help="把结果 JSON 写到该路径")
    args = ap.parse_args()

    rows = []
    for world in args.worlds:
        for numel in args.numels:
            results = run_distributed(
                gloo_allreduce_bench, world_size=world, numel=numel, iters=args.iters
            )
            r0 = results[0]
            rows.append(
                {
                    "world_size": world,
                    "numel": numel,
                    "bytes": numel * torch.float32.itemsize,
                    "iters": args.iters,
                    "ring_ms": round(r0["ring_ms"], 4),
                    "allreduce_ms": round(r0["allreduce_ms"], 4),
                    "allgather_ms": round(r0["allgather_ms"], 4),
                    "ring_busbw_GBps_ideal": round(r0["ring_busbw_GBps_ideal"], 4),
                    "allreduce_busbw_GBps_ideal": round(
                        bytes_moved_per_rank(world, numel * torch.float32.itemsize)
                        / (r0["allreduce_ms"] / 1e3)
                        / 1e9,
                        4,
                    ),
                    "padding_overhead": round(r0["padding_overhead"], 6),
                    "ring_max_err": r0["ring_max_err"],
                    "allreduce_max_err": r0["allreduce_max_err"],
                    "allgather_max_err": r0["allgather_max_err"],
                }
            )
            print(
                f"world={world} bytes={numel * 4:>7} | "
                f"ring {r0['ring_ms']:.2f}ms  builtin {r0['allreduce_ms']:.2f}ms  "
                f"allgather {r0['allgather_ms']:.2f}ms | max_err "
                f"{max(r0['ring_max_err'], r0['allreduce_max_err'], r0['allgather_max_err']):.2e}"
            )

    payload = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "backend": "gloo (CPU, loopback)",
        "torch_num_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "note": "loopback 数字不代表真实集群互连；busbw 用理想字节数 2*(N-1)/N 计算",
        "rows": rows,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
