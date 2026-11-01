"""单次小规模机制实验；结果逐rank保存，不混入性能计时。"""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from trainerlab.launch import run_distributed
from trainerlab.ddp_study import run_bucket_study, run_uneven_study
from trainerlab.ring_allreduce import ring_traffic_stats


def collect(rank, world_size):
    import torch.distributed as dist
    torch.set_num_threads(1)
    # 已知5次的控制：证明profiler事件计数器可以分辨多次调用。
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(5):
            dist.all_reduce(torch.ones(1))
    control = {e.key: e.count for e in prof.key_averages()
               if e.key in ('gloo:all_reduce', 'c10d::allreduce_')}
    if control.get('gloo:all_reduce') != 5:
        raise AssertionError(('profiler control failed', control))
    return dict(rank=rank, profiler_control=control,
                traffic=[ring_traffic_stats(rank, world_size, n, dtype=dtype)
                         for n, dtype in ((12, torch.float32), (10, torch.float32),
                                          (1, torch.float64))],
                buckets=run_bucket_study(rank, world_size),
                uneven=run_uneven_study(rank, world_size),
                equal=run_uneven_study(rank, world_size, sizes=(8, 8)))


if __name__ == '__main__':
    import time
    started = time.perf_counter()
    ranks = run_distributed(collect, world_size=2)
    out = Path('benchmarks/study_semantics.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(schema=1, measured_at=datetime.now(timezone.utc).isoformat(),
                                  torch=torch.__version__, world=2,
                                  wall_seconds=time.perf_counter() - started,
                                  ranks=ranks), indent=2) + '\n')
    print(f'Saved {out}: {time.perf_counter() - started:.2f}s')
