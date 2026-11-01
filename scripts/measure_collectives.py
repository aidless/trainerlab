"""小范围CPU通信采样；保留每round、各rank耗时和随机执行顺序。"""
import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from trainerlab.launch import run_distributed
from trainerlab.ring_allreduce import rank_input, expected_sum, ring_reduce_scatter_allgather
from trainerlab.cost_model import summarize, paired_summary, holm, fit_affine, evaluate


METHODS = ('ring', 'builtin', 'gather_sum')


def measure(rank, world_size, numels, rounds, iters, seed):
    torch.set_num_threads(1)
    rng = random.Random(seed)
    rows = []
    inputs = {n: rank_input(rank, n) for n in numels}
    references = {n: expected_sum(world_size, n) for n in numels}

    def operation(method, x):
        if method == 'ring':
            return ring_reduce_scatter_allgather(x, rank, world_size)
        if method == 'builtin':
            out = x.clone()
            dist.all_reduce(out)
            return out
        parts = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(parts, x)
        return torch.stack(parts).sum(0)

    # 每种方法/尺寸各预热一次；不记录为样本。
    for n, method in itertools.product(numels, METHODS):
        operation(method, inputs[n])
    for repeat in range(rounds):
        order = list(itertools.product(numels, METHODS))
        rng.shuffle(order)  # 每rank用同seed；集合通信顺序必须一致。
        for position, (n, method) in enumerate(order):
            dist.barrier()
            begin = perf_counter()
            for _ in range(iters):
                out = operation(method, inputs[n])
            duration = (perf_counter() - begin) / iters
            # rank耗时汇总和正确性检查都在计时区之外。
            durations = [None] * world_size
            dist.all_gather_object(durations, duration)
            error = (out - references[n]).abs().max().item()
            if error > 1e-5:
                raise AssertionError((rank, method, n, error))
            rows.append(dict(round=repeat, order=position, method=method, numel=n,
                             nbytes=n * inputs[n].element_size(), rank_seconds=durations,
                             seconds=max(durations), max_err=error))
    return dict(rank=rank, torch_threads=torch.get_num_threads(), observations=rows)


def analyze(rows):
    sizes = sorted({r['nbytes'] for r in rows})
    grouped = {}
    for size, method in itertools.product(sizes, METHODS):
        samples = sorted((r for r in rows if r['nbytes'] == size and r['method'] == method),
                         key=lambda r: r['round'])
        grouped[size, method] = [r['seconds'] for r in samples]
    summaries = [dict(nbytes=s, method=m, **summarize(grouped[s, m]))
                 for s, m in itertools.product(sizes, METHODS)]
    comparisons = []
    for size, method in itertools.product(sizes, ('ring', 'gather_sum')):
        comparisons.append(dict(nbytes=size, a=method, b='builtin',
                                **paired_summary(grouped[size, method], grouped[size, 'builtin'])))
    for row, p in zip(comparisons, holm([r['two_sided_p'] for r in comparisons])):
        row['holm_p'] = p
    fits = []
    # 两种切分分别回答区间内预测与大尺寸外推；测试不参与拟合。
    for method in METHODS:
        points = [(s, summarize(grouped[s, method])['median_s']) for s in sizes]
        for name, held in [('interpolation', {1, len(sizes) - 2}),
                           ('large_size_extrapolation', {len(sizes) - 2, len(sizes) - 1})]:
            train = [p for i, p in enumerate(points) if i not in held]
            test = [p for i, p in enumerate(points) if i in held]
            fit = fit_affine(train)
            fits.append(dict(method=method, split=name, train=train, test=test,
                             coefficients=fit, training_error=evaluate(fit, train),
                             holdout_error=evaluate(fit, test)))
    return dict(summaries=summaries, paired_comparisons=comparisons, fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--iters', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20261031)
    parser.add_argument('--out', type=Path, default=Path('benchmarks/study_timing.json'))
    args = parser.parse_args()
    if args.world < 2 or args.rounds < 2 or args.iters < 1:
        parser.error('world>=2, rounds>=2, iters>=1 required')
    numels = [256, 1024, 4096, 16384, 65536, 262144]
    started = perf_counter()
    ranks = run_distributed(measure, args.world, numels=numels, rounds=args.rounds,
                            iters=args.iters, seed=args.seed)
    from datetime import datetime, timezone
    result = dict(schema=1, measured_at=datetime.now(timezone.utc).isoformat(),
                  torch=torch.__version__, python=platform.python_version(),
                  platform=platform.platform(), cpu_count=os.cpu_count(), world=args.world,
                  rounds=args.rounds, iters=args.iters, seed=args.seed,
                  torch_threads=ranks[0]['torch_threads'], wall_seconds=perf_counter() - started,
                  timing_scope='end-to-end Python operation incl clone/allocate/copy/reduce; excludes barrier and duration collection',
                  scope='CPU gloo loopback; one process-group session, exploratory correlated rounds',
                  raw_by_rank=ranks, analysis=analyze(ranks[0]['observations']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Saved {args.out}: {len(ranks[0]['observations'])} observations, {result['wall_seconds']:.2f}s")


if __name__ == '__main__':
    main()
