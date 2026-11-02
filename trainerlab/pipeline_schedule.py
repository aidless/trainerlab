"""U6 流水线调度：GPipe / 1F1B / zero-bubble 的轨迹与气泡账本。

单位：前向 1 个单位时间；反向 2 个单位时间（Megatron 口径：反向 ≈ 2× 前向）。
zero_bubble 把反向拆成「输入梯度 B」1 单位 +「权重梯度 W」1 单位，
且 W **只依赖本 stage 的 F**（不依赖下游），这正是气泡能被填掉的原因。
"""
FWD_COST = 1
BWD_COST = 2
SPLIT_COST = 1
POLICIES = ('gpipe', '1f1b', 'split_serial', 'zero_bubble')


def schedule(num_stages: int, num_micro: int, policy: str = '1f1b') -> list:
    if policy not in POLICIES:
        raise ValueError(f'未知策略 {policy!r}，可选 {POLICIES}')
    if num_stages < 1 or num_micro < 1:
        raise ValueError('num_stages 与 num_micro 必须都 >= 1')
    split = policy in ('split_serial', 'zero_bubble')
    w_after_b = policy == 'split_serial'      # 对照策略：拆了反向，但 W 仍等 B ⇒ 只是把 2 单位切成两段
    bwd_cost = SPLIT_COST if split else BWD_COST
    kinds = ('F', 'B', 'W') if split else ('F', 'B')

    ops = []
    finish = {}                       # (kind, stage, micro) -> 结束时刻
    issued = [set() for _ in range(num_stages)]
    stage_free = [0] * num_stages
    fwd_count = [0] * num_stages
    bwd_count = [0] * num_stages

    def ready_at(stage, kind, micro):
        """该 op 最早可开始的时刻（依赖全部满足），None 表示依赖还没排上。"""
        if kind == 'F':
            if stage == 0:
                return 0
            return finish.get(('F', stage - 1, micro))
        if kind == 'B':
            own = finish.get(('F', stage, micro))
            if own is None:
                return None
            if stage == num_stages - 1:
                return own
            downstream = finish.get(('B', stage + 1, micro))
            return None if downstream is None else max(own, downstream)
        if w_after_b:
            return finish.get(('B', stage, micro))
        own = finish.get(('F', stage, micro))       # W：只依赖本 stage 前向
        return None if own is None else own

    def available(stage, t):
        out = []
        for kind in kinds:
            for micro in range(num_micro):
                if (kind, micro) in issued[stage]:
                    continue
                r = ready_at(stage, kind, micro)
                if r is not None and r <= t:
                    out.append((kind, micro))
        return out

    def pick(stage, t):
        if stage_free[stage] > t:
            return None
        cands = available(stage, t)
        if not cands:
            return None
        fwd_c = sorted([c for c in cands if c[0] == 'F'], key=lambda c: c[1])
        bwd_c = sorted([c for c in cands if c[0] == 'B'], key=lambda c: -c[1])
        w_c = sorted([c for c in cands if c[0] == 'W'], key=lambda c: -c[1])
        if policy == 'gpipe':
            return fwd_c[0] if fwd_c else (bwd_c[0] if bwd_c else None)
        if policy in ('1f1b', 'split_serial'):
            if fwd_count[stage] > bwd_count[stage]:
                return bwd_c[0] if bwd_c else (fwd_c[0] if fwd_c else (w_c[0] if w_c else None))
            return fwd_c[0] if fwd_c else (bwd_c[0] if bwd_c else (w_c[0] if w_c else None))
        # zero_bubble：权重梯度先把气泡填掉，再输入梯度，最后才发前向
        return w_c[0] if w_c else (bwd_c[0] if bwd_c else (fwd_c[0] if fwd_c else None))

    total_ops = num_stages * num_micro * len(kinds)
    # 上限：最坏串行长度 = 全部 op 依次排完，再加一个前向的填充量。
    upper_bound = num_stages * num_micro * (FWD_COST + 2 * BWD_COST) + num_stages + 10
    t = 0
    while len(ops) < total_ops:
        progress = False
        for stage in range(num_stages):
            choice = pick(stage, t)
            if choice is None:
                continue
            kind, micro = choice
            cost = FWD_COST if kind == 'F' else bwd_cost
            ops.append({'stage': stage, 'micro': micro, 'kind': kind,
                        'start': t, 'end': t + cost})
            finish[(kind, stage, micro)] = t + cost
            stage_free[stage] = t + cost
            issued[stage].add((kind, micro))
            if kind == 'F':
                fwd_count[stage] += 1
            else:
                bwd_count[stage] += 1
            progress = True
        t += 1
        if not progress and t > upper_bound:
            raise RuntimeError('调度器卡死：还有 op 没有排上但没有任何依赖在推进')
    return ops


def trace_stats(ops, num_stages: int) -> dict:
    makespan = max(op['end'] for op in ops) if ops else 0
    first_start = min(op['start'] for op in ops) if ops else 0
    busy = sum(op['end'] - op['start'] for op in ops)
    span = makespan - first_start
    bubble = 1 - busy / (num_stages * span) if span > 0 else 0.0
    counts = {}
    for op in ops:
        counts[op['kind']] = counts.get(op['kind'], 0) + 1
    return {'makespan': makespan, 'busy': busy, 'bubble': bubble,
            'counts': counts, 'num_ops': len(ops)}


def bubble_ratio(ops, num_stages: int) -> float:
    return trace_stats(ops, num_stages)['bubble']
