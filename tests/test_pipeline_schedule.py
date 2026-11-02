"""U6 流水线调度：轨迹必须合法、计数必须守恒、气泡必须能被独立复算。

单位：前向 1 个单位时间；反向 2 个单位时间（Megatron 口径：反向 ≈ 2× 前向）。
两个「拆分」策略把反向切成 B（输入梯度，等下游）与 W（权重梯度）各 1 单位：

- split_serial：W 仍旧等本 stage 的 B 完成（只是把 2 单位切成两段，按 B 优先贪心）；
- zero_bubble：W 只依赖本 stage 的前向（不依赖下游），并按「W 优先」贪心。

**这是简化模型，不复现 Zero Bubble 论文的 ZB1P/ZBV 最优调度。** 实测见
docs/performance-model.md：本模型下 B 优先的 split_serial 反而比 W 优先更快，
说明「气泡」主要由调度优先级决定，而不是「拆开就白赚」。
"""
import pytest

from trainerlab.pipeline_schedule import POLICIES, bubble_ratio, schedule, trace_stats


def assert_trace_valid(ops, num_stages, policy):
    """每个 stage 任一时刻只跑一个 op；依赖必须满足。"""
    by_stage = {}
    for op in ops:
        by_stage.setdefault(op['stage'], []).append(op)
    for stage, stage_ops in by_stage.items():
        ordered = sorted(stage_ops, key=lambda o: o['start'])
        for prev, nxt in zip(ordered, ordered[1:]):
            assert prev['end'] <= nxt['start'], ('overlap', stage, prev, nxt)
    finish = {}
    for op in sorted(ops, key=lambda o: o['start']):
        stage, micro, kind = op['stage'], op['micro'], op['kind']
        if kind == 'F' and stage > 0:
            assert finish[('F', stage - 1, micro)] <= op['start'], ('fwd dep', op)
        if kind == 'B':
            if stage < num_stages - 1:
                assert finish[('B', stage + 1, micro)] <= op['start'], ('bwd dep', op)
            assert finish[('F', stage, micro)] <= op['start'], ('bwd after fwd', op)
        if kind == 'W':
            if policy == 'split_serial':
                assert finish[('B', stage, micro)] <= op['start'], ('serial w after b', op)
            else:
                assert finish[('F', stage, micro)] <= op['start'], ('w after f', op)
        finish[(kind, stage, micro)] = op['end']


@pytest.mark.parametrize('policy', POLICIES)
def test_trace_is_valid_and_complete(policy):
    stages, micros = 4, 6
    ops = schedule(stages, micros, policy=policy)
    assert_trace_valid(ops, stages, policy)
    split = policy in ('split_serial', 'zero_bubble')
    expected = {'F', 'B', 'W'} if split else {'F', 'B'}
    for s in range(stages):
        for m in range(micros):
            kinds = {op['kind'] for op in ops if op['stage'] == s and op['micro'] == m}
            assert kinds == expected, (s, m, kinds)


def test_gpipe_makespan_matches_hand_derivation():
    # P=2, M=2, 前向 1 单位、反向 2 单位，手推时间线：
    # t0 F(0,m0) | t1 F(0,m1),F(1,m0) | t2 F(1,m1) | t3-5 B(1,m1) | t5-7 B(1,m0),B(0,m1) | t7-9 B(0,m0)
    # ⇒ makespan = 9，总工作量 2·2·3 = 12，气泡 = 1 - 12/(2·9) = 1/3 = (P-1)/(M+P-1)。
    stats = trace_stats(schedule(2, 2, policy='gpipe'), num_stages=2)
    assert stats['makespan'] == 9
    assert stats['bubble'] == pytest.approx(1 - 12 / (2 * 9))
    assert stats['bubble'] == pytest.approx((2 - 1) / (2 + 2 - 1))


def test_1f1b_has_the_same_fill_and_drain_as_gpipe():
    # 两者都是「先填后抽」的同样深度，差别只在激活内存峰值，不在 makespan。
    gpipe = trace_stats(schedule(4, 8, policy='gpipe'), 4)
    onef1b = trace_stats(schedule(4, 8, policy='1f1b'), 4)
    assert onef1b['makespan'] == gpipe['makespan']
    assert onef1b['bubble'] == pytest.approx(gpipe['bubble'])


def test_bubble_shrinks_as_microbatches_grow():
    bubbles = [trace_stats(schedule(4, m, policy='gpipe'), 4)['bubble'] for m in (2, 4, 8, 16)]
    assert bubbles == sorted(bubbles, reverse=True)
    assert bubbles[-1] < bubbles[0]


@pytest.mark.parametrize('micros', [4, 8, 16])
def test_splitting_the_backward_beats_monolithic_backward(micros):
    stages = 4
    monolithic = trace_stats(schedule(stages, micros, policy='1f1b'), stages)
    for policy in ('split_serial', 'zero_bubble'):
        split = trace_stats(schedule(stages, micros, policy=policy), stages)
        assert split['bubble'] < monolithic['bubble'], (policy, micros)


def test_backward_first_greedy_beats_weight_first_greedy():
    # 反直觉但可复现：W 优先把权重梯度插在关键路径前面，反而比 B 优先慢。
    serial = trace_stats(schedule(4, 8, policy='split_serial'), 4)
    weight_first = trace_stats(schedule(4, 8, policy='zero_bubble'), 4)
    assert serial['makespan'] == 27
    assert weight_first['makespan'] == 30
    assert serial['bubble'] < weight_first['bubble']


def test_zero_bubble_pulls_weight_grad_ahead_of_input_grad():
    """机制可观测性：只有「W 不等下游」的策略才会出现 W 抢在 B 之前。"""
    def pairs(policy):
        ops = schedule(4, 8, policy=policy)
        start = {}
        for op in ops:
            start.setdefault((op['stage'], op['micro']), {})[op['kind']] = op['start']
        return [v for v in start.values() if v.get('W') is not None and v.get('B') is not None]

    weight_first = pairs('zero_bubble')
    serial = pairs('split_serial')
    assert sum(1 for v in weight_first if v['W'] < v['B']) == len(weight_first) > 0
    assert sum(1 for v in serial if v['W'] < v['B']) == 0


def test_bubble_ratio_recomputes_from_trace():
    ops = schedule(3, 5, policy='1f1b')
    stats = trace_stats(ops, 3)
    busy = sum(op['end'] - op['start'] for op in ops)
    assert stats['busy'] == busy
    assert stats['bubble'] == pytest.approx(1 - busy / (3 * stats['makespan']))
    assert bubble_ratio(ops, 3) == pytest.approx(stats['bubble'])
