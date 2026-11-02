"""U4/U5/U6 的变异反证：每个新单元至少要有一个「改坏就必须红」的注入用例。

与 check_study_mutations.py 同一套路：在独立临时副本里跑真实 pytest，
先跑正对照（不改代码必须通过），再逐例重建副本注入变异（必须红在目标断言上），
最后校验生产文件哈希未变。证据落盘 benchmarks/unit_mutations.json。
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NEW_TESTS = ['tests/test_perf_model.py', 'tests/test_zero_sharding.py',
             'tests/test_pipeline_schedule.py', 'tests/test_checkpoint.py',
             'tests/test_ring_instrument.py', 'tests/test_ddp_study.py',
             'tests/test_cost_model.py']

CASES = [
    ('drop_attention_term', 'trainerlab/perf_model.py',
     'return 2 * self.body_params() + 4 * self.n_layer * self.seq_len * self.d_model',
     'return 2 * self.body_params()',
     'tests/test_perf_model.py::test_forward_flops_match_flop_counter'),
    ('unshard_zero3_params', 'trainerlab/perf_model.py',
     "params = dtype_bytes * per_tp / (dp if stage >= 3 else 1)",
     "params = dtype_bytes * per_tp",
     'tests/test_perf_model.py::test_memory_formulas_are_exact'),
    ('ignore_pipeline_bubble', 'trainerlab/perf_model.py',
     "bubble = (plan.pp - 1) / (plan.micro_batches + plan.pp - 1) if plan.pp > 1 else 0.0",
     "bubble = 0.0",
     'tests/test_perf_model.py::test_bubble_factor_follows_gpipe_form'),
    ('forget_zero3_comm', 'trainerlab/zero_sharding.py',
     'return (3 if stage >= 3 else 2) * nbytes',
     'return 2 * nbytes',
     'tests/test_zero_sharding.py::test_comm_bytes_follow_client_side_accounting'),
    ('skip_optimizer_sharding', 'trainerlab/zero_sharding.py',
     'state_bytes = OPTIM_BYTES_PER_PARAM * (max(sizes) if stage >= 1 else total) * 4',
     'state_bytes = OPTIM_BYTES_PER_PARAM * total * 4',
     'tests/test_zero_sharding.py::test_optimizer_state_bytes_are_sharded_from_stage_one'),
    ('weight_grad_waits_for_downstream', 'trainerlab/pipeline_schedule.py',
     "own = finish.get(('F', stage, micro))       # W：只依赖本 stage 前向",
     "own = finish.get(('B', stage, micro))       # 变异：W 假装依赖本 stage 的输入梯度",
     'tests/test_pipeline_schedule.py::test_zero_bubble_pulls_weight_grad_ahead_of_input_grad'),
    ('skip_checksum', 'trainerlab/checkpoint.py',
     "    if digest != manifest['sha256']:",
     "    if False:  # 变异：跳过完整性校验",
     'tests/test_checkpoint.py::test_manifest_hash_detects_corruption'),
    ('assume_divisible_shards', 'trainerlab/checkpoint.py',
     'return [base + (1 if r < rem else 0) for r in range(world_size)]',
     'return [base for _ in range(world_size)]',
     'tests/test_checkpoint.py::test_round_trip_is_exact_even_when_numel_is_not_divisible'),
]


def digest():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('trainerlab', 'tests', 'scripts')
            for p in (ROOT / folder).rglob('*.py')}


def run_case(name, mutation, target):
    with tempfile.TemporaryDirectory(prefix='trainerlab-unit-mutation-') as temporary:
        scratch = Path(temporary) / 'repo'
        shutil.copytree(ROOT, scratch,
                        ignore=shutil.ignore_patterns('.git', '__pycache__', '.pytest_cache'))
        if mutation:
            filename, old, new = mutation
            p = scratch / filename
            text = p.read_text()
            if text.count(old) != 1:
                raise AssertionError(('mutation anchor not unique', name, text.count(old)))
            p.write_text(text.replace(old, new))
        command = [sys.executable, '-m', 'pytest', '-o', 'addopts=', '-q', *target]
        proc = subprocess.run(command, cwd=scratch, capture_output=True, text=True, timeout=240)
        output = proc.stdout + proc.stderr
        output = re.sub(r'in \d+\.\d+s', 'in <elapsed>s', output)
        noise = re.compile(r'^(USDT:|ERROR:\d{4}-\d{2}-\d{2})')
        output = '\n'.join(line for line in output.splitlines()
                           if line.strip() and not noise.match(line.strip()))
        expected_red = bool(mutation)
        # 真红证据：pytest 汇总行点名了**这个**测试节点（不是同文件别的用例、也不是收集错误）
        observed = proc.returncode == 1 and f'FAILED {target[0]}' in output
        red_kind = ('assertion' if 'AssertionError' in output
                    else 'did_not_raise' if 'DID NOT RAISE' in output
                    else 'exception' if 'E   ' in output else 'unknown')
        passed = observed if expected_red else proc.returncode == 0
        return dict(name=name, mutation=mutation, target=target, exit_code=proc.returncode,
                    expected_red=expected_red, matched_expected=passed, red_kind=red_kind,
                    output=output)


if __name__ == '__main__':
    before = digest()
    results = [run_case('positive_control', None, NEW_TESTS)]
    if not results[0]['matched_expected']:
        raise AssertionError(results[0])
    for name, filename, old, new, target in CASES:
        result = run_case(name, (filename, old, new), [target])
        results.append(result)
        print(name, result['exit_code'], result['matched_expected'], flush=True)
    after = digest()
    result = dict(source_unchanged=before == after, source_sha256=before, cases=results)
    out = ROOT / 'benchmarks/unit_mutations.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    if before != after or not all(r['matched_expected'] for r in results):
        raise AssertionError(f'Mutation check failed: {out}')
    print('All unit mutations detected; live sources unchanged')
