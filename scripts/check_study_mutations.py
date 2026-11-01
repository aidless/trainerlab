"""在独立临时副本跑真实pytest；先正对照，再逐例重建副本，校验生产文件未变。"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('omit_payload', 'trainerlab/ring_allreduce.py',
     "stats['bytes_sent'] += tensor.numel() * tensor.element_size()",
     "stats['bytes_sent'] += 0", 'tests/test_ring_instrument.py::test_actual_message_payload_and_padding'),
    ('remove_weighting', 'trainerlab/ddp_study.py',
     'scale = world_size * sizes[rank] / total', 'scale = 1.',
     'tests/test_ddp_study.py::test_weighted_ddp_tracks_global_model'),
    ('erase_bias_sign', 'trainerlab/ddp_study.py',
     'expected_bias = sum((1. / world_size - n / total) * g',
     'expected_bias = sum(abs(1. / world_size - n / total) * g',
     'tests/test_ddp_study.py::test_weighted_ddp_tracks_global_model'),
    ('hide_bucket_rebuild', 'trainerlab/ddp_study.py',
     "row['backend_calls'].append(events.get('gloo:all_reduce', 0))",
     "row['backend_calls'].append(1)",
     'tests/test_ddp_study.py::test_default_bucket_counts_change_after_first_backward'),
    ('clamp_negative_slope', 'trainerlab/cost_model.py',
     'intercept = my - slope * mx', 'slope = max(0., slope)\n    intercept = my - slope * mx',
     'tests/test_cost_model.py::test_negative_slope_is_not_silently_clamped'),
]


def digest():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('trainerlab', 'tests', 'scripts')
            for p in (ROOT / folder).rglob('*.py')}


def run_case(name, mutation, target):
    with tempfile.TemporaryDirectory(prefix='trainerlab-mutation-') as temporary:
        scratch = Path(temporary) / 'repo'
        shutil.copytree(ROOT, scratch, ignore=shutil.ignore_patterns('.git', '__pycache__', '.pytest_cache'))
        if mutation:
            filename, old, new = mutation
            p = scratch / filename
            text = p.read_text()
            if text.count(old) != 1:
                raise AssertionError(('mutation anchor not unique', name))
            p.write_text(text.replace(old, new))
        command = [sys.executable, '-m', 'pytest', '-o', 'addopts=', '-q', *target]
        proc = subprocess.run(command, cwd=scratch, capture_output=True, text=True, timeout=55)
        output = proc.stdout + proc.stderr
        # pytest 的墙钟秒数每次都不同；落盘前统一抹掉，保证证据文件逐字节可复现。
        output = re.sub(r'in \d+\.\d+s', 'in <elapsed>s', output)
        # torch profiler 的 USDT 日志带时间戳/pid，且两个 rank 的先后顺序不稳定；
        # 这些行与断言无关，剔除后证据文件才能逐字节复现。
        noise = re.compile(r'^(USDT:|ERROR:\d{4}-\d{2}-\d{2})')
        output = '\n'.join(line for line in output.splitlines()
                           if line.strip() and not noise.match(line.strip()))
        # 变异必须是目标真实断言失败；导入/环境错误不算成功反证。
        expected_red = bool(mutation)
        observed = proc.returncode == 1 and 'AssertionError' in output and target[0].split('::')[0] in output
        passed = observed if expected_red else proc.returncode == 0
        return dict(name=name, mutation=mutation, target=target, exit_code=proc.returncode,
                    expected_red=expected_red, matched_expected=passed, output=output)


if __name__ == '__main__':
    before = digest()
    results = [run_case('positive_control', None,
                        ['tests/test_ring_instrument.py', 'tests/test_ddp_study.py', 'tests/test_cost_model.py'])]
    if not results[0]['matched_expected']:
        raise AssertionError(results[0])
    for name, filename, old, new, target in CASES:
        result = run_case(name, (filename, old, new), [target])
        results.append(result)
        print(name, result['exit_code'], result['matched_expected'], flush=True)
    after = digest()
    result = dict(source_unchanged=before == after, source_sha256=before, cases=results)
    out = ROOT / 'benchmarks/study_mutations.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    if before != after or not all(r['matched_expected'] for r in results):
        raise AssertionError(f'Mutation check failed: {out}')
    print('All scratch mutations detected; live sources unchanged')
