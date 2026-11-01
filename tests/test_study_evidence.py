"""守护落盘证据的可复现性：证据文件里不得含墙钟秒数、时间戳或 pid。"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOLATILE = [
    (re.compile(r'\bin \d+\.\d+s\b'), 'pytest 墙钟秒数'),
    (re.compile(r'USDT:\d{4}-\d{2}-\d{2}'), 'profiler USDT 时间戳'),
    (re.compile(r'DeviceProperties\.cpp'), 'GPU 探测日志'),
]


def volatile_hits(text):
    return [label for pattern, label in VOLATILE if pattern.search(text)]


def test_mutation_evidence_has_no_volatile_fields():
    evidence = json.loads((ROOT / 'benchmarks/study_mutations.json').read_text())
    text = json.dumps(evidence)
    assert volatile_hits(text) == [], volatile_hits(text)


def test_volatile_detector_flags_injected_noise():
    """反证：把这三类噪声注入证据，检测器必须报出来。"""
    injected = {'cases': [{'output': '1 failed in 0.42s\nUSDT:2026-10-31 22:09:30 pid\n'
                                     'DeviceProperties.cpp:56] gpuGetDeviceCount failed'}]}
    assert volatile_hits(json.dumps(injected)) == ['pytest 墙钟秒数', 'profiler USDT 时间戳', 'GPU 探测日志']
