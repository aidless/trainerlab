import os
import sys

# 让 pytest 与 spawn 出来的子进程都能 import 仓库根下的 trainerlab 包
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
