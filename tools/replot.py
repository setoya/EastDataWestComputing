# -*- coding: utf-8 -*-
"""
tools/replot.py
=============================================================================
仅根据 results/*.csv 重新生成 figures/ 下的全部 8 张图。
不需要 PyTorch，也不需要重新训练（只依赖 numpy 与 matplotlib）。

用法（在仓库根目录）：
    python tools/replot.py
=============================================================================
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from utils.plotting import plot_all


def main():
    t0 = time.time()
    results_dir = os.path.join(BASE, "results")
    fig_dir = os.path.join(BASE, "figures")
    try:
        outputs = plot_all(results_dir, fig_dir)
    except FileNotFoundError as exc:
        print(f"[失败] {exc}")
        print("请先按 README 第 5/6 节运行实验，生成 results/*.csv。")
        sys.exit(1)
    for path in outputs:
        print(f"已生成: {os.path.relpath(path, BASE)}")
    print(f"共 {len(outputs)} 张图，用时 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
