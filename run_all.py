# -*- coding: utf-8 -*-
"""
run_all.py —— 一键重跑全部实验（修复 Double DQN 掩码缺陷后的完整复现）

用法：
    python run_all.py            # 全部重跑（约 2.5 小时）
    python run_all.py --quick    # 缩小规模做冒烟测试（约 3 分钟）

顺序（有依赖关系，不可打乱）：
    1. train.py           训练主模型 -> results/idqn_model.pt
    2. evaluate.py        基线与 IDQN 对比 -> results/eval_metrics.csv
    3. tune_idqn.py       四组调优配置 -> results/tune_metrics.csv
    4. compare_qmix.py    规则基线 / IDQN / QMIX 对比 -> results/compare_qmix.csv
    5. sensitivity.py     任务占比与负载扫描 -> results/sensitivity_*.csv
    6. ablation_train.py  去拥塞惩罚训练 -> results/ablation_no_congestion.pt
    7. ablation_train.py  去动作掩码训练 -> results/ablation_no_mask.pt
    8. ablation_eval.py   消融评估 -> results/ablation_metrics.csv
    9. eval_tuned.py      统一环境下调优模型与 QMIX 对比 -> results/compare_tuned.csv
                          以及 figures/compare_tuned.png
"""
import os
import sys
import time
import argparse
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))


def build_steps(quick: bool):
    ep, st, runs = ("20", "100", "2") if quick else ("200", "200", "5")
    return [
        ("1/9 训练 IDQN 主模型", ["train.py", "--episodes", ep, "--steps", st, "--seed", "42"]),
        ("2/9 基线与 IDQN 对比", ["evaluate.py", "--steps", st, "--runs", runs, "--seed", "42"]),
        ("3/9 IDQN 调优对比", ["experiments/tune_idqn.py", "--episodes", ep,
                              "--steps", st, "--runs", runs, "--seed", "42"]),
        ("4/9 QMIX 对比", ["experiments/compare_qmix.py", "--episodes", ep,
                         "--steps", st, "--runs", runs, "--seed", "42"]),
        ("5/9 敏感性分析", ["experiments/sensitivity.py", "--episodes", ep,
                        "--steps", st, "--runs", runs, "--seed", "42"]),
        ("6/9 消融训练（去拥塞惩罚）", ["ablation_train.py", "--variant", "no_congestion",
                                "--episodes", ep, "--steps", st, "--seed", "42"]),
        ("7/9 消融训练（去动作掩码）", ["ablation_train.py", "--variant", "no_mask",
                                "--episodes", ep, "--steps", st, "--seed", "42"]),
        ("8/9 消融评估", ["ablation_eval.py", "--runs", runs, "--steps", st, "--seed", "42"]),
        ("9/9 统一环境调优对比 + 绘图", ["experiments/eval_tuned.py",
                                     "--steps", st, "--runs", runs, "--seed", "42"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="缩小规模冒烟测试")
    args = ap.parse_args()

    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    total = time.time()
    for name, cmd in build_steps(args.quick):
        print(f"\n{'=' * 70}\n[{time.strftime('%H:%M:%S')}] {name}\n{'=' * 70}", flush=True)
        t0 = time.time()
        ret = subprocess.run([sys.executable] + cmd, cwd=BASE, env=env).returncode
        cost = time.time() - t0
        if ret != 0:
            print(f"[失败] {name} 退出码 {ret}，用时 {cost/60:.1f} 分钟", flush=True)
            sys.exit(ret)
        print(f"[完成] {name} 用时 {cost/60:.1f} 分钟", flush=True)

    print(f"\n全部完成，总用时 {(time.time()-total)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
