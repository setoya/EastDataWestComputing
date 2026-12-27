# -*- coding: utf-8 -*-
"""
evaluate.py
=============================================================================
评估与对比：IDQN（多智能体强化学习） vs 规则基线策略
=============================================================================
用法：
    python evaluate.py --steps 200 --runs 5 --seed 42

输出：
    results/eval_metrics.csv   : 各策略多次运行的绩效汇总
    figures/compare.png        : 完成率 / 净收益对比柱状图
    figures/train_curve.png    : 训练收敛曲线
=============================================================================
"""

import os
import argparse
import csv

import numpy as np

from environment.scheduler_env import SchedulerEnv, run_simulation
from environment.baselines import get_baseline
from agents.dqn_agent import MultiAgentDQN
from utils.plotting import plot_eval_compare, plot_train_curve


class IDQNPolicy:
    """把训练好的 IDQN 包装成环境可用的策略接口。"""

    def __init__(self, agent: MultiAgentDQN):
        self.agent = agent

    def __call__(self, task, obs, env) -> int:
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        return self.agent.select_action(s, mask, eval_mode=True)


def main():
    ap = argparse.ArgumentParser(description="IDQN 评估与基线对比")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--base-rate", type=float, default=5.0)
    ap.add_argument("--runs", type=int, default=5, help="独立随机种子运行次数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", type=str, default="results/idqn_model.pt")
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--figdir", type=str, default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)
    # ---- 训练好的 IDQN ----
    agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=args.seed)
    agent.load(args.model)

    strategies = {
        "就近优先(Nearest)": get_baseline("NearestFirst"),
        "算力优先(Capacity)": get_baseline("CapacityFirst"),
        "混合启发式(Hybrid)": get_baseline("Hybrid"),
        "IDQN多智能体RL": IDQNPolicy(agent),
    }

    # ---- 多随机种子评估 ----
    rows = []
    summary = {}
    env = SchedulerEnv(total_steps=args.steps, seed=args.seed, base_rate=args.base_rate)
    for name, policy in strategies.items():
        mets = []
        for k in range(args.runs):
            m = run_simulation(env, policy, seed=args.seed + k, total_steps=args.steps)
            mets.append(m)
        avg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
        std = {k: float(np.std([m[k] for m in mets])) for k in mets[0]}
        summary[name] = (avg, std)
        rows.append({"strategy": name, **{f"{k}_mean": avg[k] for k in avg},
                     **{f"{k}_std": std[k] for k in std}})
        print(f"{name:22s} 完成率={avg['completion_rate']:.3f}±{std['completion_rate']:.3f} "
              f"| 净收益={avg['net_reward']:9.1f} | 能耗={avg['energy_cost']:8.1f} "
              f"| 平均时延={avg['avg_latency']:5.2f}")

    # ---- 保存 CSV ----
    csv_path = os.path.join(args.outdir, "eval_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n指标已保存: {csv_path}")

    # ---- 训练曲线 ----
    train_csv = os.path.join(args.outdir, "train_curve.csv")
    if os.path.exists(train_csv):
        plot_train_curve(train_csv, os.path.join(args.figdir, "train_curve.png"))

    # ---- 对比柱状图 ----
    plot_eval_compare(csv_path, os.path.join(args.figdir, "compare.png"))
    print(f"图表已保存: {os.path.join(args.figdir, 'train_curve.png')}, "
          f"{os.path.join(args.figdir, 'compare.png')}")


if __name__ == "__main__":
    main()
