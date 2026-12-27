# -*- coding: utf-8 -*-
"""
ablation_eval.py
=============================================================================
消融实验评估：完整 IDQN vs 去拥塞惩罚 vs 去动作掩码
=============================================================================
用法：
    python ablation_eval.py --runs 5 --steps 200 --seed 42
输出：
    results/ablation_metrics.csv
    figures/ablation.png
=============================================================================
"""

import os
import argparse
import csv

import numpy as np

from environment.scheduler_env import SchedulerEnv, run_simulation
from agents.dqn_agent import MultiAgentDQN
from utils.plotting import plot_ablation


class RLPolicy:
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, task, obs, env):
        owner = env.get_task_owner(task)
        s = env.get_state_vector(task, owner)
        mask = env.action_mask(task)
        return self.agent.select_action(s, mask, eval_mode=True)


# 每个变体：模型文件 + 评估环境配置（与训练时一致）
VARIANTS = [
    ("完整IDQN",        "results/idqn_model.pt",           dict(congestion_weight=0.8, use_action_mask=True)),
    ("去拥塞惩罚",      "results/ablation_no_congestion.pt", dict(congestion_weight=0.8, use_action_mask=True)),
    ("去动作掩码",      "results/ablation_no_mask.pt",      dict(congestion_weight=0.8, use_action_mask=False)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--figdir", type=str, default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)
    rows = []
    summary = {}
    for name, model_path, env_kw in VARIANTS:
        if not os.path.exists(model_path):
            print(f"[跳过] 模型不存在: {model_path}")
            continue
        agent = MultiAgentDQN(state_dim=57, n_actions=10, seed=args.seed)
        agent.load(model_path)
        policy = RLPolicy(agent)
        env = SchedulerEnv(total_steps=args.steps, seed=args.seed,
                           base_rate=5.0, **env_kw)
        mets = [run_simulation(env, policy, seed=args.seed + k,
                               total_steps=args.steps) for k in range(args.runs)]
        avg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
        std = {k: float(np.std([m[k] for m in mets])) for k in mets[0]}
        summary[name] = (avg, std)
        rows.append({"variant": name,
                     **{f"{k}_mean": avg[k] for k in avg},
                     **{f"{k}_std": std[k] for k in std}})
        print(f"{name:12s} 完成率={avg['completion_rate']:.3f}±{std['completion_rate']:.3f} "
              f"| 净收益={avg['net_reward']:9.1f} | 能耗={avg['energy_cost']:8.1f} "
              f"| 平均时延={avg['avg_latency']:5.2f}")

    # 保存 CSV
    csv_path = os.path.join(args.outdir, "ablation_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n保存: {csv_path}")

    # 图：完成率 / 净收益 / 平均时延 三栏
    out = os.path.join(args.figdir, "ablation.png")
    plot_ablation(csv_path, out)
    print(f"图已保存: {out}")


if __name__ == "__main__":
    main()
