# -*- coding: utf-8 -*-
"""
ablation_train.py
=============================================================================
消融实验：训练 IDQN 变体
=============================================================================
变体：
    no_congestion : congestion_weight=0（去掉拥塞惩罚 shaping）
    no_mask       : use_action_mask=False（去掉 A 类东部强制约束）

用法：
    python ablation_train.py --variant no_congestion --episodes 200 --steps 200 --seed 42
    python ablation_train.py --variant no_mask       --episodes 200 --steps 200 --seed 42
输出：
    results/ablation_<variant>.pt
=============================================================================
"""

import os
import argparse
import csv

import numpy as np
import torch

from environment.scheduler_env import SchedulerEnv
from agents.dqn_agent import MultiAgentDQN

if os.name == "nt":
    os.environ["PYTHONIOENCODING"] = "utf-8"


# 各变体对应的环境配置
VARIANT_ENV = {
    "no_congestion": dict(congestion_weight=0.0, use_action_mask=True),
    "no_mask":       dict(congestion_weight=0.8, use_action_mask=False),
}


def main():
    ap = argparse.ArgumentParser(description="消融实验 IDQN 变体训练")
    ap.add_argument("--variant", type=str, required=True,
                    choices=list(VARIANT_ENV.keys()))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--base-rate", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    env_kw = VARIANT_ENV[args.variant]
    print("=" * 60)
    print(f"训练消融变体: {args.variant}")
    print(f"环境配置: {env_kw}")
    print("=" * 60)

    env = SchedulerEnv(total_steps=args.steps, seed=args.seed,
                        base_rate=args.base_rate, **env_kw)
    state_dim, n_actions = 57, 10
    agent = MultiAgentDQN(state_dim=state_dim, n_actions=n_actions,
                          lr=args.lr, gamma=args.gamma, seed=args.seed)

    csv_path = os.path.join(args.outdir, f"train_curve_{args.variant}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "epsilon", "loss"])
        for ep in range(args.episodes):
            env.reset(seed=args.seed + ep)
            ep_reward = 0.0
            ep_loss = 0.0
            n_loss = 0
            for _ in range(env.total_steps):
                new_tasks = env.begin_step()
                n_tasks = len(new_tasks)
                if n_tasks > 0:
                    for task in new_tasks:
                        owner = env.get_task_owner(task)
                        s = env.get_state_vector(task, owner)
                        mask = env.action_mask(task)
                        a = agent.select_action(s, mask)
                        r = env.apply_decision(task, a)
                        s_next = env.get_state_vector(task, owner)
                        agent.store(s, a, r, s_next, mask, done=False)
                        ep_reward += r
                        loss = agent.update()
                        if loss is not None:
                            ep_loss += loss
                            n_loss += 1
                bonus = env.advance()
                ep_reward += bonus
                if n_tasks > 0:
                    agent.buffer.add_reward_to_last(n_tasks, bonus / n_tasks)
            agent.decay_epsilon()
            avg_loss = ep_loss / max(n_loss, 1)
            if (ep + 1) % 50 == 0 or ep == 0:
                print(f"episode {ep+1:4d} | reward={ep_reward:9.1f} | "
                      f"eps={agent.epsilon:.3f} | loss={avg_loss:.3f}")
            writer.writerow([ep + 1, round(ep_reward, 2),
                             round(agent.epsilon, 4), round(avg_loss, 4)])

    model_path = os.path.join(args.outdir, f"ablation_{args.variant}.pt")
    agent.save(model_path)
    print(f"\n保存: {model_path}")


if __name__ == "__main__":
    main()
