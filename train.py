# -*- coding: utf-8 -*-
"""
train.py
=============================================================================
多智能体强化学习（IDQN）训练入口
=============================================================================
用法：
    python train.py --episodes 200 --steps 200 --seed 42

输出：
    results/train_curve.csv   : 每 episode 的累计奖励（训练曲线）
    results/idqn_model.pt     : 训练好的模型权重
=============================================================================
"""

import os
import argparse
import csv

import numpy as np
import torch

from environment.scheduler_env import SchedulerEnv
from agents.dqn_agent import MultiAgentDQN

# 确保以 UTF-8 输出（Windows 控制台）
if os.name == "nt":
    os.environ["PYTHONIOENCODING"] = "utf-8"


def make_env(total_steps: int, seed: int, base_rate: float) -> SchedulerEnv:
    return SchedulerEnv(total_steps=total_steps, seed=seed, base_rate=base_rate)


def main():
    ap = argparse.ArgumentParser(description="IDQN 多智能体算力调度训练")
    ap.add_argument("--episodes", type=int, default=200, help="训练 episode 数")
    ap.add_argument("--steps", type=int, default=200, help="每个 episode 的时间步数")
    ap.add_argument("--base-rate", type=float, default=5.0, help="任务到达率")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    env = make_env(args.steps, args.seed, args.base_rate)
    state_dim = 57                       # get_state_vector 输出维度
    n_actions = 10                       # 10 个集群

    agent = MultiAgentDQN(
        state_dim=state_dim,
        n_actions=n_actions,
        lr=args.lr,
        gamma=args.gamma,
        seed=args.seed,
    )

    print("=" * 60)
    print(f"开始训练 IDQN | episodes={args.episodes}, steps/episode={args.steps}")
    print(f"state_dim={state_dim}, n_actions={n_actions}, device={agent.device}")
    print("=" * 60)

    csv_path = os.path.join(args.outdir, "train_curve.csv")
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
                # 推进时间步并结算超时惩罚，分摊给本步决策
                bonus = env.advance()
                ep_reward += bonus
                if n_tasks > 0:
                    agent.buffer.add_reward_to_last(n_tasks, bonus / n_tasks)

            agent.decay_epsilon()
            avg_loss = ep_loss / max(n_loss, 1)
            if (ep + 1) % 20 == 0 or ep == 0:
                print(f"episode {ep+1:4d} | reward={ep_reward:9.1f} | "
                      f"eps={agent.epsilon:.3f} | loss={avg_loss:.3f}")
            writer.writerow([ep + 1, round(ep_reward, 2), round(agent.epsilon, 4),
                             round(avg_loss, 4)])

    model_path = os.path.join(args.outdir, "idqn_model.pt")
    agent.save(model_path)
    print(f"\n训练完成，模型已保存: {model_path}")
    print(f"训练曲线已保存: {csv_path}")


if __name__ == "__main__":
    main()
