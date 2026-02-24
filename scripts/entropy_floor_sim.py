#!/usr/bin/env python3
"""Probe 001 — Entropy Floor Toy World (with sweep capability)

Tests: Does maintaining a minimum action entropy floor improve robustness under
environment perturbations compared to an agent that collapses to a dominant mode?
"""

import random
import math
import json
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

# --- Environment ---
class ToyEnv:
    def __init__(self, n_actions=10, context_dim=5, switch_interval=100, seed=0):
        self.n_actions = n_actions
        self.context_dim = context_dim
        self.switch_interval = switch_interval
        self.step_count = 0
        self.reward_map = [random.random() for _ in range(n_actions)]
        random.seed(seed)

    def context(self):
        return [random.gauss(0, 1) for _ in range(self.context_dim)]

    def step(self, action):
        self.step_count += 1
        if self.step_count % self.switch_interval == 0:
            self.perturb()
        reward = self.reward_map[action]
        return reward

    def perturb(self):
        for i in range(self.n_actions):
            self.reward_map[i] = random.random()

# --- Agents ---
class CollapseAgent:
    def __init__(self, n_actions, tau_start=1.0, tau_min=0.01, tau_decay=0.999):
        self.n_actions = n_actions
        self.tau = tau_start
        self.tau_min = tau_min
        self.tau_decay = tau_decay
        self.q = [0.0 for _ in range(n_actions)]
        self.action_counts = [0 for _ in range(n_actions)]

    def select(self):
        max_q = max(self.q)
        if max_q - min(self.q) > 1e-8:
            exp_vals = [math.exp((q - max_q) / self.tau) for q in self.q]
            sum_exp = sum(exp_vals)
            probs = [v / sum_exp for v in exp_vals]
        else:
            probs = [1.0 / self.n_actions] * self.n_actions
        action = random.choices(range(self.n_actions), weights=probs)[0]
        self.action_counts[action] += 1
        return action

    def update(self, action, reward):
        n = self.action_counts[action]
        self.q[action] = self.q[action] + (reward - self.q[action]) / n
        self.tau = max(self.tau_min, self.tau * self.tau_decay)

    def action_entropy(self):
        total = sum(self.action_counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in self.action_counts if c > 0]
        ent = -sum(p * math.log(p) for p in probs)
        return ent

class EntropyFloorAgent:
    def __init__(self, n_actions, tau_start=1.0, tau_min=0.01, tau_decay=0.999, entropy_floor=0.5):
        self.n_actions = n_actions
        self.tau = tau_start
        self.tau_min = tau_min
        self.tau_decay = tau_decay
        self.entropy_floor = entropy_floor
        self.q = [0.0 for _ in range(n_actions)]
        self.action_counts = [0 for _ in range(n_actions)]

    def select(self):
        max_q = max(self.q)
        if max_q - min(self.q) > 1e-8:
            exp_vals = [math.exp((q - max_q) / self.tau) for q in self.q]
            sum_exp = sum(exp_vals)
            probs = [v / sum_exp for v in exp_vals]
        else:
            probs = [1.0 / self.n_actions] * self.n_actions
        action = random.choices(range(self.n_actions), weights=probs)[0]
        self.action_counts[action] += 1
        return action

    def update(self, action, reward):
        n = self.action_counts[action]
        self.q[action] = self.q[action] + (reward - self.q[action]) / n
        self.tau = max(self.tau_min, self.tau * self.tau_decay)
        ent = self.action_entropy()
        if ent < self.entropy_floor:
            self.tau = min(1.0, self.tau * 1.5)

    def action_entropy(self):
        total = sum(self.action_counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in self.action_counts if c > 0]
        ent = -sum(p * math.log(p) for p in probs)
        return ent

# --- Simulation Core ---
def run_simulation(steps=500, switch_interval=100, seed=42, entropy_floor=0.5, tau_decay=0.999, tau_min=0.01):
    random.seed(seed)
    env = ToyEnv(n_actions=10, context_dim=5, switch_interval=switch_interval, seed=seed)
    collapse = CollapseAgent(n_actions=10, tau_decay=tau_decay, tau_min=tau_min)
    floor_agent = EntropyFloorAgent(n_actions=10, entropy_floor=entropy_floor, tau_decay=tau_decay, tau_min=tau_min)

    collapse_rewards = []
    floor_rewards = []
    collapse_entropies = []
    floor_entropies = []
    perturbation_steps = []

    for step in range(steps):
        collapse_entropies.append(collapse.action_entropy())
        floor_entropies.append(floor_agent.action_entropy())

        a1 = collapse.select()
        a2 = floor_agent.select()

        r1 = env.step(a1)
        r2 = env.step(a2)

        collapse.update(a1, r1)
        floor_agent.update(a2, r2)

        collapse_rewards.append(r1)
        floor_rewards.append(r2)

        if step > 0 and step % switch_interval == 0:
            perturbation_steps.append(step)

    return {
        "collapse": {"rewards": collapse_rewards, "entropies": collapse_entropies},
        "floor": {"rewards": floor_rewards, "entropies": floor_entropies, "floor_value": entropy_floor},
        "perturbations": perturbation_steps
    }

def moving_avg(arr, window=20):
    return [sum(arr[max(0,i-window):i+1])/min(i+1,window) for i in range(len(arr))]

def compute_recovery_time(rewards, perturbations, window=20, baseline_frac=0.9):
    mv = moving_avg(rewards, window)
    rec_times = []
    for p in perturbations:
        if p >= len(mv):
            continue
        pre_start = max(0, p - window)
        pre_avg = mv[pre_start]
        target = pre_avg * baseline_frac
        for s in range(p, min(p+200, len(mv))):
            if mv[s] >= target:
                rec_times.append(s - p)
                break
        else:
            rec_times.append(None)
    return rec_times

def aggregate_results(all_results):
    """Compute mean recovery, reward delta, entropy delta across seeds for each (floor, tau_decay, tau_min)."""
    by_key = {}
    for res in all_results:
        floor = res["floor"]["floor_value"]
        tau_decay = res["params"]["tau_decay"]
        tau_min = res["params"]["tau_min"]
        key = (floor, tau_decay, tau_min)
        if key not in by_key:
            by_key[key] = {"recovery_times": [], "mean_reward": [], "mean_entropy": []}
        # recovery times
        rec_c = compute_recovery_time(res["collapse"]["rewards"], res["perturbations"])
        rec_f = compute_recovery_time(res["floor"]["rewards"], res["perturbations"])
        rec_c = [r for r in rec_c if r is not None]
        rec_f = [r for r in rec_f if r is not None]
        if rec_c and rec_f:
            by_key[key]["recovery_times"].append((sum(rec_c)/len(rec_c), sum(rec_f)/len(rec_f)))
        # mean reward
        avg_c = sum(res["collapse"]["rewards"]) / len(res["collapse"]["rewards"])
        avg_f = sum(res["floor"]["rewards"]) / len(res["floor"]["rewards"])
        by_key[key]["mean_reward"].append((avg_c, avg_f))
        # mean entropy
        ent_c = sum(res["collapse"]["entropies"]) / len(res["collapse"]["entropies"])
        ent_f = sum(res["floor"]["entropies"]) / len(res["floor"]["entropies"])
        by_key[key]["mean_entropy"].append((ent_c, ent_f))

    # Aggregate per key
    summary = []
    for (floor, tau_decay, tau_min) in sorted(by_key.keys()):
        data = by_key[(floor, tau_decay, tau_min)]
        rec_c_vals = [r[0] for r in data["recovery_times"]]
        rec_f_vals = [r[1] for r in data["recovery_times"]]
        reward_c_vals = [r[0] for r in data["mean_reward"]]
        reward_f_vals = [r[1] for r in data["mean_reward"]]
        ent_c_vals = [r[0] for r in data["mean_entropy"]]
        ent_f_vals = [r[1] for r in data["mean_entropy"]]

        rec_c_mean = sum(rec_c_vals) / len(rec_c_vals) if rec_c_vals else None
        rec_f_mean = sum(rec_f_vals) / len(rec_f_vals) if rec_f_vals else None
        reward_c_mean = sum(reward_c_vals) / len(reward_c_vals) if reward_c_vals else None
        reward_f_mean = sum(reward_f_vals) / len(reward_f_vals) if reward_f_vals else None
        ent_c_mean = sum(ent_c_vals) / len(ent_c_vals) if ent_c_vals else None
        ent_f_mean = sum(ent_f_vals) / len(ent_f_vals) if ent_f_vals else None

        summary.append({
            "floor": floor,
            "tau_decay": tau_decay,
            "tau_min": tau_min,
            "n_seeds": len(rec_c_vals),
            "avg_recovery_collapse": rec_c_mean,
            "avg_recovery_floor": rec_f_mean,
            "avg_reward_collapse": reward_c_mean,
            "avg_reward_floor": reward_f_mean,
            "avg_entropy_collapse": ent_c_mean,
            "avg_entropy_floor": ent_f_mean
        })
    return summary

def print_summary_table(summary):
    print("\n=== Entropy Floor Sweep ===")
    print(f"{'Floor':<6} {'Rec_C':<8} {'Rec_F':<8} {'Δrec':<8} {'Rew_C':<8} {'Rew_F':<8} {'Δrew':<8}")
    for row in summary:
        rec_c = row["avg_recovery_collapse"] or float('nan')
        rec_f = row["avg_recovery_floor"] or float('nan')
        delta_rec = rec_f - rec_c if rec_c and rec_f else None
        rew_c = row["avg_reward_collapse"] or float('nan')
        rew_f = row["avg_reward_floor"] or float('nan')
        delta_rew = rew_f - rew_c if rew_c and rew_f else None
        print(f"{row['floor']:<6.2f} {rec_c:<8.1f} {rec_f:<8.1f} {delta_rec or -1:<8.1f} {rew_c:<8.4f} {rew_f:<8.4f} {delta_rew or -1:<8.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--switch", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--floors", nargs="+", type=float, default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.2])
    ap.add_argument("--tau-decays", nargs="+", type=float, default=[0.99, 0.995, 0.999])
    ap.add_argument("--tau-mins", nargs="+", type=float, default=[0.001, 0.01, 0.1])
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    all_results = []
    from itertools import product
    for floor, tau_decay, tau_min in product(args.floors, args.tau_decays, args.tau_mins):
        for seed in range(args.seeds):
            seed_val = seed + 42
            res = run_simulation(
                steps=args.steps,
                switch_interval=args.switch,
                seed=seed_val,
                entropy_floor=floor,
                tau_decay=tau_decay,
                tau_min=tau_min
            )
            # Attach parameters to result for later aggregation
            res["params"] = {"floor": floor, "tau_decay": tau_decay, "tau_min": tau_min, "seed": seed_val}
            all_results.append(res)

    # For summary, we can aggregate by (floor, tau_decay, tau_min) across seeds
    summary = aggregate_results(all_results)

    # Print a concise table: floor, tau_decay, tau_min, avg_rec_collapse, avg_rec_floor, delta_rec, avg_rew_collapse, avg_rew_floor, delta_rew
    print("\n=== Surface Sweep ===")
    print("floor\ttau_decay\ttau_min\trec_C\trec_F\tdelta\treward_C\treward_F\tdelta_rew")
    for row in summary:
        rec_c = row.get("avg_recovery_collapse") or float('nan')
        rec_f = row.get("avg_recovery_floor") or float('nan')
        delta_rec = (rec_f - rec_c) if (rec_c and rec_f) else None
        rew_c = row.get("avg_reward_collapse") or float('nan')
        rew_f = row.get("avg_reward_floor") or float('nan')
        delta_rew = (rew_f - rew_c) if (rew_c and rew_f) else None
        print(f"{row['floor']:.2f}\t{row['tau_decay']:.3f}\t{row['tau_min']:.3f}\t{rec_c:.2f}\t{rec_f:.2f}\t{delta_rec:.2f}\t{rew_c:.4f}\t{rew_f:.4f}\t{delta_rew:.4f}")

    if args.output:
        out = {
            "generated_at": datetime.now().isoformat(),
            "params": vars(args),
            "summary": summary,
            "raw": all_results
        }
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote full results to {args.output}")

if __name__ == "__main__":
    main()
