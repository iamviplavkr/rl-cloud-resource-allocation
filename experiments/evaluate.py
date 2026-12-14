
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from environment.cloud_simulator import CloudSimulator
from agents.q_learning import QLearningAgent

from baselines.schedulers import (
    FirstFitScheduler,
    RoundRobinScheduler,
    RandomScheduler
)


def evaluate_policy(name, env, choose_action):

    state = env.reset()

    while True:

        action = choose_action(state, env)

        next_state, reward, done, info = env.step(action)

        state = next_state

        if done:
            break

    metrics = env.get_metrics()
    metrics["algorithm"] = name

    return metrics


def main():

    print("\nMULTI-WORKLOAD PERFORMANCE EVALUATION")
    print("=" * 65)

    agent = QLearningAgent(actions=3)
    agent.load_model("results/q_table.pkl")

    results = []

    # Evaluate all algorithms on 20 different workloads.
    for seed in range(42, 62):

        print(f"\nEvaluating workload {seed - 41}/20 (Seed: {seed})")

        algorithms = [
            (
                "Q-Learning",
                lambda state, env: agent.choose_action(
                    state,
                    training=False
                )
            ),
            (
                "First Fit",
                FirstFitScheduler().choose_action
            ),
            (
                "Round Robin",
                RoundRobinScheduler().choose_action
            ),
            (
                "Random",
                RandomScheduler(seed=seed).choose_action
            )
        ]

        for name, policy in algorithms:

            env = CloudSimulator(
                seed=seed,
                number_of_tasks=30
            )

            metrics = evaluate_policy(name, env, policy)
            metrics["seed"] = seed

            results.append(metrics)

    df = pd.DataFrame(results)

    # Save individual workload results.
    raw_path = ROOT / "results" / "evaluation_results.csv"
    df.to_csv(raw_path, index=False)

    # Calculate average performance across workloads.
    metrics_to_average = [
        "completion_rate",
        "rejection_rate",
        "sla_violation_rate",
        "average_execution_time",
        "average_cpu_utilization",
        "average_memory_utilization",
        "sla_violations",
        "total_reward"
    ]

    summary = df.groupby("algorithm")[metrics_to_average].mean()

    summary = summary.sort_values(
        by="total_reward",
        ascending=False
    )

    summary_path = ROOT / "results" / "evaluation_summary.csv"
    summary.to_csv(summary_path)

    print("\n\nFINAL MULTI-WORKLOAD RESULTS")
    print("=" * 75)

    print(summary.round(2).to_string())

    print("\nFiles saved:")
    print(raw_path)
    print(summary_path)


if __name__ == "__main__":
    main()
