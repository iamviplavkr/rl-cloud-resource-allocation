# RL-Based Cloud Resource Allocation

A Reinforcement Learning-based cloud resource allocation system that uses Q-Learning to make intelligent task scheduling decisions across heterogeneous virtual machines.

## Overview

This project simulates a cloud computing environment and evaluates intelligent resource allocation strategies against traditional scheduling algorithms.

The system implements:
- Q-Learning-based resource allocation.
- First Fit scheduling.
- Round Robin scheduling.
- Random allocation baseline.
- Multi-workload performance evaluation.
- Interactive Streamlit dashboard for result visualization.

## System Architecture

| Component | Description |
|---|---|
| Environment | Cloud simulation and resource management |
| Agents | Q-Learning-based scheduling agent |
| Baselines | First Fit, Round Robin, Random |
| Experiments | Training and evaluation workflows |
| Dashboard | Performance visualization |
| Results | Evaluation metrics and trained Q-table |

## Cloud Infrastructure

The simulated environment consists of three heterogeneous virtual machines.

| Virtual Machine | CPU Cores | Memory |
|---|---:|---:|
| VM-1 | 8 | 16 GB |
| VM-2 | 12 | 24 GB |
| VM-3 | 16 | 32 GB |

## Reinforcement Learning

The project uses a Q-Learning agent with the following configuration:

| Parameter | Value |
|---|---:|
| Learning Rate | 0.1 |
| Discount Factor | 0.95 |
| Initial Epsilon | 1.0 |
| Epsilon Decay | 0.995 |
| Minimum Epsilon | 0.05 |
| Training Episodes | 500 |
| Actions | 3 |

Training was conducted using multiple workloads, followed by evaluation across 20 independent workload seeds.

## Performance Evaluation

The following results represent the average performance across 20 evaluation workloads.

| Algorithm | Completion Rate | SLA Violation Rate | CPU Utilization |
|---|---:|---:|---:|
| First Fit | 99.67% | 73.33% | 33.65% |
| Round Robin | 89.83% | 66.00% | 29.97% |
| Q-Learning | 84.33% | 60.50% | 28.58% |
| Random | 81.50% | 67.67% | 27.80% |

### Key Observations

- First Fit achieved the highest task completion rate.
- Q-Learning achieved the lowest SLA violation rate among the evaluated algorithms.
- The results demonstrate trade-offs between task completion, resource utilization, and SLA performance.
- Q-Learning provides a learning-based alternative to traditional scheduling strategies.

## Technology Stack

- **Language:** Python
- **Reinforcement Learning:** Q-Learning
- **Data Processing:** NumPy, Pandas
- **Visualization:** Streamlit
- **Development:** Git, GitHub

## Repository Structure

```text
rl-cloud-allocation/
├── agents/
├── baselines/
├── dashboard/
├── environment/
├── experiments/
├── results/
└── .gitignore
```

## Future Improvements

- Explore Deep Q-Networks (DQN).
- Introduce dynamic workloads and changing resource availability.
- Improve task scheduling through multi-objective optimization.
- Evaluate scalability under larger cloud environments.

## Author

**Viplav Kumar**

[GitHub](https://github.com/iamviplavkr)
