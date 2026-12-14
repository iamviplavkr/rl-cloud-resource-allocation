
import sys
from pathlib import Path

# Allow imports from the project root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from environment.cloud_simulator import CloudSimulator
from agents.q_learning import QLearningAgent


def train_agent(episodes=500, number_of_tasks=30):

    print("\nSTARTING Q-LEARNING TRAINING")
    print("=" * 55)

    env = CloudSimulator(
        seed=42,
        number_of_tasks=number_of_tasks
    )

    agent = QLearningAgent(
        actions=3,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05
    )

    episode_rewards = []

    for episode in range(1, episodes + 1):

        state = env.reset()
        total_reward = 0

        while True:

            action = agent.choose_action(
                state,
                training=True
            )

            next_state, reward, done, info = env.step(action)

            agent.learn(
                state,
                action,
                reward,
                next_state,
                done
            )

            total_reward += reward
            state = next_state

            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if episode % 50 == 0:

            recent_average = sum(
                episode_rewards[-50:]
            ) / 50

            print(
                f"Episode: {episode:03d}/{episodes} | "
                f"Average Reward: {recent_average:.2f} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"States Learned: {len(agent.q_table)}"
            )

    agent.save_model("results/q_table.pkl")

    print("\nTRAINING COMPLETED")
    print("=" * 55)

    print("Total Episodes:", episodes)
    print("Learned States:", len(agent.q_table))
    print("Final Epsilon:", round(agent.epsilon, 4))

    print(
        "Final 50 Episode Average Reward:",
        round(
            sum(episode_rewards[-50:]) /
            min(50, len(episode_rewards)),
            2
        )
    )

    return agent, episode_rewards


if __name__ == "__main__":

    train_agent(
        episodes=500,
        number_of_tasks=30
    )
