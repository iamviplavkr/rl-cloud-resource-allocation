
import random
import pickle
from pathlib import Path
from collections import defaultdict


class QLearningAgent:

    def __init__(
        self,
        actions=3,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=42
    ):

        self.actions = actions

        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.random = random.Random(seed)

        # Initialize Q-table.
        self.q_table = defaultdict(
            lambda: [0.0] * self.actions
        )

    # --------------------------------------------------------
    # ACTION SELECTION: EPSILON-GREEDY
    # --------------------------------------------------------

    def choose_action(self, state, training=True):

        # Exploration: select a random VM.
        if training and self.random.random() < self.epsilon:

            return self.random.randrange(self.actions)

        # Exploitation: select the best known action.
        q_values = self.q_table[state]

        max_value = max(q_values)

        best_actions = [
            action
            for action, value in enumerate(q_values)
            if value == max_value
        ]

        return self.random.choice(best_actions)

    # --------------------------------------------------------
    # Q-LEARNING UPDATE
    # --------------------------------------------------------

    def learn(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        current_q = self.q_table[state][action]

        # Calculate target using Bellman equation.
        if done or next_state is None:

            target = reward

        else:

            future_q = max(
                self.q_table[next_state]
            )

            target = (
                reward + self.gamma * future_q
            )

        # Update Q-value.
        self.q_table[state][action] = (

            current_q
            + self.lr * (target - current_q)

        )

    # --------------------------------------------------------
    # EXPLORATION DECAY
    # --------------------------------------------------------

    def decay_epsilon(self):

        self.epsilon = max(

            self.epsilon_min,

            self.epsilon * self.epsilon_decay

        )

    # --------------------------------------------------------
    # SAVE TRAINED MODEL
    # --------------------------------------------------------

    def save_model(self, filepath="results/q_table.pkl"):

        path = Path(filepath)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(path, "wb") as file:

            pickle.dump(
                dict(self.q_table),
                file
            )

        print(f"Model saved successfully: {path}")

    # --------------------------------------------------------
    # LOAD TRAINED MODEL
    # --------------------------------------------------------

    def load_model(self, filepath="results/q_table.pkl"):

        path = Path(filepath)

        if not path.exists():

            raise FileNotFoundError(
                f"Model not found: {path}"
            )

        with open(path, "rb") as file:

            saved_table = pickle.load(file)

        self.q_table.update(saved_table)

        print(f"Model loaded successfully: {path}")

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    def get_model_info(self):

        return {

            "total_states": len(self.q_table),

            "actions": self.actions,

            "learning_rate": self.lr,

            "discount_factor": self.gamma,

            "epsilon": round(self.epsilon, 4),

            "minimum_epsilon": self.epsilon_min

        }
