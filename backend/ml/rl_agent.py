"""
Reinforcement Learning Pricing Agent
Deep Q-Network (DQN) + Actor-Critic policy for adaptive pricing
as described in the paper Section III-D.
"""

import os
import logging
import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, List, Optional
from collections import deque
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))

# ── Action Space ──────────────────────────────────────────────────────────────
# 9 discrete price adjustment actions (% change)
ACTIONS = np.array([-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05])
N_ACTIONS = len(ACTIONS)

# State: [price_ratio, demand_norm, competitor_ratio, day_of_week_norm,
#         is_festival, fairness_prev, volatility_prev, revenue_norm]
STATE_DIM = 8


@dataclass
class Experience:
    state:      np.ndarray
    action:     int
    reward:     float
    next_state: np.ndarray
    done:       bool


class ReplayBuffer:
    """Experience Replay Buffer for DQN training."""

    def __init__(self, capacity: int = 10_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, exp: Experience):
        self.buffer.append(exp)

    def sample(self, batch_size: int) -> List[Experience]:
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in idx]

    def __len__(self):
        return len(self.buffer)


class DQNPricingAgent:
    """
    Deep Q-Network pricing agent.
    Learns optimal pricing policy through simulated market interaction.
    """

    def __init__(
        self,
        state_dim:    int   = STATE_DIM,
        n_actions:    int   = N_ACTIONS,
        hidden_units: int   = 128,
        lr:           float = 1e-3,
        gamma:        float = 0.95,       # discount factor
        epsilon:      float = 1.0,        # initial exploration rate
        epsilon_min:  float = 0.05,
        epsilon_decay:float = 0.995,
        batch_size:   int   = 64,
        buffer_size:  int   = 10_000,
        target_update:int   = 100,        # steps between target net updates
    ):
        self.state_dim    = state_dim
        self.n_actions    = n_actions
        self.gamma        = gamma
        self.epsilon      = epsilon
        self.epsilon_min  = epsilon_min
        self.epsilon_decay= epsilon_decay
        self.batch_size   = batch_size
        self.target_update= target_update
        self.steps        = 0

        self.replay_buffer = ReplayBuffer(buffer_size)
        self._build_networks(hidden_units, lr)

    def _build_networks(self, hidden_units: int, lr: float):
        """Build online Q-network and target Q-network."""
        try:
            import tensorflow as tf
            from tensorflow import keras

            def _net(name):
                return keras.Sequential([
                    keras.Input(shape=(self.state_dim,)),
                    keras.layers.Dense(hidden_units, activation="relu"),
                    keras.layers.Dense(hidden_units, activation="relu"),
                    keras.layers.Dense(self.n_actions),
                ], name=name)

            self.q_net        = _net("Q_online")
            self.target_q_net = _net("Q_target")
            self._sync_target()

            self.optimizer = keras.optimizers.Adam(learning_rate=lr)
            self._tf_available = True
            logger.info(f"DQN networks built: state_dim={self.state_dim}, n_actions={self.n_actions}")

        except ImportError:
            logger.warning("TensorFlow not available — DQN running in heuristic mode")
            self._tf_available = False

    def _sync_target(self):
        """Hard update: copy weights from online → target network."""
        self.target_q_net.set_weights(self.q_net.get_weights())

    def encode_state(
        self,
        current_price:    float,
        competitor_price: float,
        predicted_demand: float,
        day_of_week:      int   = 0,
        is_festival:      int   = 0,
        prev_fairness:    float = 0.8,
        prev_volatility:  float = 0.9,
        prev_revenue:     float = 0.0,
        price_ref:        float = 90_000.0,
        max_revenue:      float = 1_000_000.0,
    ) -> np.ndarray:
        """Encode market context into a fixed-size state vector."""
        return np.array([
            current_price    / price_ref,             # price ratio (normalized)
            min(1.0, predicted_demand / 18.0),         # demand normalized (max 18 units)
            competitor_price / price_ref,              # competitor ratio
            day_of_week      / 6.0,                    # day of week (0–1)
            float(is_festival),                        # binary flag
            prev_fairness,                             # previous fairness score
            prev_volatility,                           # previous volatility score
            min(1.0, prev_revenue / max_revenue),      # revenue normalized
        ], dtype=np.float32)

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """ε-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)   # explore

        if not self._tf_available:
            # Heuristic fallback: prefer no-change or small adjustments
            return N_ACTIONS // 2  # action 4 = 0.0% change

        import tensorflow as tf
        q_values = self.q_net(state[np.newaxis], training=False)
        return int(tf.argmax(q_values[0]).numpy())     # exploit

    def compute_reward(
        self,
        suggested_price:  float,
        current_price:    float,
        competitor_price: float,
        actual_units:     float,
        fairness_score:   float,
        alpha:            float = 0.6,  # revenue weight
        beta:             float = 0.2,  # fairness weight
        gamma_r:          float = 0.2,  # stability weight
    ) -> float:
        """
        Multi-objective reward: R = α·Revenue + β·Fairness - γ·Volatility
        Matches the paper's multi-objective optimization objective.
        """
        revenue      = suggested_price * actual_units
        revenue_norm = min(1.0, revenue / 1_000_000.0)

        fairness = fairness_score  # already 0–1

        volatility_pen = abs(suggested_price - current_price) / (current_price + 1e-9)
        stability = max(0.0, 1.0 - volatility_pen * 10)

        reward = alpha * revenue_norm + beta * fairness + gamma_r * stability
        return float(reward)

    def store_experience(self, exp: Experience):
        self.replay_buffer.push(exp)

    def train_step(self) -> Optional[float]:
        """Sample a batch and perform one gradient update."""
        if not self._tf_available:
            return None
        if len(self.replay_buffer) < self.batch_size:
            return None

        import tensorflow as tf

        batch = self.replay_buffer.sample(self.batch_size)
        states      = np.array([e.state      for e in batch], dtype=np.float32)
        actions     = np.array([e.action     for e in batch], dtype=np.int32)
        rewards     = np.array([e.reward     for e in batch], dtype=np.float32)
        next_states = np.array([e.next_state for e in batch], dtype=np.float32)
        dones       = np.array([e.done       for e in batch], dtype=np.float32)

        # Target Q-values (Bellman equation)
        next_q = self.target_q_net(next_states, training=False)
        max_next_q = tf.reduce_max(next_q, axis=1)
        target_q = rewards + self.gamma * max_next_q * (1.0 - dones)

        with tf.GradientTape() as tape:
            q_values = self.q_net(states, training=True)
            action_mask = tf.one_hot(actions, self.n_actions)
            predicted_q = tf.reduce_sum(q_values * action_mask, axis=1)
            loss = tf.reduce_mean(tf.square(target_q - predicted_q))

        grads = tape.gradient(loss, self.q_net.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.q_net.trainable_variables)
        )

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Sync target network
        self.steps += 1
        if self.steps % self.target_update == 0:
            self._sync_target()

        return float(loss.numpy())

    def get_price_adjustment(self, action: int) -> float:
        """Convert action index to price adjustment percentage."""
        return float(ACTIONS[action])

    def simulate_episode(
        self,
        initial_price:    float,
        competitor_price: float,
        n_steps:          int   = 30,
    ) -> dict:
        """
        Simulate one pricing episode (e.g., one month of daily decisions).
        Returns episode statistics for logging.
        """
        price           = initial_price
        total_reward    = 0.0
        total_revenue   = 0.0
        price_history   = [price]
        action_history  = []
        fairness_history= []

        prev_fairness  = 0.8
        prev_volatility= 0.9
        prev_revenue   = 0.0

        from backend.ml.optimizer import demand_response

        for step in range(n_steps):
            state = self.encode_state(
                price, competitor_price,
                predicted_demand=5.0,
                day_of_week=step % 7,
                is_festival=int(step in [3, 4, 5]),
                prev_fairness=prev_fairness,
                prev_volatility=prev_volatility,
                prev_revenue=prev_revenue,
            )

            action = self.select_action(state, training=True)
            adj    = self.get_price_adjustment(action)
            new_price = price * (1 + adj)
            new_price = np.clip(new_price, initial_price * 0.85, initial_price * 1.15)

            # Simulate demand response
            demand = demand_response(5.0, price, new_price)
            comp_gap = abs(new_price - competitor_price) / (competitor_price + 1e-9)
            fairness = max(0.0, 1.0 - comp_gap * 2)
            revenue  = new_price * demand

            reward = self.compute_reward(new_price, price, competitor_price, demand, fairness)

            next_state = self.encode_state(
                new_price, competitor_price, demand,
                day_of_week=(step + 1) % 7,
                prev_fairness=fairness,
                prev_volatility=1.0 - abs(adj) * 10,
                prev_revenue=revenue,
            )

            self.store_experience(Experience(
                state=state, action=action, reward=reward,
                next_state=next_state, done=(step == n_steps - 1),
            ))
            self.train_step()

            # Update state
            price          = new_price
            prev_fairness  = fairness
            prev_revenue   = revenue
            total_reward  += reward
            total_revenue += revenue
            price_history.append(price)
            action_history.append(action)
            fairness_history.append(fairness)

        return {
            "total_reward":   total_reward,
            "total_revenue":  total_revenue,
            "final_price":    price,
            "avg_fairness":   np.mean(fairness_history),
            "price_history":  price_history,
            "final_epsilon":  self.epsilon,
        }

    def save(self, path: Path = MODEL_DIR / "dqn_agent.pkl"):
        """Save agent state (weights + hyperparams)."""
        if self._tf_available:
            self.q_net.save(str(MODEL_DIR / "dqn_q_net.keras"))
        state = {
            "epsilon":       self.epsilon,
            "steps":         self.steps,
            "tf_available":  self._tf_available,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"DQN agent saved → {path}")

    def load(self, path: Path = MODEL_DIR / "dqn_agent.pkl"):
        """Load agent state."""
        if path.exists():
            with open(path, "rb") as f:
                state = pickle.load(f)
            self.epsilon = state.get("epsilon", 0.05)
            self.steps   = state.get("steps", 0)
        q_net_path = MODEL_DIR / "dqn_q_net.keras"
        if self._tf_available and q_net_path.exists():
            from tensorflow import keras
            self.q_net = keras.models.load_model(str(q_net_path))
            self._sync_target()
        logger.info(f"DQN agent loaded ← {path}")
        return self


# ── Actor-Critic (A2C) Policy — lightweight version ───────────────────────────
class ActorCriticAgent:
    """
    Advantage Actor-Critic (A2C) agent as mentioned in the paper.
    Provides a continuous pricing policy (softmax over actions).
    """

    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self._build()

    def _build(self):
        try:
            import tensorflow as tf
            from tensorflow import keras
            inp = keras.Input(shape=(self.state_dim,))
            shared = keras.layers.Dense(64, activation="relu")(inp)
            shared = keras.layers.Dense(64, activation="relu")(shared)
            # Actor head — policy distribution
            actor_out = keras.layers.Dense(self.n_actions, activation="softmax", name="actor")(shared)
            # Critic head — value function
            critic_out = keras.layers.Dense(1, name="critic")(shared)
            self.model = keras.Model(inputs=inp, outputs=[actor_out, critic_out], name="A2C")
            self.optimizer = keras.optimizers.Adam(1e-3)
            self._tf_available = True
        except ImportError:
            self._tf_available = False

    def policy(self, state: np.ndarray) -> np.ndarray:
        """Return action probability distribution."""
        if not self._tf_available:
            # Uniform distribution fallback
            return np.ones(self.n_actions) / self.n_actions
        probs, _ = self.model(state[np.newaxis], training=False)
        return probs.numpy()[0]

    def select_action(self, state: np.ndarray) -> Tuple[int, float]:
        """Sample action from policy. Returns (action, log_prob)."""
        probs = self.policy(state)
        action = np.random.choice(self.n_actions, p=probs)
        log_prob = np.log(probs[action] + 1e-8)
        return action, log_prob


# ── Singleton instances ────────────────────────────────────────────────────────
dqn_agent = DQNPricingAgent()
a2c_agent = ActorCriticAgent()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Running DQN episode simulation...")
    result = dqn_agent.simulate_episode(
        initial_price=89900.0,
        competitor_price=87500.0,
        n_steps=30,
    )
    logger.info(f"Episode result: {result}")
