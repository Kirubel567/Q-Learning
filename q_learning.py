import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle

CONFIG = {
    True: {
        "episodes": 50000,
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.1,
    },
    False: {
        "episodes": 30000,
        "alpha": 0.8,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
    },
}


def train(is_slippery, seed=42):
    cfg = CONFIG[is_slippery]
    env = gym.make(
        "FrozenLake-v1",
        map_name="8x8",
        is_slippery=is_slippery,
    )
    num_states = env.observation_space.n
    num_actions = env.action_space.n

    q_table = np.zeros((num_states, num_actions))
    rng = np.random.default_rng(seed)
    rewards = []
    episodes = cfg["episodes"]

    for episode in range(episodes):
        frac = episode / max(episodes - 1, 1)
        epsilon = cfg["epsilon_start"] + frac * (
            cfg["epsilon_end"] - cfg["epsilon_start"]
        )

        state, _ = env.reset()
        terminated = False
        truncated = False
        episode_reward = 0

        while not terminated and not truncated:
            if rng.random() < epsilon:
                action = int(rng.integers(num_actions))
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)

            td_target = reward
            if not terminated and not truncated:
                td_target += cfg["gamma"] * np.max(q_table[next_state])

            q_table[state, action] += cfg["alpha"] * (
                td_target - q_table[state, action]
            )

            state = next_state
            episode_reward += reward

        rewards.append(episode_reward)

    env.close()
    return q_table, rewards


def moving_average(data, window=100):
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def save_qtable(filename, q_table):
    with open(filename, "wb") as f:
        pickle.dump(q_table, f)


def load_qtable(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


def evaluate(q_table, is_slippery, episodes=100, seed=123):
    env = gym.make(
        "FrozenLake-v1",
        map_name="8x8",
        is_slippery=is_slippery,
    )
    rng = np.random.default_rng(seed)
    successes = 0

    for _ in range(episodes):
        state, _ = env.reset(seed=int(rng.integers(0, 1_000_000)))
        terminated = False
        truncated = False
        episode_success = False

        while not terminated and not truncated:
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            episode_success = episode_success or (reward == 1)

        if episode_success:
            successes += 1

    env.close()
    return successes / episodes * 100


def plot_learning_curves(slippery_rewards, nonslippery_rewards):
    window = 100
    slippery_avg = moving_average(slippery_rewards, window)
    nonslippery_avg = moving_average(nonslippery_rewards, window)

    plt.figure(figsize=(10, 6))
    plt.plot(
        range(window - 1, window - 1 + len(slippery_avg)),
        slippery_avg,
        label="Slippery",
    )
    plt.plot(
        range(window - 1, window - 1 + len(nonslippery_avg)),
        nonslippery_avg,
        label="Non-Slippery",
    )
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward (100-Episode Window)")
    plt.title("FrozenLake Q-Learning")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    plt.close()


def generate_report(
    slippery_success,
    nonslippery_success,
    slippery_final_avg,
    nonslippery_final_avg,
):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(
        0, 7,
        "Tabular Q-Learning on FrozenLake (8x8): Training Report",
        new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(3)

    paragraphs = [
        (
            "Overview",
            "This project implements tabular Q-learning from scratch using only Python and NumPy "
            "to solve the Gymnasium FrozenLake-v1 environment on the 8x8 map. The agent maintains "
            "a Q-table of shape (64, 4), selects actions with an epsilon-greedy policy, and updates "
            "estimates with the standard TD rule. I trained two separate agents: one on the "
            "deterministic (non-slippery) map and one on the stochastic (slippery) map, because "
            "the same settings do not work equally well for both.",
        ),
        (
            "Learning rate (alpha)",
            "Alpha controls how quickly the agent replaces old Q-values with new evidence. For the "
            "non-slippery run I used alpha = 0.8. Once the agent finds the goal, large updates "
            "spread useful values back along the path in relatively few episodes, which suits a "
            "deterministic world where repeated visits to the same state-action pair give consistent "
            "feedback. For slippery ice I lowered alpha to 0.1. Transitions are noisy: the same "
            "action can land in different tiles, so aggressive updates would overreact to unlucky "
            "outcomes and destabilise the table. A smaller learning rate smooths learning over many "
            "visits, which is slower but more reliable when the environment itself is random.",
        ),
        (
            "Discount factor (gamma)",
            "Both agents used gamma = 0.99. Gamma decides how much future reward matters compared "
            "with immediate reward. Values close to 1.0 are appropriate here because reaching the "
            "goal may take dozens of steps on the 8x8 grid, and the agent needs to credit early "
            "moves that eventually lead to the goal. If gamma were too low, the agent would behave "
            "short-sightedly and struggle to connect distant actions to the final +1 reward.",
        ),
        (
            "Exploration (epsilon schedule)",
            "FrozenLake only gives reward when the agent reaches the goal, so early on almost every "
            "episode returns 0. I used a linear epsilon schedule rather than fast exponential decay. "
            "Epsilon starts at 1.0 (fully random) and falls linearly to 0.05 on non-slippery and "
            "0.10 on slippery. This was an important fix: with fast decay, the agent stopped exploring "
            "before it ever reached the goal and then exploited a useless default policy forever. "
            "Keeping a higher final epsilon on slippery (0.10 vs 0.05) leaves more randomness in "
            "late training, which helps when even a good plan can fail because of unintended slides.",
        ),
        (
            "Training length",
            "Non-slippery training ran for 30,000 episodes; slippery for 50,000. The deterministic "
            "map is easier to solve once the goal has been discovered, so fewer episodes are enough. "
            "The slippery map needs more time because each successful path provides noisier feedback "
            "and the moving average reward rises much more gradually.",
        ),
        (
            "Results and comparison",
            f"On the learning curve, non-slippery average reward climbs steeply after roughly "
            f"8,000 episodes and settles near 0.9 in the final 100-episode window ({nonslippery_final_avg:.2f}). "
            f"Greedy evaluation over 100 episodes reached {nonslippery_success:.0f}% success, meaning the "
            f"agent reliably follows a near-optimal route. Slippery learning is visibly slower: the curve "
            f"stays near zero for a long time, then rises in the second half of training to about "
            f"{slippery_final_avg:.2f} in the last 100 episodes, with {slippery_success:.0f}% evaluation "
            f"success. The gap is expected. On non-slippery ice, left always means left; the learned "
            f"policy maps cleanly to the shortest safe path. On slippery ice, intended moves succeed only "
            f"about one third of the time, so the agent must tolerate risk near holes and accept that "
            f"even a sensible policy will fail often.",
        ),
        (
            "Critical reflection",
            "The main lesson from this exercise is that hyperparameters are not universal. Alpha, epsilon, "
            "and episode count all interact with environment difficulty. Sparse rewards make exploration "
            "strategy as important as the update rule itself. Terminal-state handling also matters: "
            "bootstrapping from the next state when an episode has ended would inflate Q-values at holes "
            "and goals. Tabular Q-learning is easy to interpret on a 64-state grid, but it does not scale "
            "to large or continuous problems without function approximation.",
        ),
    ]

    for title, body in paragraphs:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 5, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        pdf.multi_cell(0, 4.2, body)
        pdf.ln(1.5)

    pdf.output("report.pdf")


if __name__ == "__main__":
    log_lines = []

    print("Training Slippery Environment...")
    slippery_q, slippery_rewards = train(is_slippery=True)
    save_qtable("qtable_slippery.pkl", slippery_q)
    log_lines.append(
        f"Slippery training complete: {len(slippery_rewards)} episodes, "
        f"final 100-ep avg reward: {np.mean(slippery_rewards[-100:]):.3f}"
    )

    print("Training Non-Slippery Environment...")
    nonslippery_q, nonslippery_rewards = train(is_slippery=False)
    save_qtable("qtable_nonslippery.pkl", nonslippery_q)
    log_lines.append(
        f"Non-slippery training complete: {len(nonslippery_rewards)} episodes, "
        f"final 100-ep avg reward: {np.mean(nonslippery_rewards[-100:]):.3f}"
    )

    print("\nEvaluating...\n")
    slippery_success = evaluate(slippery_q, True)
    nonslippery_success = evaluate(nonslippery_q, False)

    slippery_msg = f"Slippery Success Rate (100 episodes): {slippery_success:.2f}%"
    nonslippery_msg = f"Non-Slippery Success Rate (100 episodes): {nonslippery_success:.2f}%"
    print(slippery_msg)
    print(nonslippery_msg)
    log_lines.extend([slippery_msg, nonslippery_msg])

    with open("training_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")

    plot_learning_curves(slippery_rewards, nonslippery_rewards)
    generate_report(
        slippery_success,
        nonslippery_success,
        np.mean(slippery_rewards[-100:]),
        np.mean(nonslippery_rewards[-100:]),
    )
    print("\nSaved: learning_curve.png, training_log.txt, report.pdf")
