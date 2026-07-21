

import numpy as np
import matplotlib.pyplot as plt
from traffic_simulator import TrafficIntersection, FixedTimeController, DIRECTIONS
from rl_agent import QLearningAgent

STEPS_PER_EPISODE = 300
N_TRAIN_EPISODES = 800
N_EVAL_EPISODES = 30


def train_agent():
    print("Training AI (Q-Learning) traffic signal controller...")
    env = TrafficIntersection(seed=1)
    agent = QLearningAgent(n_actions=len(DIRECTIONS), seed=1)

    episode_rewards = []
    for ep in range(N_TRAIN_EPISODES):
        state = env.reset()
        ep_reward = 0
        for _ in range(STEPS_PER_EPISODE):
            action = agent.act(state, explore=True)
            next_state, reward, _ = env.step(action)
            agent.learn(state, action, reward, next_state)
            state = next_state
            ep_reward += reward
        agent.decay_epsilon()
        episode_rewards.append(ep_reward)

        if (ep + 1) % 50 == 0:
            avg_recent = np.mean(episode_rewards[-50:])
            print(f"  Episode {ep+1}/{N_TRAIN_EPISODES} | "
                  f"avg reward (last 50): {avg_recent:.1f} | "
                  f"epsilon: {agent.epsilon:.3f} | "
                  f"states learned: {agent.n_states_seen}")

    return agent, episode_rewards


def evaluate(controller_type, agent=None, seed_offset=1000):
    """Run N_EVAL_EPISODES fresh episodes and collect metrics."""
    avg_waits = []
    max_queue_seen = []
    throughputs = []

    for ep in range(N_EVAL_EPISODES):
        env = TrafficIntersection(seed=seed_offset + ep)
        state = env.reset()

        if controller_type == "fixed":
            controller = FixedTimeController(green_duration=8)
            controller.reset()

        peak_q = 0
        for _ in range(STEPS_PER_EPISODE):
            if controller_type == "fixed":
                action = controller.act()
            else:  # AI
                action = agent.act(state, explore=False)
            state, _, info = env.step(action)
            peak_q = max(peak_q, sum(info["queues"].values()))

        avg_waits.append(env.avg_queue_length)
        max_queue_seen.append(peak_q)
        throughputs.append(env.total_departed)

    return {
        "avg_queue": np.array(avg_waits),
        "max_queue": np.array(max_queue_seen),
        "throughput": np.array(throughputs),
    }


def print_report(fixed_metrics, ai_metrics):
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON: Fixed-Time vs AI-Based Signal Control")
    print("=" * 60)
    print(f"{'Metric':<35}{'Fixed-Time':>12}{'AI (RL)':>12}")
    print("-" * 60)

    fw, aw = fixed_metrics["avg_queue"].mean(), ai_metrics["avg_queue"].mean()
    print(f"{'Avg queue length (vehicles waiting)':<35}{fw:>12.2f}{aw:>12.2f}")

    fq, aq = fixed_metrics["max_queue"].mean(), ai_metrics["max_queue"].mean()
    print(f"{'Avg peak queue length':<35}{fq:>12.2f}{aq:>12.2f}")

    ft, at = fixed_metrics["throughput"].mean(), ai_metrics["throughput"].mean()
    print(f"{'Avg vehicles cleared / episode':<35}{ft:>12.2f}{at:>12.2f}")

    improvement = 100 * (fw - aw) / fw if fw else 0
    print("-" * 60)
    print(f"AI controller reduces average queue length by {improvement:.1f}% "
          f"versus fixed-time signals.")
    print("=" * 60 + "\n")


def make_plots(fixed_metrics, ai_metrics, episode_rewards):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Training curve
    ax = axes[0, 0]
    window = 20
    smoothed = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
    ax.plot(smoothed, color="#2563eb")
    ax.set_title("AI Agent Training Curve (higher = less congestion)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Total reward (smoothed)")
    ax.grid(alpha=0.3)

    # 2. Avg queue length comparison
    ax = axes[0, 1]
    data = [fixed_metrics["avg_queue"], ai_metrics["avg_queue"]]
    bp = ax.boxplot(data, tick_labels=["Fixed-Time", "AI (RL)"], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#f97316", "#22c55e"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_title("Average Queue Length (Vehicles Waiting)")
    ax.set_ylabel("Vehicles")
    ax.grid(alpha=0.3)

    # 3. Peak queue comparison
    ax = axes[1, 0]
    data = [fixed_metrics["max_queue"], ai_metrics["max_queue"]]
    bp = ax.boxplot(data, tick_labels=["Fixed-Time", "AI (RL)"], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#f97316", "#22c55e"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_title("Peak Queue Length Reached")
    ax.set_ylabel("Vehicles")
    ax.grid(alpha=0.3)

    # 4. Throughput comparison
    ax = axes[1, 1]
    labels = ["Fixed-Time", "AI (RL)"]
    means = [fixed_metrics["throughput"].mean(), ai_metrics["throughput"].mean()]
    stds = [fixed_metrics["throughput"].std(), ai_metrics["throughput"].std()]
    bars = ax.bar(labels, means, yerr=stds, capsize=6,
                  color=["#f97316", "#22c55e"], alpha=0.75)
    ax.set_title("Vehicles Cleared per Episode (Throughput)")
    ax.set_ylabel("Vehicles")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = "outputs/comparison_report.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved comparison charts to {out_path}")


if __name__ == "__main__":
    agent, episode_rewards = train_agent()
    agent.save("outputs/trained_q_table.pkl")
    print("Saved trained Q-table to outputs/trained_q_table.pkl\n")

    print("Evaluating fixed-time baseline...")
    fixed_metrics = evaluate("fixed")
    print("Evaluating AI (RL) controller...")
    ai_metrics = evaluate("ai", agent=agent)

    print_report(fixed_metrics, ai_metrics)
    make_plots(fixed_metrics, ai_metrics, episode_rewards)
