
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from traffic_simulator import TrafficIntersection, FixedTimeController, DIRECTIONS
from rl_agent import QLearningAgent

N_STEPS = 150
Q_TABLE_PATH = "outputs/trained_q_table.pkl"


def get_agent():
    agent = QLearningAgent(n_actions=len(DIRECTIONS))
    if os.path.exists(Q_TABLE_PATH):
        agent.load(Q_TABLE_PATH)
        print(f"Loaded pretrained agent from {Q_TABLE_PATH}")
    else:
        print("No pretrained agent found — run train_and_compare.py first "
              "for a properly trained agent. Using an untrained one for now.")
    return agent


def run_dashboard():
    seed = 7
    env_fixed = TrafficIntersection(seed=seed)
    env_ai = TrafficIntersection(seed=seed)  # identical random traffic stream
    state_fixed = env_fixed.reset()
    state_ai = env_ai.reset()

    fixed_ctrl = FixedTimeController(green_duration=8)
    agent = get_agent()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.suptitle("Smart Traffic Management — Live Comparison", fontsize=14, fontweight="bold")

    bar_colors = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444"]

    def setup_axis(ax, title):
        ax.set_title(title)
        ax.set_ylim(0, 40)
        ax.set_ylabel("Vehicles queued")
        bars = ax.bar(DIRECTIONS, [0, 0, 0, 0], color=bar_colors)
        return bars

    bars_fixed = setup_axis(axes[0], "Fixed-Time Controller (Traditional)")
    bars_ai = setup_axis(axes[1], "AI-Based Controller (Reinforcement Learning)")

    green_marker_fixed = axes[0].text(0.02, 0.95, "", transform=axes[0].transAxes,
                                       fontsize=11, va="top",
                                       bbox=dict(boxstyle="round", fc="lightgreen"))
    green_marker_ai = axes[1].text(0.02, 0.95, "", transform=axes[1].transAxes,
                                    fontsize=11, va="top",
                                    bbox=dict(boxstyle="round", fc="lightgreen"))
    step_text = fig.text(0.5, 0.02, "", ha="center", fontsize=10)

    def update(frame):
        nonlocal state_fixed, state_ai

        action_fixed = fixed_ctrl.act()
        state_fixed, _, info_fixed = env_fixed.step(action_fixed)

        action_ai = agent.act(state_ai, explore=False)
        state_ai, _, info_ai = env_ai.step(action_ai)

        for bar, d in zip(bars_fixed, DIRECTIONS):
            bar.set_height(info_fixed["queues"][d])
        for bar, d in zip(bars_ai, DIRECTIONS):
            bar.set_height(info_ai["queues"][d])

        green_marker_fixed.set_text(f"GREEN: {info_fixed['green']}")
        green_marker_ai.set_text(f"GREEN: {info_ai['green']}")

        step_text.set_text(
            f"Step {frame+1}/{N_STEPS}   |   "
            f"Fixed total waiting: {sum(info_fixed['queues'].values())}   |   "
            f"AI total waiting: {sum(info_ai['queues'].values())}"
        )
        return list(bars_fixed) + list(bars_ai) + [green_marker_fixed, green_marker_ai, step_text]

    anim = animation.FuncAnimation(fig, update, frames=N_STEPS, interval=150, blit=False)

    out_path = "outputs/live_dashboard.gif"
    print(f"Rendering animation to {out_path} (this takes a little while)...")
    anim.save(out_path, writer="pillow", fps=6)
    print("Done.")


if __name__ == "__main__":
    run_dashboard()
