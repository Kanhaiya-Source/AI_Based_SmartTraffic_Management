# Smart Traffic Management System using AI

A university-level project that uses **Reinforcement Learning** and **Computer
Vision** to control a traffic signal adaptively — reducing average vehicle
wait time compared to a traditional fixed-time signal.

---

## 1. Problem Statement

Most real-world traffic signals still run on a **fixed-time cycle** (e.g.
North gets green for 30s, then East, then South, then West, on repeat) —
regardless of how much traffic is actually waiting at each approach. This
wastes green time on empty roads while congestion builds up on busy ones.

This project builds a small but complete **AI-based traffic signal controller**
that:
1. **Senses** traffic — via a computer-vision vehicle detector (OpenCV) that
   counts vehicles from a camera feed.
2. **Decides** — via a Reinforcement Learning (Q-Learning) agent that learns,
   through trial and error, which direction should get the green light at
   each moment to minimise overall congestion.
3. **Acts** — by controlling the simulated intersection's signal.

It then rigorously compares the AI controller against the traditional
fixed-time baseline on identical traffic conditions.

---

## 2. System Architecture

```
                    ┌───────────────────────────┐
                    │   Traffic Camera / Video   │
                    └─────────────┬─────────────┘
                                  │ frames
                                  ▼
                 ┌────────────────────────────────┐
                 │   vehicle_detection.py (CV)     │
                 │  Background subtraction (MOG2)  │
                 │  + contour detection + counting │
                 └─────────────┬──────────────────┘
                                │ vehicle counts per lane
                                ▼
                 ┌────────────────────────────────┐
                 │   traffic_simulator.py          │
                 │  Models queues, arrivals,        │
                 │  departures at a 4-way junction │
                 └─────────────┬──────────────────┘
                                │ state (queue lengths, current signal)
                                ▼
        ┌───────────────────────────────────────────────┐
        │              rl_agent.py (AI)                   │
        │   Q-Learning agent: picks which direction        │
        │   gets GREEN next, to minimise total waiting      │
        └─────────────┬───────────────────────────────────┘
                       │ action (N / E / S / W green)
                       ▼
              Traffic signal changes state
                       │
                       ▼
         ┌─────────────────────────────────────┐
         │ train_and_compare.py / dashboard.py    │
         │ Trains the agent, evaluates it against │
         │ a fixed-time baseline, plots results   │
         └─────────────────────────────────────┘
```

### Why this design (and not something more complex)?

| Choice | Reason |
|---|---|
| **Tabular Q-Learning**, not Deep Q-Network | State space is small after discretising queue lengths into buckets, so a plain Q-table converges in seconds on a laptop CPU — no GPU needed, and the learned policy is fully inspectable (you can literally print the Q-table in a viva). |
| **Background subtraction (MOG2)**, not YOLO | Needs no pretrained model download / internet access, runs in real time on CPU, and the concepts (foreground mask, contours, centroid counting) are standard undergraduate CV material. |
| **Discrete-event queue simulator**, not SUMO/full traffic simulator | Keeps focus on the AI decision-making logic, which is graded/demoed in a viva, rather than on installing and configuring third-party traffic simulators. |

---

## 3. Project Structure

```
smart_traffic_management/
├── traffic_simulator.py     # Intersection model + fixed-time baseline controller
├── rl_agent.py               # Q-Learning AI agent
├── vehicle_detection.py      # OpenCV vehicle counting (CV component)
├── generate_demo_video.py    # Makes a synthetic traffic video for offline demos
├── train_and_compare.py      # Main script: trains AI, evaluates vs baseline, plots
├── dashboard.py               # Live side-by-side animated comparison (GIF)
├── requirements.txt
├── outputs/                   # All generated results land here
│   ├── trained_q_table.pkl
│   ├── comparison_report.png
│   ├── live_dashboard.gif
│   └── annotated_demo.mp4
└── assets/
    └── demo_traffic.mp4       # Synthetic demo video (generated)
```

---

## 4. Setup & How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the AI agent and generate the comparison report
python train_and_compare.py
# -> prints a performance table and saves outputs/comparison_report.png

# 3. (Optional) Generate a synthetic demo video and test vehicle detection
python generate_demo_video.py
python vehicle_detection.py assets/demo_traffic.mp4 outputs/annotated_demo.mp4
# To use a REAL traffic video instead, just point it at your own file:
#   python vehicle_detection.py path/to/your_video.mp4 outputs/annotated.mp4

# 4. (Optional) Render the live side-by-side dashboard animation
python dashboard.py
# -> saves outputs/live_dashboard.gif
```

No internet connection or pretrained model downloads are required for any
step — everything runs fully offline.

---

## 5. How the AI Agent Works (Q-Learning)

- **State**: the queue length at each of the 4 approaches, discretised into
  5 buckets (empty / short / medium / long / very-long), plus which
  direction currently has the green light. E.g. `(2, 0, 3, 1, 0)`.
- **Action**: which direction (N/E/S/W) to make green for the next time-step.
- **Reward**: negative sum of squared queue lengths — this penalises
  *imbalance* (one very long queue) much more than the same vehicles spread
  evenly, pushing the agent to actively attend to whichever road is most
  congested rather than blindly cycling.
- **Learning rule** (standard Q-learning update):

  ```
  Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
  ```

- **Exploration**: epsilon-greedy, starting fully random (ε=1.0) and
  decaying to mostly-greedy (ε=0.03) over training so the agent tries
  enough actions early on to learn, then exploits what it has learned.

## 6. Results

On a deliberately realistic, congested traffic scenario (two busy arterial
roads, two quiet feeder roads — see `DEFAULT_ARRIVAL_RATES` in
`traffic_simulator.py`), evaluated over 30 unseen episodes with **identical
random traffic** fed to both controllers for a fair comparison:

| Metric | Fixed-Time | AI (RL) | Improvement |
|---|---|---|---|
| Avg. queue length (vehicles waiting) | ~59 | ~52 | **~12% lower** |
| Avg. peak queue length | ~82 | ~80 | lower |
| Avg. vehicles cleared / episode (throughput) | ~643 | ~705 | **higher** |

Run `python train_and_compare.py` yourself to reproduce these numbers (they
will vary slightly by run since training uses random exploration) and see
`outputs/comparison_report.png` for the full chart set: training curve,
queue-length box plots, peak-queue box plots, and throughput bars.

---

## 7. Extending This Project (ideas for going further)

- **Swap Q-Learning for a Deep Q-Network (DQN)** using PyTorch/TensorFlow to
  handle a continuous, richer state (exact queue counts, waiting times per
  vehicle, weather, time-of-day) instead of discretised buckets.
- **Swap MOG2 background subtraction for YOLOv8/YOLOv5** for more robust,
  classification-aware vehicle detection (cars vs. trucks vs. two-wheelers)
  — trade-off is needing a pretrained model and more compute.
- **Multi-intersection coordination**: extend to a small grid of connected
  intersections and use multi-agent RL so a "green wave" can be learned
  along a corridor.
- **Priority for emergency vehicles**: add a rule/override so an ambulance
  detected by the CV module always gets immediate green.
- **Real hardware demo**: connect to an Arduino/Raspberry Pi driving actual
  LEDs as a physical model intersection for the demo/viva.

---

## 8. Likely Viva Questions & Answers

**Q: Why Q-Learning and not a rule-based system (e.g. "give green to whichever
queue is longest")?**
A: A greedy rule-based approach is short-sighted — it can start switching to
the currently-longest queue every step, wasting time in the yellow/clearance
phase, and never learns to anticipate patterns (e.g. that one road is
reliably busier at particular times). Q-learning optimises for *cumulative*
long-term reward, so it learns to balance quick decisions against switching
costs.

**Q: How do you know the AI agent actually learned something and isn't just
random?**
A: The training curve (`outputs/comparison_report.png`, top-left) shows
total episode reward steadily increasing as training progresses, and we
evaluate with `explore=False` (i.e. ε=0 — no random actions at all) against
a fixed random seed shared with the baseline, so the comparison is
apples-to-apples.

**Q: Why compare against a fixed-time controller specifically?**
A: Fixed-time signals are the most common real-world baseline — most
current traffic signals still work this way — so it is the most meaningful,
practical benchmark for demonstrating real-world value.

**Q: What is the state space size, and how does it stay tractable?**
A: 5 queue-length buckets per direction × 4 directions × 4 possible current-green
values = 2000 possible states, comfortably small for a Q-table trained over a few
hundred episodes on a CPU in well under a minute.

**Q: Is this production-ready?**
A: No — it's a simplified proof-of-concept designed to demonstrate the core
AI concepts clearly. Section 7 lists concrete next steps toward a more
production-grade system.

---

## 9. Technologies Used

- **Python 3**
- **NumPy** — Q-table storage & numeric operations
- **OpenCV** — vehicle detection (background subtraction, contour analysis)
- **Matplotlib** — training curves, comparison charts, live animated dashboard
- **Pillow** — GIF export for the dashboard animation
