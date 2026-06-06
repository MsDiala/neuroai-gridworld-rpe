# A Simple Reward-Prediction-Error Q-Learning Agent in a Changing GridWorld

> *An educational NeuroAI-inspired project exploring adaptive learning in a changing environment.*

---

## Project Overview

This project implements a simple Q-learning agent that navigates a 5×5 GridWorld environment. The twist: halfway through training, the reward location changes — and the agent must adapt.

The experiment is designed as an **educational starting point** for exploring the conceptual bridge between reinforcement learning (RL), reward prediction error (RPE), and the study of adaptive behaviour in computational neuroscience.

It is intentionally simple, well-commented, and does not depend on any external RL libraries.

---

## Motivation

In reinforcement learning, an agent learns to take actions that maximise cumulative reward. A central concept is the **reward prediction error (RPE)**: the difference between the reward the agent expected and the reward it actually received.

> *"This project does not attempt to model dopaminergic circuits directly. Instead, it uses a simplified reinforcement learning setup to understand how reward prediction error can support adaptation when an environment changes."*

The project is inspired by the long-running dialogue between RL and neuroscience — particularly the observation that activity patterns in dopaminergic neurons bear a conceptual resemblance to temporal-difference error signals. We use this as a **computational analogy**, not as a claim about neurobiology.

---

## Research Question

> *How does a simple Q-learning agent adapt when the reward structure of its environment changes?*

---

## Why This Relates to NeuroAI

- **Reinforcement learning** is a computational framework for learning from rewards — widely used in both machine learning and computational neuroscience.
- **Reward prediction error** is often discussed in relation to dopamine-based learning. When outcomes are better than expected, dopamine activity tends to increase; when worse, it decreases. This resembles the TD error in Q-learning.
- **Continual learning** studies how systems adapt to new tasks or environments without catastrophically forgetting previous knowledge.
- This project provides a small, concrete computational demonstration of these ideas that can be run, modified, and extended.

---

## Project Structure

```
neuroai-gridworld-rpe/
│
├── README.md                        ← You are here
├── requirements.txt                 ← Python dependencies
├── main.py                          ← Run this to train and evaluate
│
├── gridworld.py                     ← The 5×5 grid environment
├── q_learning_agent.py              ← Q-learning agent with RPE
├── visualization.py                 ← Plotting functions
│
├── results/                         ← Plots and CSV log (generated on run)
│   ├── rewards.png
│   ├── steps.png
│   ├── moving_average.png
│   ├── rpe_magnitude.png
│   ├── policy_final.png
│   └── training_log.csv
│
└── notebooks/
    └── experiment_walkthrough.ipynb ← Interactive step-by-step notebook
```

### What each file does

| File | Purpose |
|------|---------|
| `gridworld.py` | Defines the environment. The agent moves on a 5×5 grid, receives -1 per step and +10 on reaching the goal. The goal can be moved mid-training. |
| `q_learning_agent.py` | Implements Q-learning. Maintains a Q-table, selects actions via epsilon-greedy, and updates using the RPE formula. |
| `visualization.py` | Functions for plotting rewards, steps, RPE, and the learned policy as a grid of arrows. |
| `main.py` | Orchestrates the experiment: trains the agent, changes the goal, saves results, prints an interpretation. |
| `notebooks/experiment_walkthrough.ipynb` | A step-by-step Jupyter notebook that re-runs the experiment interactively, with explanations at each stage. |

---

## Methods

### Environment (GridWorld)
- 5×5 grid, 25 states
- Agent starts at `(0, 0)` (top-left)
- **Phase 1 goal:** `(4, 4)` (bottom-right) — episodes 1–300
- **Phase 2 goal:** `(0, 4)` (top-right) — episodes 301–600
- Step reward: `−1` (encourages efficiency)
- Goal reward: `+10`
- Max steps per episode: 50

### Q-Learning
The agent learns a Q-table mapping (state, action) → expected future reward.

| Parameter | Value |
|-----------|-------|
| Learning rate α | 0.1 |
| Discount factor γ | 0.95 |
| Starting epsilon ε | 1.0 |
| Epsilon decay | 0.995 per episode |
| Minimum epsilon | 0.05 |

### Reward Prediction Error (RPE)

```
RPE = reward + γ * max(Q[next_state]) - Q[current_state, action]
Q[current_state, action] += α * RPE
```

This is the **temporal-difference error**: how different was the actual outcome from the predicted outcome? It is the core learning signal in Q-learning.

### Epsilon-Greedy Exploration
- With probability ε: take a random action (explore)
- With probability 1−ε: take the best known action (exploit)
- ε decreases over time, shifting the agent from exploration to exploitation

---

## Results

After running `main.py`, you should observe:

1. **Phase 1 (episodes 1–300):** Rewards gradually improve and steps decrease as the agent learns to navigate to `(4,4)`.
2. **At episode 301:** A sharp drop in performance. The agent's existing policy now leads it to the wrong location. RPE spikes.
3. **Phase 2 (episodes 301–600):** The agent gradually relearns, finding the new goal at `(0,4)`. Rewards recover, steps decrease again.

The red dashed line on all plots marks episode 300, where the environment changes.

---

## Limitations

This is an explicitly simplified, educational toy model:

- It does **not** simulate real neural circuits or biological dynamics
- It uses **no biological data**
- It does **not** represent dopamine, Drosophila, or any specific organism
- The Q-table has no notion of synapses, neurons, or spiking activity
- Epsilon-greedy exploration is not biologically plausible
- There is no memory mechanism — the agent cannot explicitly remember Phase 1
- Catastrophic forgetting is not addressed

This project is an **educational stepping stone** toward NeuroAI and computational neuroscience, not a scientific contribution.

---

## Future Work

Possible extensions for a more advanced project:

- **Compare algorithms:** SARSA vs Q-learning (on-policy vs off-policy)
- **Add obstacles:** Introduce walls that move between phases
- **Multiple goal changes:** Test robustness to repeated environment shifts
- **Memory mechanisms:** Episodic buffers, experience replay
- **Deep Q-Network (DQN):** Replace the Q-table with a neural network
- **Catastrophic forgetting:** Study how the agent loses Phase 1 knowledge during Phase 2
- **Biologically plausible learning rules:** Spike-timing dependent plasticity (STDP)
- **Spiking neural networks:** Explore neuromorphic computing frameworks
- **Actor-Critic methods:** A step toward more biologically grounded RL models

---

## How to Run

```bash
# 1. Clone or download the project
cd neuroai-gridworld-rpe

# 2. Create a virtual environment (recommended)
python -m venv .venv

# 3. Activate it
source .venv/bin/activate    # Mac / Linux
.venv\Scripts\activate       # Windows

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run the experiment
python main.py
```

Results will appear in the `results/` folder. You can also open the notebook:

```bash
pip install jupyter
jupyter notebook notebooks/experiment_walkthrough.ipynb
```

---

## Email Paragraph for PhD Supervisors

> To make my engagement with NeuroAI more concrete, I have started building small exploratory projects. One example is a simplified Q-learning GridWorld experiment where the reward location changes during training, requiring the agent to adapt. I used reward prediction error as the learning signal, which helped me understand the conceptual bridge between reinforcement learning, dopamine-inspired learning, and continual adaptation. I am aware that this is a toy model rather than a biologically complete simulation — it does not incorporate neural circuits, spiking dynamics, or experimental data — but I see it as an educational starting point for developing computational intuition in this space.

---

## Dependencies

```
numpy
matplotlib
pandas
```

All standard Python scientific computing packages. No external RL libraries required.

---

*Built as a personal learning project in preparation for PhD research in NeuroAI and Computational Neuroscience.*
