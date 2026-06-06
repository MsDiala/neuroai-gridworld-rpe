"""
app.py
------
Streamlit demo for the NeuroAI GridWorld project.
Deploy to Hugging Face Spaces for a live, shareable URL.

Features:
- Adjust training parameters with sliders
- Choose which agents to compare
- Run training and see results instantly
- Visualise catastrophic forgetting
- Policy heatmap viewer
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroAI GridWorld",
    page_icon="🧠",
    layout="wide",
)

# ── Inline agent/env code (self-contained for deployment) ─────────────────────
# We inline the core classes so the app is a single file — easier to deploy.

class GridWorld:
    def __init__(self, grid_size=5, start=(0,0), goal=(4,4), max_steps=50):
        self.grid_size = grid_size
        self.start = start
        self.goal = goal
        self.max_steps = max_steps
        self.agent_pos = list(start)
        self.current_step = 0
        self.action_map = {0:(-1,0), 1:(1,0), 2:(0,-1), 3:(0,1)}
        self.n_actions = 4

    def reset(self):
        self.agent_pos = list(self.start)
        self.current_step = 0
        return tuple(self.agent_pos)

    def set_goal(self, new_goal):
        self.goal = new_goal

    def get_state(self):
        return tuple(self.agent_pos)

    def step(self, action):
        self.current_step += 1
        dr, dc = self.action_map[action]
        nr, nc = self.agent_pos[0]+dr, self.agent_pos[1]+dc
        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
            self.agent_pos = [nr, nc]
        if tuple(self.agent_pos) == self.goal:
            return self.get_state(), 10.0, True
        done = self.current_step >= self.max_steps
        return self.get_state(), -1.0, done


class QLearningAgent:
    def __init__(self, grid_size=5, n_actions=4, lr=0.1, gamma=0.95,
                 epsilon=1.0, eps_decay=0.995, min_eps=0.05):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.lr = lr; self.gamma = gamma
        self.epsilon = epsilon; self.eps_decay = eps_decay; self.min_eps = min_eps
        self.q_table = np.zeros((grid_size, grid_size, n_actions))

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        r, c = state
        return np.argmax(self.q_table[r, c, :])

    def update(self, state, action, reward, next_state):
        r, c = state; nr, nc = next_state
        current_q = self.q_table[r, c, action]
        max_next = np.max(self.q_table[nr, nc, :])
        rpe = reward + self.gamma * max_next - current_q
        self.q_table[r, c, action] += self.lr * rpe
        return rpe

    def decay_epsilon(self):
        self.epsilon = max(self.min_eps, self.epsilon * self.eps_decay)

    def get_policy(self):
        return np.argmax(self.q_table, axis=2)


class SARSAAgent:
    def __init__(self, grid_size=5, n_actions=4, lr=0.1, gamma=0.95,
                 epsilon=1.0, eps_decay=0.995, min_eps=0.05):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.lr = lr; self.gamma = gamma
        self.epsilon = epsilon; self.eps_decay = eps_decay; self.min_eps = min_eps
        self.q_table = np.zeros((grid_size, grid_size, n_actions))

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        r, c = state
        return np.argmax(self.q_table[r, c, :])

    def update(self, state, action, reward, next_state, next_action):
        r, c = state; nr, nc = next_state
        current_q = self.q_table[r, c, action]
        next_q = self.q_table[nr, nc, next_action]
        rpe = reward + self.gamma * next_q - current_q
        self.q_table[r, c, action] += self.lr * rpe
        return rpe

    def decay_epsilon(self):
        self.epsilon = max(self.min_eps, self.epsilon * self.eps_decay)

    def get_policy(self):
        return np.argmax(self.q_table, axis=2)


class MushroomBodyAgent:
    def __init__(self, grid_size=5, n_actions=4, lr=0.1, gamma=0.95,
                 epsilon=1.0, eps_decay=0.995, min_eps=0.05, pred_lr=0.05):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.lr = lr; self.gamma = gamma; self.pred_lr = pred_lr
        self.epsilon = epsilon; self.eps_decay = eps_decay; self.min_eps = min_eps
        self.W_approach = np.zeros((grid_size, grid_size, n_actions))
        self.W_avoid = np.zeros((grid_size, grid_size, n_actions))
        self.reward_prediction = np.zeros((grid_size, grid_size))

    @property
    def q_table(self):
        return self.W_approach - self.W_avoid

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        r, c = state
        return np.argmax(self.q_table[r, c, :])

    def update(self, state, action, reward, next_state):
        r, c = state; nr, nc = next_state
        current_q = self.q_table[r, c, action]
        max_next = np.max(self.q_table[nr, nc, :])
        reward_surprise = reward - self.reward_prediction[r, c]
        rpe = reward_surprise + self.gamma * max_next - current_q
        if rpe > 0:
            self.W_approach[r, c, action] += self.lr * rpe
        else:
            self.W_avoid[r, c, action] -= self.lr * rpe
        self.reward_prediction[r, c] += self.pred_lr * reward_surprise
        return rpe

    def decay_epsilon(self):
        self.epsilon = max(self.min_eps, self.epsilon * self.eps_decay)

    def get_policy(self):
        return np.argmax(self.q_table, axis=2)


# ── Training function ─────────────────────────────────────────────────────────

def train_agent(agent_type, total_episodes, phase_switch, grid_size,
                lr, gamma, eps_decay, max_steps):
    """Train a single agent and return metrics."""
    env = GridWorld(grid_size=grid_size, start=(0,0),
                    goal=(4,4), max_steps=max_steps)

    kwargs = dict(grid_size=grid_size, n_actions=4, lr=lr, gamma=gamma,
                  epsilon=1.0, eps_decay=eps_decay, min_eps=0.05)

    if agent_type == "Q-Learning":
        agent = QLearningAgent(**kwargs)
    elif agent_type == "SARSA":
        agent = SARSAAgent(**kwargs)
    else:
        agent = MushroomBodyAgent(**kwargs)

    rewards, steps, rpe_vals = [], [], []
    snapshot = None
    phase1_steps = None

    for ep in range(1, total_episodes + 1):
        if ep == phase_switch + 1:
            snapshot = agent.q_table.copy()
            phase1_steps = float(np.mean(steps[-50:])) if len(steps) >= 50 else float(np.mean(steps))
            env.set_goal((0, 4))

        state = env.reset()
        total_r, ep_rpe = 0.0, []

        if agent_type == "SARSA":
            action = agent.choose_action(state)
            for _ in range(max_steps):
                next_state, reward, done = env.step(action)
                next_action = agent.choose_action(next_state)
                rpe = agent.update(state, action, reward, next_state, next_action)
                ep_rpe.append(abs(rpe))
                total_r += reward
                state = next_state
                action = next_action
                if done: break
        else:
            for _ in range(max_steps):
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                rpe = agent.update(state, action, reward, next_state)
                ep_rpe.append(abs(rpe))
                total_r += reward
                state = next_state
                if done: break

        agent.decay_epsilon()
        rewards.append(total_r)
        steps.append(env.current_step)
        rpe_vals.append(float(np.mean(ep_rpe)) if ep_rpe else 0.0)

    phase2_steps = float(np.mean(steps[-50:])) if len(steps) >= 50 else float(np.mean(steps))

    # Forgetting test
    env.set_goal((4, 4))
    agent.epsilon = 0.0
    forget_steps = []
    for _ in range(30):
        state = env.reset()
        for _ in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            state = next_state
            if done: break
        forget_steps.append(env.current_step)
    forgetting_steps = float(np.mean(forget_steps))

    # Q-drift
    if snapshot is not None:
        drift = float(np.mean(np.abs(agent.q_table - snapshot)))
    else:
        drift = 0.0

    return {
        "rewards": rewards,
        "steps": steps,
        "rpe": rpe_vals,
        "policy": agent.get_policy(),
        "phase1_steps": phase1_steps or max_steps,
        "phase2_steps": phase2_steps,
        "forgetting_steps": forgetting_steps,
        "drift": drift,
    }


# ── Plotting helpers ──────────────────────────────────────────────────────────

COLORS = {"Q-Learning": "#2196F3", "SARSA": "#FF9800", "Mushroom Body": "#4CAF50"}
ACTION_SYMBOLS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def moving_avg(data, w):
    if len(data) < w:
        return np.array(data)
    return np.convolve(data, np.ones(w)/w, mode='valid')


def plot_comparison(results_dict, phase_switch, window=20):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.patch.set_facecolor('#0f1117')
    for ax in [ax1, ax2]:
        ax.set_facecolor('#1a1d23')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    for name, res in results_dict.items():
        avg_r = moving_avg(res["rewards"], window)
        avg_s = moving_avg(res["steps"], window)
        x = np.arange(window - 1, len(res["rewards"]))
        if len(avg_r) == len(x):
            ax1.plot(x, avg_r, color=COLORS[name], linewidth=2,
                     label=name, alpha=0.9)
            ax2.plot(x, avg_s, color=COLORS[name], linewidth=2,
                     label=name, alpha=0.9)

    for ax in [ax1, ax2]:
        ax.axvline(x=phase_switch, color='#ff4444', linestyle='--',
                   linewidth=1.5, label='Goal changes')
        ax.legend(facecolor='#1a1d23', labelcolor='white', fontsize=8)
        ax.grid(True, alpha=0.2, color='#444')

    ax1.set_ylabel('Avg Reward', color='white')
    ax1.set_title(f'Moving Average Reward ({window}-ep window)', color='white')
    ax2.set_ylabel('Avg Steps', color='white')
    ax2.set_xlabel('Episode', color='white')
    ax2.set_title('Moving Average Steps to Goal', color='white')

    plt.tight_layout()
    return fig


def plot_forgetting_bars(results_dict):
    names = list(results_dict.keys())
    p1 = [results_dict[n]["phase1_steps"] for n in names]
    p2 = [results_dict[n]["phase2_steps"] for n in names]
    pf = [results_dict[n]["forgetting_steps"] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#1a1d23')

    ax.bar(x - width, p1, width, label='End Phase 1', color='#2196F3', alpha=0.85)
    ax.bar(x,         p2, width, label='End Phase 2', color='#FF9800', alpha=0.85)
    ax.bar(x + width, pf, width, label='After Phase 2\n(tested on Phase 1)', color='#f44336', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, color='white')
    ax.set_ylabel('Avg Steps (fewer = better)', color='white')
    ax.set_title('Catastrophic Forgetting Analysis\n'
                 'Red = how much Phase 1 was forgotten after Phase 2 training',
                 color='white')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1a1d23', labelcolor='white', fontsize=8)
    ax.grid(True, alpha=0.2, axis='y', color='#444')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    plt.tight_layout()
    return fig


def plot_policy(policy, goal, title):
    grid_size = policy.shape[0]
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#1a1d23')
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks(np.arange(grid_size + 1))
    ax.set_yticks(np.arange(grid_size + 1))
    ax.grid(True, color='#444', linewidth=0.8)
    ax.set_aspect('equal')
    ax.tick_params(colors='white')

    for row in range(grid_size):
        for col in range(grid_size):
            display_row = grid_size - 1 - row
            cx, cy = col + 0.5, display_row + 0.5
            if (row, col) == goal:
                ax.add_patch(mpatches.FancyBboxPatch(
                    (col, display_row), 1, 1,
                    boxstyle="square,pad=0",
                    facecolor='gold', edgecolor='#444'
                ))
                ax.text(cx, cy, "★", ha='center', va='center',
                        fontsize=16, color='black')
            else:
                ax.text(cx, cy, ACTION_SYMBOLS[policy[row, col]],
                        ha='center', va='center', fontsize=14, color='white')

    ax.set_title(title, color='white', fontsize=10)
    ax.set_xticklabels(range(grid_size + 1), color='white')
    ax.set_yticklabels(list(range(grid_size, -1, -1)), color='white')
    plt.tight_layout()
    return fig


def plot_rpe(results_dict, phase_switch):
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#1a1d23')

    for name, res in results_dict.items():
        avg = moving_avg(res["rpe"], 20)
        x = np.arange(19, len(res["rpe"]))
        if len(avg) == len(x):
            ax.plot(x, avg, color=COLORS[name], linewidth=1.5,
                    label=name, alpha=0.9)

    ax.axvline(x=phase_switch, color='#ff4444', linestyle='--',
               linewidth=1.5, label='Goal changes')
    ax.set_xlabel('Episode', color='white')
    ax.set_ylabel('Mean |RPE|', color='white')
    ax.set_title('Reward Prediction Error Magnitude', color='white')
    ax.tick_params(colors='white')
    ax.legend(facecolor='#1a1d23', labelcolor='white', fontsize=8)
    ax.grid(True, alpha=0.2, color='#444')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    plt.tight_layout()
    return fig


# ── UI ────────────────────────────────────────────────────────────────────────

st.markdown("""
<h1 style='text-align:center; color:#4fc3f7;'>🧠 NeuroAI GridWorld</h1>
<p style='text-align:center; color:#aaa; font-size:16px;'>
A simplified Q-learning experiment inspired by reward prediction error and continual learning.<br>
Based on concepts from <b>Bennett, Philippides & Nowotny (2021)</b> — Nature Communications.
</p>
<hr style='border-color:#333'>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Parameters")

    total_episodes = st.slider("Total Episodes", 200, 1000, 600, step=100)
    phase_switch = st.slider("Phase switch (episode)", 100, total_episodes - 100,
                              total_episodes // 2, step=50)
    lr = st.slider("Learning Rate (α)", 0.01, 0.5, 0.1, step=0.01)
    gamma = st.slider("Discount Factor (γ)", 0.5, 0.99, 0.95, step=0.01)
    eps_decay = st.slider("Epsilon Decay", 0.990, 0.999, 0.995, step=0.001,
                           format="%.3f")
    max_steps = st.slider("Max Steps per Episode", 20, 100, 50, step=10)

    st.markdown("---")
    st.markdown("## 🤖 Agents to Compare")
    run_ql = st.checkbox("Q-Learning", value=True)
    run_sa = st.checkbox("SARSA", value=True)
    run_mb = st.checkbox("Mushroom Body", value=True)

    st.markdown("---")
    st.markdown("""
**What is this?**

Three agents learn to navigate a 5×5 grid.
At episode **{}**, the goal moves — forcing adaptation.

The **Mushroom Body** agent is loosely inspired by the
Drosophila mushroom body circuit from James Bennett's
2021 Nature Communications paper.
""".format(phase_switch))

# ── Run button ────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    run = st.button("▶ Run Training", type="primary", use_container_width=True)

if not (run_ql or run_sa or run_mb):
    st.warning("Please select at least one agent.")
    st.stop()

if run:
    results = {}
    selected = []
    if run_ql: selected.append("Q-Learning")
    if run_sa: selected.append("SARSA")
    if run_mb: selected.append("Mushroom Body")

    progress = st.progress(0)
    status = st.empty()

    for i, name in enumerate(selected):
        status.markdown(f"**Training {name}...** ({i+1}/{len(selected)})")
        results[name] = train_agent(
            name, total_episodes, phase_switch,
            grid_size=5, lr=lr, gamma=gamma,
            eps_decay=eps_decay, max_steps=max_steps
        )
        progress.progress((i + 1) / len(selected))

    status.markdown("✅ **Training complete!**")
    st.session_state["results"] = results
    st.session_state["phase_switch"] = phase_switch

# ── Results ───────────────────────────────────────────────────────────────────
if "results" in st.session_state:
    results = st.session_state["results"]
    phase_switch = st.session_state["phase_switch"]

    st.markdown("---")

    # ── Tab layout ────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Learning Curves",
        "🧠 RPE Signal",
        "💥 Catastrophic Forgetting",
        "🗺️ Learned Policies",
    ])

    with tab1:
        st.markdown("### Learning Curves — All Agents")
        st.markdown(
            "The red dashed line marks when the goal location changes. "
            "Watch how each agent's reward drops then recovers."
        )
        st.pyplot(plot_comparison(results, phase_switch), use_container_width=True)

        # Summary metrics
        st.markdown("### End-of-Training Summary")
        metric_cols = st.columns(len(results))
        for col, (name, res) in zip(metric_cols, results.items()):
            with col:
                final_avg_r = np.mean(res["rewards"][-50:])
                final_avg_s = np.mean(res["steps"][-50:])
                st.metric(f"{name}", f"{final_avg_r:.1f} reward",
                          delta=f"{final_avg_s:.0f} steps avg")

    with tab2:
        st.markdown("### Reward Prediction Error (RPE)")
        st.markdown("""
        **RPE = reward + γ × max(Q[next state]) − Q[current state, action]**

        Large RPE = the agent is surprised. Notice the spike at episode {} 
        when the goal moves — all agents are suddenly wrong about where 
        the reward is. RPE falling back down = the agent's predictions 
        are getting accurate again.
        """.format(phase_switch))
        st.pyplot(plot_rpe(results, phase_switch), use_container_width=True)

        # Q-drift table
        st.markdown("### Q-Value Drift (Phase 1 → Phase 2)")
        st.markdown(
            "How much did each agent's Q-table change during Phase 2? "
            "Large drift = Phase 1 knowledge heavily overwritten."
        )
        drift_data = {
            "Agent": list(results.keys()),
            "Q-Value Drift": [f"{res['drift']:.4f}" for res in results.values()],
            "Interpretation": [
                "High drift = aggressive overwriting" if res['drift'] > 1.0
                else "Moderate drift" if res['drift'] > 0.3
                else "Low drift = conservative updating"
                for res in results.values()
            ]
        }
        st.dataframe(pd.DataFrame(drift_data), use_container_width=True,
                     hide_index=True)

    with tab3:
        st.markdown("### Catastrophic Forgetting")
        st.markdown("""
        After Phase 2 training, each agent was tested on the **Phase 1 task** 
        (goal back at (4,4)) with no exploration (pure exploitation).

        **High steps on Phase 1 = severe forgetting.**  
        This is the core challenge in continual learning: biological brains 
        handle this far better than current AI agents. Understanding why 
        is exactly what research in this space aims to address.
        """)
        st.pyplot(plot_forgetting_bars(results), use_container_width=True)

        # Forgetting table
        forget_data = {
            "Agent": list(results.keys()),
            "Phase 1 steps (end of Phase 1)": [f"{res['phase1_steps']:.1f}" for res in results.values()],
            "Phase 2 steps (end of Phase 2)": [f"{res['phase2_steps']:.1f}" for res in results.values()],
            "Phase 1 steps AFTER Phase 2": [f"{res['forgetting_steps']:.1f}" for res in results.values()],
        }
        st.dataframe(pd.DataFrame(forget_data), use_container_width=True,
                     hide_index=True)

    with tab4:
        st.markdown("### Learned Policies")
        st.markdown(
            "Each arrow shows the direction the agent would move from that cell. "
            "★ = goal position (Phase 2 goal at top-right)."
        )
        policy_cols = st.columns(len(results))
        for col, (name, res) in zip(policy_cols, results.items()):
            with col:
                st.pyplot(
                    plot_policy(res["policy"], goal=(0, 4), title=name),
                    use_container_width=True
                )

    # ── About section ─────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📖 About this project"):
        st.markdown("""
        ### NeuroAI GridWorld — Educational Demo

        This project explores how reinforcement learning agents adapt when their 
        environment changes, using **reward prediction error (RPE)** as the 
        core learning signal.

        **Three agents compared:**
        - **Q-Learning** — standard off-policy RL (uses best possible next action)
        - **SARSA** — on-policy RL (uses actual next action, including exploration)
        - **Mushroom Body** — loosely inspired by Bennett, Philippides & Nowotny 
          (2021, *Nature Communications*): separate approach/avoid pathways and 
          a feedback-based reward prediction

        **Key concept — RPE:**
        ```
        RPE = reward + γ × max(Q[next state]) − Q[current state, action]
        ```
        This "surprise signal" drives learning. It is conceptually related to 
        how dopaminergic neurons are studied in neuroscience — though this is 
        a simplified computational model, not a biological simulation.

        **Limitations:**  
        This is a toy model. It does not simulate neural circuits, spiking 
        dynamics, or real biological data. It is an educational starting point 
        for thinking computationally about reward, adaptation, and continual learning.

        **Reference:**  
        Bennett, J.E.M., Philippides, A., Nowotny, T. (2021). Learning with 
        reinforcement prediction errors in a model of the Drosophila mushroom body. 
        *Nature Communications*, 12, 2569.
        """)
