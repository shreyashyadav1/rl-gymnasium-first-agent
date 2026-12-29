"""Build first_rl_agent.ipynb from the cells below.

Run:  .venv/bin/python build_notebook.py
Then: .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
          first_rl_agent.ipynb
"""
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


# ---------------------------------------------------------------- title
md(r"""
# My first reinforcement-learning agent with Gymnasium

**Reinforcement Learning assignment · Shreyash Yadav**

This notebook follows Gymnasium's [Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/)
guide and its next page, [Training an Agent](https://gymnasium.farama.org/introduction/train_agent/),
and then takes the agent two steps further.

1. **Gymnasium basics.** Make an environment, inspect its spaces and run the agent–environment loop with a random agent on `CartPole-v1`.
2. **First RL agent.** Build a tabular Q-learning agent, train it on `Blackjack-v1` for 100,000 hands and test it.
3. **How good is it?** Compare it with a random player, a fixed rule and the best possible policy, which can be computed exactly for this game.
4. **Same agent, new task.** Reuse the agent on `CartPole-v1` by turning its continuous state into bins.

**Results at a glance** (on test episodes that were never used for training)

| Task | Random agent | Q-learning agent | Optimal policy |
|---|--:|--:|--:|
| Blackjack-v1: average reward per hand | −0.398 | −0.056 (exact value −0.0529) | −0.0466 (exact) |
| Blackjack-v1: hands won | 28.0% | 42.5% | 42.7% |
| CartPole-v1: steps balanced (limit 500) | 22.8 | 500 in all 100 episodes | 500 |

Everything is seeded, so a re-run gives the same numbers. The whole notebook runs in under five
minutes on a laptop CPU.
""")

code(r"""
# If needed:  pip install "gymnasium[classic-control]" numpy matplotlib
import os

# pygame only draws the CartPole frames; this hides its start-up banner
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import time
from collections import defaultdict
from functools import lru_cache

import gymnasium as gym
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SEED = 42
NOTEBOOK_START = time.perf_counter()
print(f"gymnasium {gym.__version__}, numpy {np.__version__}")

# Chart style: thin lines, a light solid grid, colour only where it means
# something. Blue is the learning agent, orange the random baseline.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, NEUTRAL = "#191919", "#666666", "#e4e4e4"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white",
    "axes.facecolor": "white", "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "grid.linestyle": "-", "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 9,
})
""")

# ---------------------------------------------------------------- part 1
md(r"""
## 1. Gymnasium basics on CartPole

Gymnasium puts every task behind the same small API. `gym.make()` builds an environment,
`reset()` starts an episode and returns the first observation, and `step(action)` returns
`(observation, reward, terminated, truncated, info)`.

In **CartPole-v1** the agent pushes a cart left or right to keep a pole upright, and it earns +1 for
every step the pole stays up. The episode is **terminated** when the pole tips past 12° or the cart
leaves the track. It is **truncated** by the time limit at 500 steps.
""")

code(r"""
env = gym.make("CartPole-v1")
print("Action space:     ", env.action_space)  # 0 = push left, 1 = push right
print("Observation space:", env.observation_space)
# observation = [cart position, cart velocity, pole angle (rad),
#                pole angular velocity]
print("Time limit:       ", env.spec.max_episode_steps, "steps")
print("Wrappers that make() adds:")
print("  ", env)
""")

md(r"""
### The agent–environment loop

This is the guide's first program, minus the pop-up window: reset once, then act and step until
the episode is terminated or truncated. The "agent" just samples a random action.
""")

code(r"""
observation, info = env.reset(seed=SEED)
env.action_space.seed(SEED)
print("Starting observation:", np.round(observation, 4))

episode_over, total_reward = False, 0.0
while not episode_over:
    action = env.action_space.sample()  # a random agent: no learning yet
    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    episode_over = terminated or truncated

print(f"Episode over after {total_reward:.0f} steps:",
      f"terminated={terminated}, truncated={truncated}")
env.close()
""")

md(r"""
### A random baseline

A single episode is noisy. The helper below plays many episodes with any fixed policy (no
learning) and returns the total reward of each one. Every test in this notebook uses it. The
random agent's average is the bar that a learning agent has to clear.
""")

code(r"""
def run_episodes(env, policy, n_episodes, seed):
    # Play n_episodes with a fixed policy (no learning) and return the
    # total reward of each one. The env is seeded once; later resets
    # continue the same random stream.
    returns = np.empty(n_episodes)
    obs, info = env.reset(seed=seed)
    for i in range(n_episodes):
        if i > 0:
            obs, info = env.reset()
        done, total = False, 0.0
        while not done:
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        returns[i] = total
    return returns


def make_random_policy(n_actions, seed):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(n_actions))


# The same 100 starting states are used for every CartPole test
CP_TEST_SEED = 1_000
random_policy = make_random_policy(2, SEED)
cp_random = run_episodes(gym.make("CartPole-v1"), random_policy, 100,
                         CP_TEST_SEED)
print(f"Random agent over 100 episodes: {cp_random.mean():.1f} steps on "
      f"average (min {cp_random.min():.0f}, max {cp_random.max():.0f}) "
      "out of a possible 500")
""")

# ---------------------------------------------------------------- part 2
md(r"""
## 2. First RL agent: tabular Q-learning on Blackjack

This part follows the guide's *Training an Agent* page. In **Blackjack-v1** the observation is
`(player's total, dealer's showing card, usable ace)`. The actions are 0 = stick and 1 = hit, and
the reward comes at the end of the hand: +1 for a win, 0 for a draw, −1 for a loss. Cards come
from an infinite deck and the dealer draws until reaching 17 or more. With `sab=False` and the
default `natural=False`, a natural blackjack pays the same +1 as any other win.
""")

code(r"""
bj_env = gym.make("Blackjack-v1", sab=False)
print("Action space:     ", bj_env.action_space)  # 0 = stick, 1 = hit
print("Observation space:", bj_env.observation_space)

obs, info = bj_env.reset(seed=SEED)
bj_env.action_space.seed(SEED)
print(f"\nDeal: player total {obs[0]}, dealer shows {obs[1]}, "
      f"usable ace {bool(obs[2])}")
done = False
while not done:
    action = bj_env.action_space.sample()  # random play, to show one hand
    obs, reward, terminated, truncated, info = bj_env.step(action)
    move = "hit  " if action else "stick"
    print(f"  {move} -> player total {obs[0]}, reward {reward:+.0f}, "
          f"terminated={terminated}")
    done = terminated or truncated
""")

md(r"""
### The agent

The agent keeps a **Q-table**: for every state it has seen, an estimate of the total future reward
of each action. It chooses actions **ε-greedily**. With probability ε it explores with a random
action; otherwise it exploits the action with the highest Q-value. After every step it applies the
Q-learning update

&emsp;`Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]`

The bracket is the **temporal-difference (TD) error**: the gap between the old estimate and what
just happened (the reward plus the discounted value of the best next action). A *terminated*
episode has no next state, so its future term is 0. A *truncated* episode was only cut by the time
limit, so the update keeps the future term.

The class follows the guide's `BlackjackAgent` with two changes. It takes the number of actions
instead of an environment, so the same class can learn CartPole in part 4. It also has its own
seeded random generator, so every run can be reproduced.
""")

code(r"""
class QLearningAgent:
    # Tabular Q-learning with an epsilon-greedy policy.

    def __init__(self, n_actions, learning_rate, initial_epsilon,
                 epsilon_decay, final_epsilon, discount_factor=0.95,
                 seed=None):
        self.n_actions = n_actions
        # Q-table: state -> one value per action. A state seen for the
        # first time starts at all zeros.
        self.q_values = defaultdict(lambda: np.zeros(n_actions))
        self.lr = learning_rate  # alpha: how far each update moves
        self.discount_factor = discount_factor  # gamma: weight of future
        self.epsilon = initial_epsilon  # chance of a random action
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.rng = np.random.default_rng(seed)
        self.training_error = []  # TD error of every update, for plots

    def greedy_action(self, state):
        # Best known action; an unseen state (or a tie) gives action 0.
        q = self.q_values.get(state)
        return 0 if q is None else int(np.argmax(q))

    def get_action(self, state):
        # Epsilon-greedy: explore with probability epsilon, else exploit.
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state)

    def update(self, state, action, reward, terminated, next_state):
        # Move Q(s, a) toward the target r + gamma * max_a' Q(s', a').
        # A terminated episode has no future, so its future value is 0.
        if terminated:
            future_q = 0.0
        else:
            future_q = np.max(self.q_values[next_state])
        target = reward + self.discount_factor * future_q
        td_error = target - self.q_values[state][action]
        self.q_values[state][action] += self.lr * td_error
        self.training_error.append(td_error)

    def decay_epsilon(self):
        # Explore a little less after every episode, down to final_epsilon.
        self.epsilon = max(self.final_epsilon,
                           self.epsilon - self.epsilon_decay)


def train(agent, env, n_episodes, seed, to_state=lambda obs: obs,
          lr_schedule=None):
    # The agent-environment loop, with a learning update after every step.
    obs, info = env.reset(seed=seed)
    for episode in range(n_episodes):
        if episode > 0:
            obs, info = env.reset()
        if lr_schedule is not None:
            agent.lr = lr_schedule(episode)
        state, done = to_state(obs), False
        while not done:
            action = agent.get_action(state)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = to_state(obs)
            # Only `terminated` cuts off the future; `truncated` does not.
            agent.update(state, action, reward, terminated, next_state)
            state, done = next_state, terminated or truncated
        agent.decay_epsilon()
    return agent
""")

md(r"""
### Training

The hyperparameters are the guide's: learning rate α = 0.01, discount γ = 0.95 and 100,000 hands.
ε falls in a straight line from 1.0 to 0.1 over the first 50,000 hands and then stays at 0.1. The
`RecordEpisodeStatistics` wrapper records each hand's reward and length for the plots.
""")

code(r"""
N_HANDS = 100_000


def make_blackjack_agent(seed):
    # The guide's hyperparameters: alpha 0.01, gamma 0.95, and epsilon
    # from 1.0 down to 0.1 over the first half of training.
    return QLearningAgent(n_actions=2, learning_rate=0.01,
                          initial_epsilon=1.0,
                          epsilon_decay=1.0 / (N_HANDS / 2),
                          final_epsilon=0.1, discount_factor=0.95,
                          seed=seed)


bj_agent = make_blackjack_agent(SEED)
bj_train_env = gym.wrappers.RecordEpisodeStatistics(
    gym.make("Blackjack-v1", sab=False), buffer_length=N_HANDS)

start = time.perf_counter()
train(bj_agent, bj_train_env, N_HANDS, seed=SEED)
print(f"Trained on {N_HANDS:,} hands "
      f"({len(bj_agent.training_error):,} updates) in "
      f"{time.perf_counter() - start:.1f} s. "
      f"The Q-table has {len(bj_agent.q_values)} states.")
""")

code(r"""
def moving_average(values, window):
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, "valid")


def thousands(ax):
    ax.xaxis.set_major_formatter(
        lambda v, _: f"{v / 1000:.0f}k" if v else "0")


WINDOW = 2_000
returns = np.array(bj_train_env.return_queue)
lengths = np.array(bj_train_env.length_queue)
td_errors = np.array(bj_agent.training_error)
hands = np.arange(WINDOW, N_HANDS + 1)
updates = np.arange(WINDOW, len(td_errors) + 1)
per_hand = f"Mean of last {WINDOW:,} hands"

fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
axes[0].plot(hands, moving_average(returns, WINDOW), color=BLUE)
axes[0].set(title="Reward per hand", ylabel=per_hand, xlabel="Hand")
axes[1].plot(hands, moving_average(lengths, WINDOW), color=BLUE)
axes[1].set(title="Actions per hand", ylabel=per_hand, xlabel="Hand")
axes[2].plot(updates, moving_average(td_errors, WINDOW), color=BLUE)
axes[2].axhline(0, color=AXIS, lw=0.8)
axes[2].set(title="TD error", ylabel=f"Mean of last {WINDOW:,} updates",
            xlabel="Update (step)")
for ax in axes[:2]:
    ax.axvline(N_HANDS / 2, color=INK_2, lw=0.8)
    ax.annotate("ε reaches 0.1", xy=(N_HANDS / 2, 1),
                xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", fontsize=8.5,
                color=INK_2)
for ax in axes:
    thousands(ax)
fig.tight_layout()
plt.show()
""")

md(r"""
**Reading the curves**

- *Reward per hand* rises from about −0.40 (random play at ε = 1) to about −0.10 by the time ε
  reaches 0.1, then levels off. It stays below the test score in the next cell because one action
  in ten is still random during training.
- *Actions per hand* rises from about 1.4 to about 1.5. The agent stops sticking at random on low
  totals and learns to hit them.
- *TD error* starts strongly negative. Every Q-value starts at 0 but most hands are lost, so the
  targets come in below the estimates. Once the estimates catch up, after about 45,000 updates,
  the average error stays near 0. What is left is the luck of the cards.
""")

md(r"""
### Testing the trained agent

For the test the agent stops exploring and stops learning: it always plays its greedy action
(ε = 0). The guide tests on 1,000 hands, but on 1,000 hands the 95% confidence interval of the
average reward is about ±0.06, wider than the gaps between the policies compared below.
100,000 new hands narrow it to about ±0.006.
""")

code(r"""
N_TEST = 100_000
BJ_TEST_SEED = 2_024  # new hands, not the ones used for training
bj_test_env = gym.make("Blackjack-v1", sab=False)


def blackjack_report(rewards):
    ci = 1.96 * rewards.std(ddof=1) / np.sqrt(len(rewards))
    return dict(win=np.mean(rewards > 0), draw=np.mean(rewards == 0),
                loss=np.mean(rewards < 0), avg=rewards.mean(), ci=ci)


rewards = run_episodes(bj_test_env, bj_agent.greedy_action, N_TEST,
                       BJ_TEST_SEED)
test = blackjack_report(rewards)
print(f"Greedy agent over {N_TEST:,} new hands: win {test['win']:.1%}, "
      f"draw {test['draw']:.1%}, loss {test['loss']:.1%}; average reward "
      f"{test['avg']:+.3f} ± {test['ci']:.3f} (95% CI)")
""")

# ---------------------------------------------------------------- part 3
md(r"""
## 3. How good is it?

A win rate of 42.5% sounds poor until it is compared with something. Here the comparison can
be exact. `Blackjack-v1` deals from an infinite deck, so every transition probability is known:
each of A to 9 has probability 1/13 and a ten-valued card 4/13. That makes the game a small MDP
with a known model. Its **Bellman optimality equation**,
`V(s) = max( Q(s, stick), Q(s, hit) )`, can be solved by backward induction, because a hand's
total only goes up when the player hits.

This is dynamic programming. It needs the model, while the Q-learning agent learned from sampled
hands alone. The same solver can also give the *exact* expected reward of any fixed policy,
including the learned one, with no sampling noise.
""")

code(r"""
# Infinite deck: A (=1) to 9 each 1/13; ten-valued cards (10, J, Q, K) 4/13
CARD_PROBS = {card: (4 if card == 10 else 1) / 13 for card in range(1, 11)}


def hand_total(raw_sum, has_ace):
    # Count one ace as 11 when that does not bust the hand ("usable ace").
    return raw_sum + 10 if has_ace and raw_sum + 10 <= 21 else raw_sum


@lru_cache(maxsize=None)
def dealer_final(raw_sum, has_ace):
    # Probability of each final dealer total (0 = bust). The dealer
    # draws until the total is 17 or more.
    total = hand_total(raw_sum, has_ace)
    if total > 21:
        return {0: 1.0}
    if total >= 17:
        return {total: 1.0}
    dist = defaultdict(float)
    for card, p in CARD_PROBS.items():
        nxt = dealer_final(raw_sum + card, has_ace or card == 1)
        for final, q in nxt.items():
            dist[final] += p * q
    return dict(dist)


@lru_cache(maxsize=None)
def dealer_given_upcard(upcard):
    # Final-total distribution when the dealer shows `upcard` and the
    # hidden card is still unknown.
    dist = defaultdict(float)
    for hidden, p in CARD_PROBS.items():
        nxt = dealer_final(upcard + hidden, upcard == 1 or hidden == 1)
        for final, q in nxt.items():
            dist[final] += p * q
    return dict(dist)


def solve(hit_probability=None):
    # Exact values by backward induction over the Blackjack MDP.
    # - hit_probability=None solves the Bellman optimality equation
    #   (the best action in every state).
    # - Otherwise it evaluates the policy that hits in state obs with
    #   probability hit_probability(obs).
    # Returns (expected reward of a new hand, values), where
    # values(raw_sum, has_ace, upcard) -> (V, Q_stick, Q_hit).
    @lru_cache(maxsize=None)
    def values(raw_sum, has_ace, upcard):
        total = hand_total(raw_sum, has_ace)
        dealer = dealer_given_upcard(upcard)
        q_stick = sum(p * ((total > final) - (total < final))
                      for final, p in dealer.items())
        q_hit = 0.0
        for card, p in CARD_PROBS.items():
            new_sum, new_ace = raw_sum + card, has_ace or card == 1
            if hand_total(new_sum, new_ace) > 21:
                q_hit += p * -1.0  # bust
            else:
                q_hit += p * values(new_sum, new_ace, upcard)[0]
        if hit_probability is None:
            v = max(q_stick, q_hit)
        else:
            usable = int(has_ace and raw_sum + 10 <= 21)
            p_hit = hit_probability((total, upcard, usable))
            v = (1 - p_hit) * q_stick + p_hit * q_hit
        return v, q_stick, q_hit

    expected = 0.0
    for a in CARD_PROBS:  # player's first card
        for b in CARD_PROBS:  # player's second card
            for up in CARD_PROBS:  # dealer's showing card
                p = CARD_PROBS[a] * CARD_PROBS[b] * CARD_PROBS[up]
                expected += p * values(a + b, a == 1 or b == 1, up)[0]
    return expected, values


optimal_value, optimal_values = solve()


def optimal_policy(obs):
    total, upcard, usable = obs
    raw_sum = total - 10 if usable else total
    _, q_stick, q_hit = optimal_values(raw_sum, bool(usable), upcard)
    return int(q_hit > q_stick)


print(f"Best possible expected reward per hand: {optimal_value:+.4f}")
""")

code(r"""
# name: (policy to play with, probability of hitting for the solver)
contenders = {
    "Random": (make_random_policy(2, SEED), lambda obs: 0.5),
    "Fixed rule: hit below 17": (lambda obs: int(obs[0] < 17),
                                 lambda obs: float(obs[0] < 17)),
    "Q-learning agent": (bj_agent.greedy_action,
                         lambda obs: float(bj_agent.greedy_action(obs))),
    "Optimal policy (DP)": (optimal_policy,
                            lambda obs: float(optimal_policy(obs))),
}
bj_results, rows = {}, []
for name, (policy, hit_probability) in contenders.items():
    rewards = run_episodes(bj_test_env, policy, N_TEST, BJ_TEST_SEED)
    r = blackjack_report(rewards)
    r["exact"] = solve(hit_probability)[0]
    bj_results[name] = r
    rows.append(f"| {name} | {r['win']:.1%} | {r['draw']:.1%} "
                f"| {r['loss']:.1%} | {r['avg']:+.3f} ± {r['ci']:.3f} "
                f"| {r['exact']:+.4f} |")

header = ("| Policy | Win | Draw | Loss "
          f"| Average reward, {N_TEST:,} test hands (95% CI) "
          "| Exact expected reward |\n|---|--:|--:|--:|--:|--:|\n")
display(Markdown(header + "\n".join(rows)))
""")

md(r"""
**What the table shows**

- For every policy the simulated average agrees with the exact value within its confidence
  interval. That checks the solver against the real environment.
- Random play loses 0.40 per hand and the dealer's own rule (hit below 17) loses 0.079. The
  Q-learning agent loses 0.053 and the optimal policy 0.047. Learning only from experience, the
  agent closes about 98% of the gap between random and perfect play.
- Even perfect play loses about 4.7% of the stake per hand, because this version has no doubling,
  no splitting and no 3:2 payout for a natural. A 42.5% win rate is therefore close to the ceiling.
  It also falls in the guide's "good performance" range of 42–45%.
""")

md(r"""
### What did the agent learn?

The maps show the learned greedy action for every decision that matters (totals 12 to 21; below
12 a hit can never bust). A cross marks a state where the learned action differs from the optimal
one.
""")

code(r"""
TOTALS, UPCARDS = range(12, 22), range(1, 11)


def policy_grid(policy, usable):
    return np.array([[policy((t, up, usable)) for up in UPCARDS]
                     for t in TOTALS])


fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, usable in zip(axes, (0, 1)):
    learned = policy_grid(bj_agent.greedy_action, usable)
    differs = learned != policy_grid(optimal_policy, usable)
    ax.imshow(learned, cmap=ListedColormap([NEUTRAL, BLUE]), vmin=0,
              vmax=1, origin="lower", extent=(0.5, 10.5, 11.5, 21.5),
              aspect="auto")
    ys, xs = np.nonzero(differs)
    ax.scatter(xs + 1, ys + 12, marker="x", s=42, color=INK,
               linewidths=1.6,
               path_effects=[pe.withStroke(linewidth=3.5,
                                           foreground="white")])
    ax.set_xticks(list(UPCARDS), ["A"] + [str(c) for c in range(2, 11)])
    ax.set_yticks(list(TOTALS))
    # A 2 px white gap between cells
    ax.set_xticks(np.arange(0.5, 11), minor=True)
    ax.set_yticks(np.arange(11.5, 22), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    kind = "Usable ace" if usable else "No usable ace"
    ax.set(title=f"{kind}: {differs.sum()} of 100 differ",
           xlabel="Dealer's showing card", ylabel="Player's total")

legend = [Patch(color=BLUE, label="Hit"),
          Patch(color=NEUTRAL, label="Stick"),
          Line2D([], [], marker="x", ls="", color=INK, markersize=7,
                 mew=1.6, label="Differs from the optimal policy")]
fig.legend(handles=legend, loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
plt.show()


def value_gap(obs):
    # |Q*(s, hit) - Q*(s, stick)|: how much the choice matters in state s
    total, upcard, usable = obs
    raw_sum = total - 10 if usable else total
    _, q_stick, q_hit = optimal_values(raw_sum, bool(usable), upcard)
    return abs(q_hit - q_stick)


shown = [(t, up, u) for u in (0, 1) for t in TOTALS for up in UPCARDS]
wrong = [s for s in shown
         if bj_agent.greedy_action(s) != optimal_policy(s)]
gap_all = np.median([value_gap(s) for s in shown])
gap_wrong = np.median([value_gap(s) for s in wrong])
print(f"Agrees with the optimal action in {len(shown) - len(wrong)} "
      f"of {len(shown)} states shown.")
print(f"Median value gap between hit and stick: {gap_all:.2f} over all "
      f"{len(shown)} states, {gap_wrong:.2f} over the {len(wrong)} the "
      f"agent gets wrong (largest {max(map(value_gap, wrong)):.2f}).")
low = [(t, up, 0) for t in range(4, 12) for up in UPCARDS]
sticks = [s for s in low if bj_agent.greedy_action(s) == 0]
print(f"Totals 4-11: the agent hits in {len(low) - len(sticks)} of "
      f"{len(low)} states (the optimal policy hits in all). "
      f"It sticks on: {sticks}")
""")

md(r"""
**Reading the maps.** The learned policy has the shape of the textbook strategy for this game. It
sticks on a hard 17 or more. On a hard 13 to 16 it mostly sticks against a weak dealer card (2 to
6) and hits against 7 to ace. With a usable ace it keeps hitting up to a soft 17, since an ace
counted as 11 cannot make the hand bust.

The 15 differences are mostly close calls. Across all 200 states, the median gap between the true
values of hitting and sticking is 0.32; at the 15 the agent gets wrong it is 0.06. The one clear
mistake is sticking on a soft 13 against a 9 (gap 0.51). Hands with a usable ace are uncommon
(about 15% of deals contain an ace), so those states get fewer updates. Below 12 the agent sticks
in two rare states where a hit can never bust: a total of 4 against a 3 and a 7 against an 8. A
total of 4 needs a pair of 2s.
""")

md(r"""
### Was this seed lucky?

One training run could be a fluke, so the cell below trains five more agents with seeds 0 to 4
and scores each learned policy exactly with the solver.
""")

code(r"""
seed_scores = []
for seed in range(5):
    agent = make_blackjack_agent(seed)
    train(agent, gym.make("Blackjack-v1", sab=False), N_HANDS, seed=seed)
    exact, _ = solve(lambda obs: float(agent.greedy_action(obs)))
    seed_scores.append(exact)

ours = bj_results["Q-learning agent"]["exact"]
print("Exact expected reward of the policy learned with seeds 0-4:",
      ", ".join(f"{v:+.4f}" for v in seed_scores))
print(f"Mean {np.mean(seed_scores):+.4f}; gap to optimal "
      f"{optimal_value - np.mean(seed_scores):.4f} per hand "
      f"(seed {SEED} above: {optimal_value - ours:.4f})")
""")

# ---------------------------------------------------------------- part 4
md(r"""
## 4. Same agent, new task: CartPole

The guide suggests CartPole as a next step, and part 1 gives a baseline to beat. The difficulty is
that CartPole's observation is four continuous numbers, and a Q-table needs a finite set of
states. The `Discretizer` below cuts each number into bins: 6 for cart position, 6 for cart
velocity, 12 for pole angle and 12 for angular velocity, or 5,184 possible states. Values outside
the range fall into the end bins. The agent and the training loop are the same code as in part 2.

Three settings differ from Blackjack. Each one is there for a reason.

- **γ = 0.99.** A reward arrives every step, and a fall is the result of moves made many steps
  earlier, so the agent has to look further ahead.
- **α falls from 0.1 to 0.01 during training.** Big steps learn quickly at the start. Small steps at
  the end let the table settle, so late failures do not rewrite values that are already good. The
  table at the end of this part compares this with a constant α = 0.1.
- **ε falls from 1.0 to 0.01 over the first 2,500 of 5,000 episodes.** Exploring is cheap early on.
  Late in training, random pushes would only knock the pole over.

The 500-step time limit *truncates* episodes. It is not a failure, and `update()` still
bootstraps from the next state, because only `terminated` sets the future value to 0.
""")

code(r"""
class Discretizer:
    # Turn CartPole's 4 continuous numbers into a tuple of bin indices,
    # which can be used as a Q-table key.

    def __init__(self, low, high, n_bins):
        self.edges = [np.linspace(lo, hi, n + 1)[1:-1]
                      for lo, hi, n in zip(low, high, n_bins)]

    def __call__(self, obs):
        return tuple(int(np.digitize(x, edges))
                     for x, edges in zip(obs, self.edges))


base = gym.make("CartPole-v1").unwrapped
X_MAX = base.x_threshold  # 2.4: beyond this the cart has left the track
ANGLE_MAX = base.theta_threshold_radians  # 12 degrees: the pole has fallen
to_state = Discretizer(low=[-X_MAX, -2.0, -ANGLE_MAX, -2.0],
                       high=[X_MAX, 2.0, ANGLE_MAX, 2.0],
                       n_bins=[6, 6, 12, 12])

CP_EPISODES = 5_000


def lr_schedule(episode):  # 0.1 at the start, 0.01 at the end
    return 0.1 + (0.01 - 0.1) * episode / CP_EPISODES


def train_cartpole(seed, schedule=lr_schedule):
    # schedule=None keeps the learning rate at 0.1 for the whole run
    agent = QLearningAgent(n_actions=2, learning_rate=0.1,
                           initial_epsilon=1.0,
                           epsilon_decay=1.0 / (CP_EPISODES / 2),
                           final_epsilon=0.01, discount_factor=0.99,
                           seed=seed)
    env = gym.wrappers.RecordEpisodeStatistics(
        gym.make("CartPole-v1"), buffer_length=CP_EPISODES)
    train(agent, env, CP_EPISODES, seed, to_state=to_state,
          lr_schedule=schedule)
    return agent, env


start = time.perf_counter()
cp_agent, cp_train_env = train_cartpole(SEED)
print(f"Trained for {CP_EPISODES:,} episodes "
      f"({sum(cp_train_env.length_queue):,} steps) in "
      f"{time.perf_counter() - start:.0f} s. The agent visited "
      f"{len(cp_agent.q_values):,} of the 5,184 possible states.")
""")

code(r"""
cp_returns = np.array(cp_train_env.return_queue)
episodes = np.arange(1, CP_EPISODES + 1)
random_mean = cp_random.mean()

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(episodes, cp_returns, color=BLUE, alpha=0.18, lw=0.8,
        label="Each training episode")
ax.plot(episodes[99:], moving_average(cp_returns, 100), color=BLUE,
        label="Mean of last 100 episodes")
ax.axhline(random_mean, color=ORANGE, lw=1.5,
           label=f"Random agent from part 1 (mean {random_mean:.0f})")
ax.axhline(500, color=AXIS, lw=1)
ax.annotate("time limit: 500 steps", xy=(1, 500),
            xycoords=("axes fraction", "data"), xytext=(0, 4),
            textcoords="offset points", ha="right", fontsize=8.5,
            color=INK_2)
ax.axvline(CP_EPISODES / 2, color=INK_2, lw=0.8)
ax.annotate("ε reaches 0.01", xy=(CP_EPISODES / 2, 0.5),
            xycoords=("data", "axes fraction"), xytext=(4, 0),
            textcoords="offset points", fontsize=8.5, color=INK_2)
ax.set(title="CartPole: steps balanced in each training episode",
       xlabel="Episode", ylabel="Steps (= reward)", ylim=(0, 540),
       xlim=(0, CP_EPISODES))
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93))
fig.tight_layout()
plt.show()
""")

md(r"""
### Testing on the same 100 starting states as the random agent
""")

code(r"""
cp_test_env = gym.make("CartPole-v1")


def test_cartpole(agent):
    # Greedy play from the same 100 starting states as the random agent
    def policy(obs):
        return agent.greedy_action(to_state(obs))
    return run_episodes(cp_test_env, policy, 100, CP_TEST_SEED)


cp_agent_returns = test_cartpole(cp_agent)
print(f"Trained agent (greedy): {cp_agent_returns.mean():.1f} steps on "
      f"average, min {cp_agent_returns.min():.0f}; "
      f"{np.mean(cp_agent_returns == 500):.0%} of episodes reach the "
      "500-step limit")
print(f"Random agent:           {cp_random.mean():.1f} steps on average, "
      f"max {cp_random.max():.0f}")
""")

md(r"""
### What it looks like

Frames from the first test episode. The random agent lets the pole fall after 24 steps. The
trained agent is still balancing it when the time limit ends the episode at step 500.
""")

code(r"""
def film(policy, seed, n_frames=6):
    # Play one episode with rendering on and return n_frames evenly
    # spaced (step, image) pairs, cropped to the cart and pole.
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
    frames, done = [env.render()[150:330, 120:480]], False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        frames.append(env.render()[150:330, 120:480])
        done = terminated or truncated
    env.close()
    picks = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    return [(int(i), frames[i]) for i in picks]


strips = {
    "Random agent": film(make_random_policy(2, SEED), CP_TEST_SEED),
    "Trained agent": film(lambda obs: cp_agent.greedy_action(to_state(obs)),
                          CP_TEST_SEED),
}
fig, axes = plt.subplots(2, 6, figsize=(12, 2.6))
for row, (label, strip) in zip(axes, strips.items()):
    for ax, (step, frame) in zip(row, strip):
        ax.imshow(frame)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"step {step}", fontsize=8.5, fontweight="normal",
                     color=INK_2)
    row[0].set_ylabel(label, fontsize=9.5, color=INK, rotation=0,
                      ha="right", va="center")
fig.tight_layout()
plt.show()
""")

md(r"""
### Was this seed lucky, and does the learning-rate schedule matter?

Six seeds, each trained twice: once with α falling from 0.1 to 0.01 (the setting above) and once
with a constant α = 0.1. Every agent is tested on the same 100 starting states. This cell takes
about four minutes.
""")

code(r"""
rows = []
for seed in (0, 1, 2, 3, 4, SEED):
    if seed == SEED:  # already trained and tested above
        decaying = cp_agent_returns
    else:
        decaying = test_cartpole(train_cartpole(seed)[0])
    constant = test_cartpole(train_cartpole(seed, schedule=None)[0])
    rows.append(f"| {seed} | {decaying.mean():.1f} "
                f"| {np.mean(decaying == 500):.0%} "
                f"| {constant.mean():.1f} "
                f"| {np.mean(constant == 500):.0%} |")

display(Markdown(
    "| Seed | α 0.1 → 0.01: mean steps | Episodes reaching 500 "
    "| Constant α = 0.1: mean steps | Episodes reaching 500 |\n"
    "|--:|--:|--:|--:|--:|\n" + "\n".join(rows)))
""")

md(r"""
**Reading the results.** While ε is high, the learning curve stays near the random agent's level
for about 1,000 episodes. It then climbs and reaches the 500-step limit by about episode 2,500,
when ε reaches its floor. In the test the greedy agent balances the pole for all 500 steps from
every one of the 100 starting states, where the random agent averages 23 steps.

With α decaying, the result holds across seeds: every agent reaches 500 in at least 99 of 100
test episodes. With a constant α = 0.1 it depends on the seed. Four seeds are perfect, but seed 3
averages 448 steps and seed 42 only 305. Large late updates keep changing a policy that was already
good, so the final table is a snapshot of a moving target.
""")

# ---------------------------------------------------------------- summary
md(r"""
## 5. Summary
""")

code(r"""
q = bj_results["Q-learning agent"]
opt = bj_results["Optimal policy (DP)"]
rnd = bj_results["Random"]
reach = np.mean(cp_agent_returns == 500)
summary = [
    "| Environment | Policy | Result on test episodes |",
    "|---|---|---|",
    f"| CartPole-v1 | Random | {cp_random.mean():.1f} steps on average "
    "(of 500) |",
    f"| CartPole-v1 | Q-learning on binned states | "
    f"{cp_agent_returns.mean():.1f} steps on average; {reach:.0%} of "
    "episodes reach the limit |",
    f"| Blackjack-v1 | Random | {rnd['avg']:+.3f} reward per hand |",
    f"| Blackjack-v1 | Q-learning | {q['avg']:+.3f} per hand over "
    f"{N_TEST:,} hands (exact {q['exact']:+.4f}); wins {q['win']:.1%} |",
    f"| Blackjack-v1 | Optimal policy (dynamic programming) | "
    f"{optimal_value:+.4f} per hand (exact); wins {opt['win']:.1%} |",
]
display(Markdown("\n".join(summary)))
minutes = (time.perf_counter() - NOTEBOOK_START) / 60
print(f"Notebook run time: {minutes:.1f} min")
""")

md(r"""
### Takeaways

- **One loop for every task.** The loop is `reset()`, then `step()` until `terminated or truncated`.
  The same agent class and `train()` function learned both games. Only the state representation
  and three hyperparameters changed.
- **Q-learning learns from experience alone.** Each update moves Q(s, a) toward
  r + γ · max Q(s′, ·). On Blackjack that came within 0.006 reward per hand of the policy that
  dynamic programming computes from the full model of the game.
- **Exploration has to fade.** ε = 1 makes the early data useful. The 10% of random moves still
  made at the end of training are why the training reward (about −0.10) is worse than the greedy
  test reward (−0.056).
- **Terminated is not truncated.** Only a real end of the episode sets the future value to 0.
  CartPole's 500-step cut-off is the clock running out, not a failure.
- **Tables do not scale.** CartPole needed bins chosen by hand, and 6 × 6 × 12 × 12 is already
  5,184 states for four numbers. An image observation like CarRacing's 96 × 96 × 3 pixels is far
  beyond a table. That is where function approximation, as in DQN, takes over.

**Next steps the guide suggests:** SARSA or Monte Carlo control on the same Blackjack setup, and a
neural-network Q-function for CartPole that works without bins.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                             "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = Path(__file__).with_name("first_rl_agent.ipynb")
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
