# My first RL agent with Gymnasium

Reinforcement Learning assignment · Shreyash Yadav

**Start here:** `first_rl_agent.pdf` is the executed notebook with all code, plots and results.
`first_rl_agent.ipynb` is the same notebook, ready to run, and `first_rl_agent.html` is a web-page copy.
`first_rl_agent_slides.pptx` is a 10-slide summary of the results, with speaker notes.

## What it does

It follows Gymnasium's [Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/) and
[Training an Agent](https://gymnasium.farama.org/introduction/train_agent/) guides.

1. Runs the agent–environment loop on `CartPole-v1` with a random agent, which gives the baseline.
2. Builds a tabular Q-learning agent (ε-greedy actions, temporal-difference updates) and trains it on
   `Blackjack-v1` for 100,000 hands.
3. Compares it with a random player, a fixed rule and the exact optimal policy. Blackjack-v1's card
   probabilities are known, so dynamic programming can compute that policy exactly.
4. Reuses the same agent on `CartPole-v1` by sorting its four continuous observations into bins.

## Results

These are on test episodes that were never used for training.

| Task | Random | Q-learning agent | Optimal |
|---|--:|--:|--:|
| Blackjack-v1: reward per hand | −0.398 | −0.056 (exact −0.0529) | −0.0466 (exact) |
| Blackjack-v1: hands won | 28.0% | 42.5% | 42.7% |
| CartPole-v1: steps balanced (limit 500) | 22.8 | 500 in 100 of 100 episodes | 500 |

The Blackjack agent picks the optimal action in 185 of the 200 decision states. On CartPole, with the
learning rate falling from 0.1 to 0.01, all six seeds tried reach 500 steps in at least 99 of 100
test episodes. With a constant 0.1, two of the six fall short, at 448 and 305 steps on average.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute first_rl_agent.ipynb --output first_rl_agent_rerun.ipynb
```

You can also open the notebook in Jupyter or Colab and run all cells. Everything is seeded, and a full
run takes under five minutes on a laptop CPU.
