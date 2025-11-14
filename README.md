# Yacht RL Agents

Train and play against reinforcement learning agents for **Yacht** (the Yahtzee-like dice game). The project contains a self-contained Gym-style environment, PyTorch implementations of an Actor–Critic agent and a PPO agent, and a CLI so you can face a trained model.

---

## Features
- Custom `YachtEnv` environment with 32 reroll actions and 12 scoring actions, full reward shaping, and bonus tracking.
- Shared state encoder (`state_utils.py`) that exposes a 57‑dimensional observation vector `[dice one-hot | roll count one-hot | scorecard mask | normalized possible scores]`.
- Two training pipelines:
  - `train_actor_critic.py` – entropy-regularized Actor–Critic with scheduled hyperparameters.
  - `train_ppo.py` – clipped PPO using a shared ActorCritic network.
- CLI opponent (`play_cli.py`) that lets a human play 12 rounds against any saved policy network.
- Configurable model locations via `config.py` and lightweight dependencies (NumPy + PyTorch).

---

## Getting Started

```bash
pip install -r requirements.txt
```

Python 3.9+ and a GPU-enabled PyTorch build are recommended for faster training, but the code also runs on CPU.

---

## Repository Layout

| Path | Description |
| --- | --- |
| `yacht_env.py` | Game environment that handles dice rolls, scoring logic, action masking, and state packing. |
| `policy_network.py` | Residual MLP policy/value networks used by the Actor–Critic trainer. |
| `state_utils.py` | Utility to convert environment dictionaries into flat PyTorch tensors. |
| `train_actor_critic.py` | Actor–Critic training loop with learning-rate/entropy scheduling and checkpointing. |
| `train_ppo.py` | PPO training script featuring shared encoder, GAE advantages, and gradient clipping. |
| `play_cli.py` | Interactive player-vs-AI interface that loads saved models and alternates turns. |
| `config.py` | Defines `MODEL_DIR` plus default filenames for saved policy/value/PPO weights. |
| `trained_models/` | Default directory for checkpoints created by the training scripts. |

---

## Training an Agent

Both trainers expect models to be saved under `trained_models/` (auto-created if missing).

### Actor–Critic
```bash
python train_actor_critic.py
```
- Trains for up to 1,000,000 episodes (modify `num_episodes`).
- `schedule_episode` (default 500,000) reduces learning rates and entropy coefficient for late-stage refinement.
- Checkpoints for policy/value networks are written every 50,000 episodes and at the end of training.

### PPO
```bash
python train_ppo.py
```
- Collects trajectories of `n_steps=256`, optimizes for `n_epochs=4`, and logs average score every 100 episodes.
- Uses GAE (λ=0.95), PPO clip range (ε=0.2), and gradient clipping for stability.
- Saves the combined ActorCritic weights (`yacht_ppo_model2.pth` by default) every `save_interval` steps.

Feel free to tweak hyperparameters (learning rate, entropy bonus, etc.) inside the scripts to balance exploration and convergence speed.

---

## Playing Against a Trained Model

1. Ensure at least one `.pth` policy model is present in `trained_models/`.
2. Run:
   ```bash
   python play_cli.py
   ```
3. Select a model from the numbered list. The CLI:
   - Alternates between the human player and AI for 12 rounds.
   - Prompts you to choose which dice to keep on each roll (type indices or `all`).
   - Displays possible scoring options before you commit the roll to a category.
   - Shows both scorecards side-by-side after every turn and announces the final winner.
