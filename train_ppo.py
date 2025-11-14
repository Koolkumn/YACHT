import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from yacht_env import YachtEnv  # Reuse the same environment implementation.
from torch.distributions import Categorical
import collections
from state_utils import state_dict_to_tensor
from config import MODEL_DIR, PPO_MODEL_FILENAME

# --- 1. Network definition (PPO typically merges Actor and Critic) ---
# Use a single ActorCritic module instead of separate policy/value networks.
class ActorCritic(torch.nn.Module):

    def __init__(self, state_dim, num_reroll_actions, num_score_actions):

        super(ActorCritic, self).__init__()


        # Shared layers

        self.shared_layer1 = torch.nn.Linear(state_dim, 256)

        self.shared_layer2 = torch.nn.Linear(256, 256)


        # Actor head

        self.policy_head = torch.nn.Linear(256, num_reroll_actions + num_score_actions)


        # Critic head

        self.value_head = torch.nn.Linear(256, 1)



    def forward(self, state):

        x = F.relu(self.shared_layer1(state))

        x = F.relu(self.shared_layer2(x))


        # Return policy logits and state value

        action_logits = self.policy_head(x)

        state_value = self.value_head(x)


        return action_logits, state_value

# --- 2. Helper function (same logic as before) ---
def decode_action(action, categories):
    """Convert an action index into a readable description."""
    if 0 <= action <= 31:
        reroll_mask = [1 if (action >> i) & 1 else 0 for i in range(5)]
        return f"Reroll with mask {reroll_mask}"
    elif 32 <= action <= 43:
        category_index = action - 32
        return f"Score category '{categories[category_index]}'"
    else:
        return "Invalid Action"

# --- 3. PPO training entry point ---
def train_ppo():
    # === PPO hyperparameter recommendations ===
    learning_rate = 3e-4      # PPO is stable enough to start a bit higher than A2C.
    gamma = 0.99              # Discount factor for future rewards.
    gae_lambda = 0.95         # Lambda parameter for GAE.
    clip_range = 0.2          # PPO clipping range (epsilon).
    n_epochs = 4              # Number of epochs per batch of collected data.
    n_steps = 256             # Steps to collect before every update cycle.
    value_loss_coef = 0.5     # Value loss coefficient.
    entropy_coef = 0.03       # Entropy bonus coefficient (encourage exploration).
    
    num_episodes = 1000000
    
    # Model saving and logging configuration
    save_interval = 20000 # More natural to save based on number of steps.
    log_interval = 1000
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_save_path = os.path.join(MODEL_DIR, PPO_MODEL_FILENAME)

    # === Environment and model setup ===
    env = YachtEnv()
    # Keep the same state dimension as in the Actor-Critic trainer.
    state_dim = 30 + 3 + 12 + 12
    num_reroll_actions = 32
    num_score_actions = 12
    num_turns = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device.")

    # Single Actor-Critic network
    model = ActorCritic(state_dim, num_reroll_actions, num_score_actions).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    if os.path.exists(model_save_path):
        print(f"\n--- Found saved PPO model at '{model_save_path}'. Loading weights. ---\n")
        model.load_state_dict(torch.load(model_save_path, map_location=device))
    else:
        print(f"\n--- No saved PPO model detected. Starting training from scratch. ---\n")

    # === Rolling statistics ===
    total_scores = collections.deque(maxlen=100)
    
    state = env.reset()
    global_step_count = 0

    for episode in range(1, num_episodes + 1):
        # === Buffers for trajectory collection ===
        states_buffer = []
        actions_buffer = []
        rewards_buffer = []
        dones_buffer = []
        old_log_probs_buffer = []
        values_buffer = []

        # === 1. Collect n_steps of experience ===
        for _ in range(n_steps):
            global_step_count += 1
            
            # Convert state dict to tensor
            state_tensor = state_dict_to_tensor(state, device, add_batch_dim=False)

            with torch.no_grad():
                action_logits, state_value = model(state_tensor)

            # Apply action masking
            action_mask = torch.ones(num_reroll_actions + num_score_actions, device=device)
            if env.roll_count >= 3:
                action_mask[:num_reroll_actions] = 0
            scorecard_mask = torch.tensor(state['scorecard_mask'], dtype=torch.float32, device=device)
            action_mask[num_reroll_actions:] = scorecard_mask
            masked_logits = action_logits + (action_mask - 1) * 1e9

            # Sample an action
            action_dist = Categorical(logits=masked_logits)
            action = action_dist.sample()
            old_log_prob = action_dist.log_prob(action)

            # Step the environment
            next_state, reward, game_done, _, _ = env.step(action.item())

            # Store transition data
            states_buffer.append(state_tensor)
            actions_buffer.append(action)
            rewards_buffer.append(reward)
            dones_buffer.append(game_done)
            old_log_probs_buffer.append(old_log_prob)
            values_buffer.append(state_value)

            state = next_state
            if game_done:
                total_scores.append(env.get_total_score())
                state = env.reset()

        # === 2. Compute GAE advantages and TD targets ===
        with torch.no_grad():
            # Estimate value of the final state
            last_state_tensor = state_dict_to_tensor(state, device, add_batch_dim=False)
            _, last_value = model(last_state_tensor)
        
        advantages = torch.zeros(n_steps, device=device)
        last_gae_lam = 0
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_non_terminal = 1.0 - dones_buffer[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - dones_buffer[t]
                next_value = values_buffer[t+1]
            
            delta = rewards_buffer[t] + gamma * next_value * next_non_terminal - values_buffer[t]
            advantages[t] = last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        
        returns = advantages + torch.cat(values_buffer).squeeze()

        # === 3. Optimize for n_epochs with collected data ===
        states_tensor = torch.stack(states_buffer)
        actions_tensor = torch.stack(actions_buffer)
        old_log_probs_tensor = torch.stack(old_log_probs_buffer).detach()
        
        # Fix tensor shapes
        if advantages.dim() > 1: advantages = advantages.squeeze()
        if returns.dim() > 1: returns = returns.squeeze()
        if old_log_probs_tensor.dim() > 1: old_log_probs_tensor = old_log_probs_tensor.squeeze()


        for _ in range(n_epochs):
            # Re-evaluate log_probs, values, and entropy under the current policy
            new_logits, new_values = model(states_tensor)
            new_values = new_values.squeeze()
            
            # Re-apply masking (important)
            for i in range(len(states_buffer)):
                roll_count_val = int(states_buffer[i][30:33].argmax())
                scorecard_mask_val = states_buffer[i][33:45]

                if roll_count_val >= 2: # roll_count is 0-indexed in one-hot (2 means 3rd roll)
                    new_logits[i][:num_reroll_actions] = -1e9
                new_logits[i][num_reroll_actions:] += (scorecard_mask_val - 1) * 1e9

            new_dist = Categorical(logits=new_logits)
            new_log_probs = new_dist.log_prob(actions_tensor)
            entropy = new_dist.entropy()
            
            # Ratio between new and old policies
            ratio = torch.exp(new_log_probs - old_log_probs_tensor)

            # PPO clipped objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.mse_loss(new_values, returns)

            # Final loss
            loss = policy_loss + value_loss_coef * value_loss - entropy_coef * entropy.mean()

            # Backprop update
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5) # Gradient clipping
            optimizer.step()

        # === 4. Logging and checkpointing ===
        if episode % 100 == 0 and len(total_scores) > 0:
            avg_score = np.mean(total_scores)
            print(f"Episode {episode} | Step: {global_step_count} | Avg Score: {avg_score:.2f} | Policy Loss: {policy_loss.item():.3f} | Value Loss: {value_loss.item():.3f} | Entropy: {entropy.mean().item():.3f}")

        if global_step_count % save_interval == 0 and global_step_count > 0:
            torch.save(model.state_dict(), model_save_path)
            print(f"\n--- Model saved at step {global_step_count} to {model_save_path} ---\n")

    print("Training finished.")
    torch.save(model.state_dict(), model_save_path)
    print(f"Final model saved to {model_save_path}")

if __name__ == "__main__":
    train_ppo()
