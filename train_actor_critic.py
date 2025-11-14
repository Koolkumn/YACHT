import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
from yacht_env import YachtEnv
from policy_network import PolicyNetwork, ValueNetwork
from torch.distributions import Categorical
import collections
from state_utils import state_dict_to_tensor
from config import MODEL_DIR, POLICY_MODEL_FILENAME, VALUE_MODEL_FILENAME

# (Your decode_action helper function can remain the same)
def decode_action(action, categories):
    """Decodes an action index into a human-readable string."""
    if 0 <= action <= 31:
        # Represents one of the 32 possible dice reroll combinations
        reroll_mask = [1 if (action >> i) & 1 else 0 for i in range(5)]
        return f"Reroll with mask {reroll_mask}"
    elif 32 <= action <= 43:
        # Represents scoring in one of the 12 categories
        category_index = action - 32
        return f"Score category '{categories[category_index]}'"
    else:
        return "Invalid Action"

def train():
    # === 1. Initial hyperparameter setup ===
    learning_rate = 0.0003
    gamma = 0.99  # Discount factor for Actor-Critic
    entropy_coef = 0.03
    value_loss_coef = 0.5
    num_episodes = 1000000
    
    # Scheduling parameters
    schedule_episode = 500000
    new_learning_rate = 0.00005
    new_entropy_coef = 0.005
    
    # Model saving and logging configuration
    save_interval = 50000
    log_interval = 1000  
    os.makedirs(MODEL_DIR, exist_ok=True)
    policy_net_save_path = os.path.join(MODEL_DIR, POLICY_MODEL_FILENAME)
    value_net_save_path = os.path.join(MODEL_DIR, VALUE_MODEL_FILENAME)

    # Setup
    env = YachtEnv()
    state_dim = 57 # 30 (dice_hist) + 3 (roll_count) + 12 (scorecard_mask) + 12 (possible_scores)
    num_reroll_actions = 32
    num_score_actions = 12
    num_turns = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device.")

    policy_net = PolicyNetwork(state_dim, num_reroll_actions, num_score_actions)
    value_net = ValueNetwork(state_dim)

    if os.path.exists(policy_net_save_path):
        print(f"\n--- Found saved policy model at '{policy_net_save_path}'. Loading weights. ---\n")
        policy_net.load_state_dict(torch.load(policy_net_save_path, map_location=device))
    else:
        print(f"\n--- No saved policy model detected. Starting training from scratch. ---\n")
        
    if os.path.exists(value_net_save_path):
        print(f"\n--- Found saved value model at '{value_net_save_path}'. Loading weights. ---\n")
        value_net.load_state_dict(torch.load(value_net_save_path, map_location=device))
    else:
        print(f"\n--- No saved value model detected. Starting training from scratch. ---\n")

    policy_net.to(device)
    value_net.to(device)
    policy_optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    value_optimizer = optim.Adam(value_net.parameters(), lr=learning_rate)
    
    total_scores = collections.deque(maxlen=100)
    policy_losses = collections.deque(maxlen=100)
    value_losses = collections.deque(maxlen=100)
    entropies = collections.deque(maxlen=100)

    for episode in range(num_episodes):
        # === 2. Hyperparameter scheduling logic ===
        if episode == schedule_episode:
            print("\n" + "="*25)
            print(f"EPISODE {episode}: Adjusting Hyperparameters!")
            for param_group in policy_optimizer.param_groups:
                print(f"  - Policy LR: {param_group['lr']} -> {new_learning_rate}")
                param_group['lr'] = new_learning_rate
            for param_group in value_optimizer.param_groups:
                print(f"  - Value LR: {param_group['lr']} -> {new_learning_rate}")
                param_group['lr'] = new_learning_rate
            print(f"  - Entropy Coef: {entropy_coef} -> {new_entropy_coef}")
            entropy_coef = new_entropy_coef
            print("="*25 + "\n")

        state = env.reset()
        game_done = False
        
        episode_policy_losses = []
        episode_value_losses = []
        episode_entropies = []
        
        log_this_episode = (episode % log_interval == 0) and (episode > 0)
        turn_counter = 0
        if log_this_episode:
            print(f"\n==================== DETAILED LOG FOR EPISODE {episode} ====================")

        # === Game loop ===
        while not game_done:
            turn_log_probs = []
            turn_entropies = []
            turn_states = []
            turn_is_over = False
            
            turn_counter += 1
            if log_this_episode:
                print(f"\n--- Turn {turn_counter}/{num_turns} ---")

            while not turn_is_over:
                state_tensor = state_dict_to_tensor(state, device)
                
                turn_states.append(state_tensor)

                action_logits = policy_net(state_tensor)
                
                action_mask = torch.ones(num_reroll_actions + num_score_actions, device=device)
                if env.roll_count >= 3:
                    action_mask[:num_reroll_actions] = 0
                scorecard_mask = torch.tensor(state['scorecard_mask'], dtype=torch.float32, device=device)
                action_mask[num_reroll_actions:] = scorecard_mask
                masked_logits = action_logits.squeeze(0) + (action_mask - 1) * 1e9

                action_dist = Categorical(logits=masked_logits)
                action = action_dist.sample()
                
                if log_this_episode:
                    decoded_str = decode_action(action.item(), env.categories)
                    print(f"Roll {env.roll_count + 1}: Dice={env.dice.tolist()}, Action: {decoded_str}")

                state, reward, game_done, turn_is_over, _ = env.step(action.item())
                
                turn_log_probs.append(action_dist.log_prob(action))
                turn_entropies.append(action_dist.entropy())

            # === Actor-Critic update (end of turn) ===
            # 1. Estimate value of next state
            if game_done:
                next_state_value = 0.0
            else:
                next_state_tensor = state_dict_to_tensor(state, device)
                with torch.no_grad():
                    next_state_value = value_net(next_state_tensor).item()

            # 2. Compute TD target and advantage
            td_target = reward + gamma * next_state_value
            
            states_tensor = torch.cat(turn_states)
            state_values = value_net(states_tensor).squeeze(-1)

            if state_values.dim() == 0:
                state_values = state_values.unsqueeze(0)
            
            advantages = td_target - state_values
            
            # 3. Compute losses
            policy_loss = [-log_prob * adv for log_prob, adv in zip(turn_log_probs, advantages.detach())]
            total_policy_loss = torch.stack(policy_loss).sum()
            
            value_loss = advantages.pow(2).mean()
            
            total_entropy_loss = torch.stack(turn_entropies).sum()

            # 4. Final loss and update
            loss = total_policy_loss - entropy_coef * total_entropy_loss + value_loss_coef * value_loss
            
            policy_optimizer.zero_grad()
            value_optimizer.zero_grad()
            loss.backward()
            policy_optimizer.step()
            value_optimizer.step()

            # Track per-turn losses
            episode_policy_losses.append(total_policy_loss.item())
            episode_value_losses.append(value_loss.item())
            if turn_entropies:
                avg_turn_entropy = torch.stack(turn_entropies).mean().item()
                episode_entropies.append(avg_turn_entropy)

            if log_this_episode:
                print(f"Turn ended. Scored {reward} points.")

        # === Record and report results ===
        total_score = env.get_total_score()
        total_scores.append(total_score)
        if episode_policy_losses:
            policy_losses.append(np.mean(episode_policy_losses))
        if episode_value_losses:
            value_losses.append(np.mean(episode_value_losses))
        if episode_entropies:
            entropies.append(np.mean(episode_entropies))
        
        if log_this_episode:
            print(f"\nEPISODE {episode} FINISHED. Total Score: {total_score}")
            print("====================================================================\n")

        if episode % 100 == 0 and episode > 0:
            avg_score = np.mean(total_scores)
            avg_loss = np.mean(policy_losses)
            avg_value_loss = np.mean(value_losses)
            avg_entropy = np.mean(entropies)
            print(f"Episode {episode} | Avg Score: {avg_score:.2f} | Avg Loss: {avg_loss:.2f} | Avg Value Loss: {avg_value_loss:.2f} | Avg Entropy: {avg_entropy:.2f}")

        # === 3. Save models every 50,000 episodes ===
        if episode % save_interval == 0 and episode > 0:
            torch.save(policy_net.state_dict(), policy_net_save_path)
            torch.save(value_net.state_dict(), value_net_save_path)
            print(f"\n--- Models saved at episode {episode} to {policy_net_save_path} and {value_net_save_path} ---\n")

    print("Training finished.")
    torch.save(policy_net.state_dict(), policy_net_save_path)
    torch.save(value_net.state_dict(), value_net_save_path)
    print(f"Final models saved to {policy_net_save_path} and {value_net_save_path}")

if __name__ == "__main__":
    train()
