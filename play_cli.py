import torch
import numpy as np
from yacht_env import YachtEnv
from policy_network import PolicyNetwork, ValueNetwork
from train_ppo import ActorCritic
import os
import time
from config import MODEL_DIR

def load_model(model_path, device):
    """Loads a trained model."""
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None

    try:
        state_dict = torch.load(model_path, map_location=device)
        model_name = os.path.basename(model_path)

        if "ppo" in model_name:
            state_dim = 57
            num_reroll_actions = 32
            num_score_actions = 12
            model = ActorCritic(state_dim, num_reroll_actions, num_score_actions)
            model.load_state_dict(state_dict)
        elif "policy" in model_name or "REINFORCEMENT" in model_name:
            state_dim = 57
            num_reroll_actions = 32
            num_score_actions = 12
            model = PolicyNetwork(state_dim, num_reroll_actions, num_score_actions)
            model.load_state_dict(state_dict)
        elif "value" in model_name:
            print("Warning: Value Networks cannot be used for playing.")
            return None
        else:
            print(f"Error: Could not determine model type for {model_name}.")
            return None

        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def print_dice(dice, owner="Player"):
    """Prints the dice in a user-friendly format."""
    print(f"\n{owner}'s Dice: {' '.join(map(str, dice))}")

def print_scorecards(player_card, ai_card, categories):
    """Prints both scorecards side-by-side."""
    print("\n" + "="*45)
    print(f"{'Category'.ljust(15)} | {'Player'.ljust(12)} | {'AI'.ljust(12)}")
    print("-"*45)
    for category in categories:
        player_score = player_card[category]
        ai_score = ai_card[category]
        player_str = str(player_score) if player_score != -1 else 'empty'
        ai_str = str(ai_score) if ai_score != -1 else 'empty'
        print(f"{category.ljust(15)} | {player_str.ljust(12)} | {ai_str.ljust(12)}")
    print("-"*45)

def get_player_reroll_choice(dice):
    """Gets the player's choice for which dice to reroll."""
    while True:
        print_dice(dice)
        print("Which dice to keep? (e.g., '1 3 4' to keep the 1st, 3rd, and 4th dice, or 'all' to keep all)")
        choice = input("Enter your choice: ").strip().lower()
        if choice == 'all':
            return [True, True, True, True, True]
        if not choice: # Reroll all
            return [False, False, False, False, False]
        
        try:
            indices_to_keep = [int(i) - 1 for i in choice.split()]
            if all(0 <= i < 5 for i in indices_to_keep):
                keep_mask = [False] * 5
                for i in indices_to_keep:
                    keep_mask[i] = True
                return keep_mask
            else:
                print("Invalid input. Please enter numbers between 1 and 5.")
        except ValueError:
            print("Invalid input. Please enter numbers separated by spaces.")

def get_player_score_choice(env):
    """Gets the player's choice for which category to score."""
    print("\nYour final dice:", " ".join(map(str, env.dice)))
    possible_scores = env.get_possible_scores()
    available_categories = []
    
    print("\n--- Available Categories & Potential Scores ---")
    for i, category in enumerate(env.categories):
        if env.scorecard[category] == -1:
            available_categories.append((i, category))
            print(f"  {len(available_categories)}. {category.ljust(15)}: {possible_scores[category]}")
    
    while True:
        try:
            choice = int(input("\nChoose a category to score in (enter the number): "))
            if 1 <= choice <= len(available_categories):
                category_index = available_categories[choice - 1][0]
                return category_index + 32 # Convert to action index
            else:
                print("Invalid number. Please choose from the list.")
        except ValueError:
            print("Invalid input. Please enter a number.")

def get_action_name(action, categories):
    """Gets a descriptive name for an action."""
    if 0 <= action <= 31:
        # Action is a bitmask for dice to KEEP
        keep_mask = [bool((action >> i) & 1) for i in range(5)]
        if all(keep_mask):
            return "Keep all dice"
        if not any(keep_mask):
            return "Reroll all dice"
        
        dice_to_keep_indices = [str(i + 1) for i, keep in enumerate(keep_mask) if keep]
        return f"Keep dice at positions: {', '.join(dice_to_keep_indices)}"
    elif 32 <= action <= 43:
        return f"Score in '{categories[action - 32]}'"
    return "Unknown action"

def player_turn(env):
    """Handles the human player's turn."""
    env.roll_count = 0
    env.roll_dice() # Initial roll
    
    for i in range(2): # Up to two rerolls
        print(f"\n--- Your Turn (Roll {i+1}/3) ---")
        keep_mask = get_player_reroll_choice(env.dice)
        if all(keep_mask):
            break # Player chose to keep all dice
        env.roll_dice(keep_mask)

    action = get_player_score_choice(env)
    _, _, _, _, _ = env.step(action)

def ai_turn(model, env, device):
    """Handles the AI's turn with detailed output."""
    print("\n--- AI's Turn ---")
    env.roll_count = 0
    env.roll_dice() # Initial roll

    turn_is_over = False
    while not turn_is_over:
        print_dice(env.dice, owner="AI")
        print(f"(Roll {env.roll_count}/3)")
        time.sleep(1.5)

        state_vector = env.get_state_vector()
        state_tensor = torch.FloatTensor(state_vector).to(device)

        with torch.no_grad():
            output = model(state_tensor)
            action_logits = output[0] if isinstance(output, tuple) else output
            if action_logits.dim() == 1:
                action_logits = action_logits.unsqueeze(0)

            valid_actions = env.get_valid_actions()
            mask = torch.full(action_logits.shape, -float('inf'), device=device)
            mask[0, valid_actions] = 0
            masked_logits = action_logits + mask
            action = torch.argmax(masked_logits).item()

        action_name = get_action_name(action, env.categories)
        print(f"AI decides to... {action_name}")
        time.sleep(1.5)

        # The step function handles the reroll or score action
        _, _, _, turn_is_over, info = env.step(action)
        
        if 'error' in info:
            print(f"AI made an invalid move: {info['error']}. Correcting...")
            # Simple fallback: score in the first available category
            for i, cat in enumerate(env.categories):
                if env.scorecard[cat] == -1:
                    env.step(i + 32)
                    break
            turn_is_over = True
        
    # After the loop (turn is over)
    print("AI has completed its turn.")


def play_game(model, device):
    """Main game loop for player vs. AI."""
    while True:
        player_env = YachtEnv()
        ai_env = YachtEnv()
        
        for turn in range(1, 13): # Corrected to 12 rounds
            print(f"\n{'='*20} ROUND {turn} {'='*20}")
            
            # Player's turn
            player_turn(player_env)
            
            # AI's turn
            ai_turn(model, ai_env, device)
            
            # Display scorecards
            print_scorecards(player_env.scorecard, ai_env.scorecard, player_env.categories)
            
            if turn < 12:
                input("\nPress Enter to continue to the next round...")

        print("\n" + "="*20 + " GAME OVER " + "="*20)
        player_final_score = player_env.get_total_score()
        ai_final_score = ai_env.get_total_score()

        print_scorecards(player_env.scorecard, ai_env.scorecard, player_env.categories)
        print(f"\nPlayer's Final Score: {player_final_score}")
        print(f"AI's Final Score: {ai_final_score}")

        if player_final_score > ai_final_score:
            print("\nCongratulations! You won!\n")
        elif ai_final_score > player_final_score:
            print("\nBetter luck next time! The AI won.\n")
        else:
            print("\nIt's a draw!\n")

        # Ask to play again
        while True:
            play_again = input("Play another game? (yes/no): ").strip().lower()
            if play_again in ["yes", "y", "no", "n"]:
                break
            print("Invalid input. Please enter 'yes' or 'no'.")
        
        if play_again in ["no", "n"]:
            print("Thanks for playing!")
            break


def main():
    if not os.path.isdir(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)
    models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".pth") and "value" not in f]
    
    if not models:
        print("No playable trained models found in the 'trained_models' directory.")
    else:
        print("Available models to play against:")
        for i, model_name in enumerate(models):
            print(f"  {i + 1}: {model_name}")
        
        try:
            choice = int(input(f"\nEnter the number of the model to play with (1-{len(models)}): "))
            if 1 <= choice <= len(models):
                model_name = models[choice - 1]
                model_path = os.path.join(MODEL_DIR, model_name)
                
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                print(f"Using device: {device}")

                model = load_model(model_path, device)
                
                if model:
                    play_game(model, device)
            else:
                print("Invalid choice.")
        except ValueError:
            print("Invalid input. Please enter a number.")


if __name__ == "__main__":
    main()
