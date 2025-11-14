import numpy as np

class YachtEnv:
    def __init__(self):
        self.dice = np.zeros(5, dtype=int)
        self.roll_count = 0
        self.scorecard = {
            "aces": -1, "twos": -1, "threes": -1, "fours": -1, "fives": -1, "sixes": -1,
            "choice": -1, "four_of_a_kind": -1, "full_house": -1,
            "small_straight": -1, "large_straight": -1, "yacht": -1
        }
        self.categories = list(self.scorecard.keys())
        self.bonus_given = False
        self.reset()

    def reset(self):
        self.dice = np.zeros(5, dtype=int)
        self.roll_count = 0
        for category in self.scorecard:
            self.scorecard[category] = -1
        self.bonus_given = False
        self.roll_dice()
        return self._get_state()

    def roll_dice(self, keep_mask=None):
        if keep_mask is None:
            keep_mask = [False] * 5
        if self.roll_count < 3:
            for i in range(5):
                if not keep_mask[i]:
                    self.dice[i] = np.random.randint(1, 7)
            self.roll_count += 1

        self.dice.sort()

        return self.dice

    def get_possible_scores(self):
        scores = {cat: 0 for cat in self.categories}
        counts = np.bincount(self.dice, minlength=7)

        # Upper section
        for i in range(1, 7):
            scores[self.categories[i-1]] = i * counts[i]

        # Lower section
        scores["choice"] = np.sum(self.dice)
        
        if np.any(counts >= 4):
            scores["four_of_a_kind"] = np.sum(self.dice)

        is_three = 3 in counts
        is_two = 2 in counts
        if (is_three and is_two) or np.any(counts >= 5):
            scores["full_house"] = np.sum(self.dice)

        # Straights
        straights = [(1,2,3,4), (2,3,4,5), (3,4,5,6), (1,2,3,4,5), (2,3,4,5,6)]
        dice_set = set(self.dice)
        is_small_straight = any(set(s).issubset(dice_set) for s in straights[:3])
        is_large_straight = any(set(s).issubset(dice_set) for s in straights[3:])
        
        if is_small_straight:
            scores["small_straight"] = 15
        if is_large_straight:
            scores["large_straight"] = 30

        if np.any(counts >= 5):
            scores["yacht"] = 50
            
        return scores

    def score_category(self, category_index):
        category = self.categories[category_index]
        if self.scorecard[category] != -1:
            return -1, True # Invalid move

        possible_scores = self.get_possible_scores()
        score = possible_scores[category]
        self.scorecard[category] = score
        
        self.roll_count = 0
        self.roll_dice()

        done = all(s != -1 for s in self.scorecard.values())
        return score, done

    def _get_state(self):
        # 1. Existing state representation
        dice_one_hot = np.zeros((5, 6), dtype=int)
        for i in range(5):
            if self.dice[i] > 0:
                dice_one_hot[i, self.dice[i]-1] = 1
        
        roll_count_one_hot = np.zeros(3, dtype=int)
        if self.roll_count > 0:
            roll_count_one_hot[self.roll_count-1] = 1

        scorecard_mask = np.array([1 if self.scorecard[c] == -1 else 0 for c in self.categories], dtype=int)

        # 2. Additional features
        # Calculate potential scores for every category using current dice.
        possible_scores_dict = self.get_possible_scores()
        
        # Build the score array following the order in self.categories.
        possible_scores_array = np.array([possible_scores_dict[cat] for cat in self.categories], dtype=float)
        
        # Normalize the scores to keep training stable.
        # Divide by the maximum value (50 points for Yacht) so everything sits between 0 and 1.
        # Choice and Four of a Kind peak at 30, but dividing by 50 is standard here.
        normalized_scores = possible_scores_array / 50.0

        return {
            "dice": dice_one_hot.flatten(),
            "roll_count": roll_count_one_hot,
            "scorecard_mask": scorecard_mask,
            "possible_scores": normalized_scores # Normalized predicted scores
        }

    def get_total_score(self):
        upper_score = sum(self.scorecard[c] for c in self.categories[:6] if self.scorecard[c] != -1)
        bonus = 35 if upper_score >= 63 else 0
        lower_score = sum(self.scorecard[c] for c in self.categories[6:] if self.scorecard[c] != -1)
        return upper_score + bonus + lower_score

    def step(self, action):
        """
        Takes a single integer action.
        - 0-31: Reroll mask.
        - 32-43: Score category index (0-11).
        """
        reward = 0
        done = False
        turn_over = False
        info = {}

        # Reroll Action
        if 0 <= action <= 31:
            if self.roll_count >= 3:
                # Penalize for trying to roll more than 3 times
                return self._get_state(), -10, False, True, {"error": "Max rolls reached"}
            
            keep_mask = [(action >> i) & 1 for i in range(5)]
            self.roll_dice(keep_mask)
            reward = 0 # No reward for rerolling

        # Score Action
        elif 32 <= action <= 43:
            category_index = action - 32
            category_name = self.categories[category_index]
            
            # Check if this category has already been scored
            if self.scorecard[category_name] != -1:
                return self._get_state(), -10, False, True, {"error": "Category already scored"}

            # Calculate current upper score BEFORE this move
            pre_move_upper_score = sum(self.scorecard[c] for c in self.categories[:6] if self.scorecard[c] != -1)
            
            # THE FIX IS HERE: Unpack only two values
            score, done = self.score_category(category_index)
            
            # Award bonus only if it was just achieved
            # This logic correctly calculates the bonus reward when it's earned
            bonus_reward = 0
            if category_index < 6: # Only check for bonus if an upper section category was scored
                new_upper_score = sum(self.scorecard[c] for c in self.categories[:6] if self.scorecard[c] != -1)
                if pre_move_upper_score < 63 and new_upper_score >= 63:
                    bonus_reward = 35
            
            reward = score + bonus_reward
            turn_over = True
        
        else: # Should not happen
            return self._get_state(), -100, True, True, {"error": "Invalid action"}

        state = self._get_state()
        
        if done:
            # Add final total score to info dict if game ends
            info['total_score'] = self.get_total_score()

        # Return state, reward, game_done, turn_over, info
        return state, reward, done, turn_over, info

    def get_state_vector(self):
        state_dict = self._get_state()
        return np.concatenate([
            state_dict["dice"].flatten(),
            state_dict["roll_count"],
            state_dict["scorecard_mask"],
            state_dict["possible_scores"]
        ])

    def get_valid_actions(self):
        valid_actions = []
        # Reroll actions are valid if roll_count < 3
        if self.roll_count < 3:
            valid_actions.extend(range(32)) # All 32 reroll combinations
        
        # Score actions are valid if the category is not yet scored
        for i, category in enumerate(self.categories):
            if self.scorecard[category] == -1:
                valid_actions.append(i + 32)
        return valid_actions
