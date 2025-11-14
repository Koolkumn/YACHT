import torch
import torch.nn as nn
import torch.nn.functional as F

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, num_reroll_actions, num_score_actions, hidden_dim=256, dropout_rate=0.2):
        super(PolicyNetwork, self).__init__()
        self.num_actions = num_reroll_actions + num_score_actions

        # --- Input layer ---
        self.input_layer = nn.Linear(state_dim, hidden_dim)
        self.ln_in = nn.LayerNorm(hidden_dim)

        # --- Residual block ---
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln1 = nn.LayerNorm(hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln2 = nn.LayerNorm(hidden_dim)
        
        # --- Output layer (action head) ---
        self.action_head = nn.Linear(hidden_dim, self.num_actions)
        
        # --- Dropout ---
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, state):
        # LayerNorm does not require reshaping; keep as-is for clarity
        if state.dim() == 1:
            state = state.unsqueeze(0)
            
        # Pass through input layer
        x = F.relu(self.ln_in(self.input_layer(state))) # self.bn_in -> self.ln_in
        x = self.dropout(x)
        
        # --- Residual block ---
        residual = x
        out = F.relu(self.res_ln1(self.res_fc1(x))) # self.res_bn1 -> self.res_ln1
        out = self.dropout(out)
        out = self.res_ln2(self.res_fc2(out)) # self.res_bn2 -> self.res_ln2
        out += residual
        x = F.relu(out)
        
        # Output layer
        action_logits = self.action_head(x)
        
        return action_logits

class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=256, dropout_rate=0.2):
        super(ValueNetwork, self).__init__()

        # --- Input layer ---
        self.input_layer = nn.Linear(state_dim, hidden_dim)
        self.ln_in = nn.LayerNorm(hidden_dim)

        # --- Residual block ---
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln1 = nn.LayerNorm(hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_ln2 = nn.LayerNorm(hidden_dim)
        
        # --- Output layer (value head) ---
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # --- Dropout ---
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
            
        # Pass through input layer
        x = F.relu(self.ln_in(self.input_layer(state)))
        x = self.dropout(x)
        
        # --- Residual block ---
        residual = x
        out = F.relu(self.res_ln1(self.res_fc1(x)))
        out = self.dropout(out)
        out = self.res_ln2(self.res_fc2(out))
        out += residual
        x = F.relu(out)
        
        # Output layer
        state_value = self.value_head(x)
        
        return state_value
