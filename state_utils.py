import torch

def state_dict_to_tensor(state_dict, device, add_batch_dim=True):
    """Convert YachtEnv state dict into a single tensor."""
    parts = [
        torch.tensor(state_dict["dice"], dtype=torch.float32, device=device),
        torch.tensor(state_dict["roll_count"], dtype=torch.float32, device=device),
        torch.tensor(state_dict["scorecard_mask"], dtype=torch.float32, device=device),
        torch.tensor(state_dict["possible_scores"], dtype=torch.float32, device=device),
    ]
    tensor = torch.cat(parts)
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor
