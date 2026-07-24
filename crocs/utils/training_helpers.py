import torch


def build_pos_mask(
    owner_map: torch.Tensor, M: int, H: int, W: int
) -> torch.Tensor:
    """Build positive-sample mask from owner_map.

    Args:
        owner_map: (H, W) tensor with values -1..M-1
        M: number of polygons
        H, W: feature map dimensions

    Returns:
        pos_mask: (M, N) boolean tensor, N = H*W
    """
    flat = owner_map.flatten() + 1  # (N,) -1→0, 0..M-1→1..M
    flat.clamp_(min=0)
    pos_mask = torch.nn.functional.one_hot(flat.long(), M + 1)[:, 1:].T.bool()
    return pos_mask
