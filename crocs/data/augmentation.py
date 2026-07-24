import random
import torch


def geometric_augment(
    image: torch.Tensor,
    polygons: list[torch.Tensor],
    p_flip_h: float = 0.5,
    p_flip_v: float = 0.5,
    p_rot90: float = 0.5,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Apply random geometric augmentations to image and polygons synchronously.

    Args:
        image: (C, H, W) tensor in [0, 1]
        polygons: list of (N_i, 2) tensors, coordinates in [0, canvas_size)
        p_flip_h: probability of horizontal flip
        p_flip_v: probability of vertical flip
        p_rot90: probability of 90° rotation

    Returns:
        (augmented_image, augmented_polygons)
    """
    _, H, W = image.shape

    if random.random() < p_flip_h:
        image = torch.flip(image, dims=[2])
        polygons = [
            torch.stack([W - poly[:, 0], poly[:, 1]], dim=1) for poly in polygons
        ]

    if random.random() < p_flip_v:
        image = torch.flip(image, dims=[1])
        polygons = [
            torch.stack([poly[:, 0], H - poly[:, 1]], dim=1) for poly in polygons
        ]

    if random.random() < p_rot90:
        k = random.choice([1, 3])
        image = torch.rot90(image, k, dims=[1, 2])
        for _ in range(k):
            polygons = [
                torch.stack([poly[:, 1], W - poly[:, 0]], dim=1) for poly in polygons
            ]

    return image, polygons


def color_augment(
    image: torch.Tensor,
    brightness: float = 0.1,
    contrast: float = 0.1,
) -> torch.Tensor:
    """Apply random color jitter to image.

    Args:
        image: (C, H, W) tensor in [0, 1]
        brightness: max brightness shift factor
        contrast: max contrast shift factor

    Returns:
        augmented image tensor, clamped to [0, 1]
    """
    if random.random() < 0.5:
        factor = 1.0 + (random.random() * 2 - 1) * brightness
        image = image * factor

    if random.random() < 0.5:
        mean = image.mean(dim=[1, 2], keepdim=True)
        factor = 1.0 + (random.random() * 2 - 1) * contrast
        image = (image - mean) * factor + mean

    return image.clamp(0, 1)
