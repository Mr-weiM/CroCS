"""DCVA (Deep Change Vector Analysis) — unsupervised deep change detection.

Uses ResNet-18 features + Change Vector Analysis. No training required.
Weights are randomly initialized (no ImageNet pre-training) to avoid negative
transfer from natural-image features to binary building masks.

Reference: Saha et al., "Unsupervised Deep Change Vector Analysis for
Multiple Change Detection in VHR Images", TGRS 2019.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.filters import threshold_otsu


class DCVAMethod:
    """Deep Change Vector Analysis with ResNet-18 backbone.

    Extracts features from both T1 mask and T2 image using a frozen
    ImageNet-pretrained ResNet-18 (up to layer3), computes per-pixel
    feature difference magnitude, and thresholds with Otsu.

    Args:
        device: Torch device string ("cpu" or "cuda").
    """

    def __init__(self, device: str = "cpu"):
        from torchvision.models import resnet18

        self.device = torch.device(device)

        # Random weights — no ImageNet pre-training (avoids negative transfer
        # from natural-image features to binary building mask input).
        resnet = resnet18(weights=None)
        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
        ).to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def __call__(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """Compute binary change map for a single patch.

        Args:
            t1: (H, W, 3) float32 — T1 building mask (3-channel replica).
            t2: (H, W, 3) float32 [0,1] — T2 RGB image.

        Returns:
            (H, W) bool — binary change map.
        """
        h, w = t1.shape[:2]

        # Convert to BCHW tensors, normalize to ImageNet stats
        t1_t = self._to_tensor(t1)
        t2_t = self._to_tensor(t2)

        # Extract features: (1, 256, H/16, W/16)
        f1 = self.backbone(t1_t)
        f2 = self.backbone(t2_t)

        # L2 difference magnitude per spatial position
        diff = torch.norm(f1 - f2, p=2, dim=1)  # (1, H/16, W/16)

        # Bilinear upsample to original resolution
        diff_up = F.interpolate(
            diff.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()

        # Otsu threshold
        try:
            thresh = threshold_otsu(diff_up)
        except ValueError:
            return np.zeros((h, w), dtype=bool)

        return diff_up > thresh

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert (H,W,3) float32 [0,1] → (1,3,H,W) normalized tensor."""
        t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        # Simple mean/std normalization (maps [0,1] to [-1,1])
        t = (t - 0.5) / 0.5
        return t
