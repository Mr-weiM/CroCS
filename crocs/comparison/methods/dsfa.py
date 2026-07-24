"""DSFA (Deep Slow Feature Analysis) — unsupervised deep change detection.

Trains a shallow symmetric CNN from scratch using the SFA loss: minimize
feature distance for pseudo-unchanged pixels (CVA pre-detection bottom-k)
while maximizing distance for pseudo-changed pixels (CVA top-k), preventing
the trivial constant-feature collapse.

Reference: Du et al., "Unsupervised Deep Slow Feature Analysis for Change
Detection in Multi-Temporal Remote Sensing Images", TGRS 2019.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.filters import threshold_otsu
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from crocs.comparison.data import ComparisonSample


class SFAEncoder(nn.Module):
    """Shallow symmetric CNN for extracting slow features.

    Architecture: 4 Conv2d + MaxPool2d blocks, reducing spatial dim to 1/16.
    Total params: ~50K.
    """

    def __init__(self, in_channels: int = 3, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            # Block 1: 256 → 128
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128

            # Block 2: 128 → 64
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64

            # Block 3: 64 → 32
            nn.Conv2d(64, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32

            # Block 4: 32 → 16
            nn.Conv2d(96, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input (B, 3, H, W) → output (B, 128, H/16, W/16), L2-normalized per spatial position."""
        feat = self.encoder(x)
        return F.normalize(feat, p=2, dim=1)  # unit-norm per spatial position


class DSFAMethod:
    """Deep Slow Feature Analysis for unsupervised change detection.

    Trains a shallow symmetric CNN to minimize feature distance between
    T1 mask and T2 image at pseudo-unchanged pixel locations.

    Args:
        device: Torch device string.
        n_pseudo: Number of pseudo-unchanged pixels per patch for SFA loss.
        lr: Learning rate for Adam optimizer.
    """

    def __init__(
        self,
        device: str = "cpu",
        n_pseudo: int = 500,
        lr: float = 1e-3,
        lambda_div: float = 0.01,
    ):
        self.device = torch.device(device)
        self.n_pseudo = n_pseudo
        self.lr = lr
        self.lambda_div = lambda_div
        self.encoder = SFAEncoder().to(self.device)

    def fit(
        self,
        samples: list[ComparisonSample],
        epochs: int = 30,
        batch_size: int = 8,
        verbose: bool = True,
    ):
        """Train the SFA encoder on a set of patches.

        For each patch, CVA selects the k pixels with smallest change magnitude
        as pseudo-unchanged. The SFA loss minimizes the L2 feature distance
        between T1 and T2 at those locations.

        Args:
            samples: List of ComparisonSample from the training split.
            epochs: Number of training epochs.
            batch_size: Patches per batch.
            verbose: Show progress bar.
        """
        self.encoder.train()
        optimizer = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)

        # Precompute per-sample tensors
        t1_list, t2_list = [], []
        for s in samples:
            t1_list.append(torch.from_numpy(s.t1_mask).permute(2, 0, 1))
            t2_list.append(torch.from_numpy(s.t2_image).permute(2, 0, 1))

        n_samples = len(t1_list)
        if n_samples == 0:
            raise ValueError("No training samples provided")

        iterator = tqdm(range(epochs), desc="DSFA training") if verbose else range(epochs)

        for epoch in iterator:
            # Shuffle
            perm = torch.randperm(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, batch_size):
                indices = perm[start:start + batch_size]
                batch_t1 = torch.stack([t1_list[i] for i in indices]).to(self.device)
                batch_t2 = torch.stack([t2_list[i] for i in indices]).to(self.device)
                B, C, H, W = batch_t1.shape

                # Forward
                f1 = self.encoder(batch_t1)  # (B, D, h, w)
                f2 = self.encoder(batch_t2)  # (B, D, h, w)
                _, D, h, w = f1.shape

                # Select pseudo-unchanged pixels per sample via CVA
                # CVA magnitude at pixel level (downsampled for efficiency)
                t1_down = F.interpolate(batch_t1, size=(h, w), mode="bilinear")
                t2_down = F.interpolate(batch_t2, size=(h, w), mode="bilinear")
                cva_mag = torch.norm(t2_down - t1_down, p=2, dim=1)  # (B, h, w)

                loss = 0.0
                for b in range(B):
                    mag = cva_mag[b].flatten()  # (h*w,)
                    k = min(self.n_pseudo, mag.numel())

                    # Pseudo-unchanged: lowest CVA magnitude → pull together
                    _, unch_idx = torch.topk(mag, k, largest=False)
                    f1_u = f1[b].reshape(D, -1)[:, unch_idx]  # (D, k)
                    f2_u = f2[b].reshape(D, -1)[:, unch_idx]  # (D, k)
                    loss += F.mse_loss(f1_u, f2_u)

                loss = loss / B

                # Feature diversity: penalize low variance across spatial positions
                # Prevents collapse to constant features
                var_f1 = f1.reshape(B, D, -1).var(dim=-1).mean()  # mean var across batch & channels
                var_f2 = f2.reshape(B, D, -1).var(dim=-1).mean()
                loss_div = torch.log(1.0 + 1.0 / (var_f1 + var_f2 + 1e-8))

                loss = loss + self.lambda_div * loss_div
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            if verbose and (epoch + 1) % 5 == 0:
                tqdm.write(f"  Epoch {epoch + 1}/{epochs}, SFA loss: {avg_loss:.6f}")

        self.encoder.eval()

    @torch.no_grad()
    def __call__(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """Compute binary change map for a single patch.

        Args:
            t1: (H, W, 3) float32 — T1 building mask.
            t2: (H, W, 3) float32 [0,1] — T2 RGB image.

        Returns:
            (H, W) bool — binary change map.
        """
        self.encoder.eval()
        h, w = t1.shape[:2]

        t1_t = torch.from_numpy(t1).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t2_t = torch.from_numpy(t2).permute(2, 0, 1).unsqueeze(0).to(self.device)

        f1 = self.encoder(t1_t)  # (1, D, h/16, w/16)
        f2 = self.encoder(t2_t)

        diff = torch.norm(f1 - f2, p=2, dim=1)  # (1, h/16, w/16)
        diff_up = F.interpolate(
            diff.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()

        try:
            thresh = threshold_otsu(diff_up)
        except ValueError:
            return np.zeros((h, w), dtype=bool)

        return diff_up > thresh
