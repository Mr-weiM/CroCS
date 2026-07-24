"""FC-EF (Fully Convolutional Early Fusion) — supervised change detection.

Trains a U-Net on concatenated T1 mask + T2 image with change labels.
Requires change annotations for training (WHU dataset).

Reference: Daudt et al., "Fully convolutional siamese networks for change
detection", ICIP 2018.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Import the original FC-EF model
_FC_EF_ROOT = Path(__file__).resolve().parents[3] / "fully_convolutional_change_detection-master"
if str(_FC_EF_ROOT) not in sys.path:
    sys.path.insert(0, str(_FC_EF_ROOT))
from unet import Unet

from crocs.comparison.data import ComparisonSample, build_t1_mask, load_image, load_change_gt
from crocs.comparison.data import load_split_samples
from crocs.comparison.evaluate import MetricsAccumulator


class FCEFDataset(Dataset):
    """Dataset for FC-EF training/evaluation.

    Each item: (t1_mask, t2_image, change_label) as float32 tensors.
    """

    def __init__(self, samples: list[ComparisonSample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        t1 = torch.from_numpy(s.t1_mask).permute(2, 0, 1).float()  # (3, H, W)
        t2 = torch.from_numpy(s.t2_image).permute(2, 0, 1).float()  # (3, H, W)
        gt = torch.from_numpy(s.change_gt).long()  # (H, W) int64
        return t1, t2, gt


def train_fc_ef(
    train_samples: list[ComparisonSample],
    val_samples: list[ComparisonSample],
    device: str = "cuda",
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    save_path: str | None = None,
) -> nn.Module:
    """Train FC-EF on samples with change labels.

    Args:
        train_samples: Training patches with change ground truth.
        val_samples: Validation patches.
        device: "cuda" or "cpu".
        epochs: Number of training epochs.
        batch_size: Batch size.
        lr: Learning rate.

    Returns:
        Trained FC-EF model in eval mode.
    """
    train_ds = FCEFDataset(train_samples)
    val_ds = FCEFDataset(val_samples)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Compute class weights for imbalance
    change_pixels = 0
    total_pixels = 0
    for s in train_samples:
        gt = s.change_gt
        change_pixels += int((gt > 0).sum())
        total_pixels += gt.size
    w_change = total_pixels / (2 * max(change_pixels, 1))
    w_unchanged = total_pixels / (2 * max(total_pixels - change_pixels, 1))
    weights = torch.tensor([w_unchanged, w_change], device=device)

    model = Unet(input_nbr=6, label_nbr=2).to(device)
    criterion = nn.NLLLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = 0.0
    best_state = None

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for t1, t2, gt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            t1, t2, gt = t1.to(device), t2.to(device), gt.to(device)
            optimizer.zero_grad()
            out = model(t1, t2)  # (B, 2, H, W) log-softmax
            loss = criterion(out, gt)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validation
        model.eval()
        acc = MetricsAccumulator()
        with torch.no_grad():
            for t1, t2, gt in val_loader:
                t1, t2, gt = t1.to(device), t2.to(device), gt.to(device)
                out = model(t1, t2)
                pred = out.argmax(dim=1).cpu().numpy()  # (B, H, W) {0,1}
                for b in range(len(pred)):
                    acc.update(pred[b], gt[b].cpu().numpy())

        metrics = acc.compute()
        val_f1 = metrics["f1"]
        print(f"  Epoch {epoch+1}: train_loss={train_loss:.4f}, val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    print(f"Best val F1: {best_val_f1:.4f}")

    # Save checkpoint
    if save_path:
        torch.save(best_state, save_path)
        print(f"Model saved to {save_path}")
    return model


def evaluate_fc_ef(
    model: nn.Module,
    samples: list[ComparisonSample],
    device: str = "cuda",
    batch_size: int = 16,
) -> dict:
    """Evaluate trained FC-EF on a list of samples.

    Args:
        model: Trained FC-EF model.
        samples: Test samples with change ground truth.
        device: "cuda" or "cpu".
        batch_size: Batch size.

    Returns:
        Dict with precision, recall, f1, iou, oa.
    """
    ds = FCEFDataset(samples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    acc = MetricsAccumulator()
    with torch.no_grad():
        for t1, t2, gt in tqdm(loader, desc="Evaluating"):
            t1, t2, gt = t1.to(device), t2.to(device), gt.to(device)
            out = model(t1, t2)
            pred = out.argmax(dim=1).cpu().numpy()
            for b in range(len(pred)):
                acc.update(pred[b], gt[b].cpu().numpy())

    return acc.compute()


def _load_labeled_samples(image_dir: str, vector_dir: str, change_dir: str,
                          max_patches: int | None = None) -> list[ComparisonSample]:
    """Load samples with change labels, filtering to labeled-only patches."""
    samples = load_split_samples(image_dir, vector_dir, change_dir, max_patches)
    return [s for s in samples if s.change_gt is not None]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train and evaluate FC-EF")
    parser.add_argument("--train_image_dir", type=str, required=True)
    parser.add_argument("--train_vector_dir", type=str, required=True)
    parser.add_argument("--train_change_dir", type=str, required=True)
    parser.add_argument("--val_image_dir", type=str, required=True)
    parser.add_argument("--val_vector_dir", type=str, required=True)
    parser.add_argument("--val_change_dir", type=str, required=True)
    parser.add_argument("--test_image_dir", type=str, default=None)
    parser.add_argument("--test_vector_dir", type=str, default=None)
    parser.add_argument("--test_change_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Path to save best model checkpoint")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load training data
    print("Loading training data...")
    train_samples = _load_labeled_samples(
        args.train_image_dir, args.train_vector_dir, args.train_change_dir)
    val_samples = load_split_samples(
        args.val_image_dir, args.val_vector_dir, args.val_change_dir)
    print(f"  Train: {len(train_samples)} patches, Val: {len(val_samples)} patches")

    # Train
    print("Training FC-EF...")
    model = train_fc_ef(train_samples, val_samples, device=device,
                        epochs=args.epochs, batch_size=args.batch_size,
                        lr=args.lr, save_path=args.save_path)

    # Evaluate on val
    val_metrics = evaluate_fc_ef(model, val_samples, device=device)
    print(f"\nValidation: F1={val_metrics['f1']:.4f}, IoU={val_metrics['iou']:.4f}, "
          f"OA={val_metrics['oa']:.4f}")

    # Evaluate on test (if provided)
    if args.test_image_dir:
        print("\nLoading test data...")
        test_samples = load_split_samples(
            args.test_image_dir, args.test_vector_dir, args.test_change_dir)
        print(f"  Test: {len(test_samples)} patches")
        test_metrics = evaluate_fc_ef(model, test_samples, device=device)
        print(f"Test: Prec={test_metrics['precision']:.4f}, Rec={test_metrics['recall']:.4f}, "
              f"F1={test_metrics['f1']:.4f}, IoU={test_metrics['iou']:.4f}, "
              f"OA={test_metrics['oa']:.4f}")


if __name__ == "__main__":
    main()
