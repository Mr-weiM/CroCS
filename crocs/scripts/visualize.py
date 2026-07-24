"""变化检测结果可视化。

颜色方案（变化检测论文标准）:
  - 白色: TP（正确检测到的变化）
  - 黑色: TN（正确识别的非变化）
  - 红色: FP（误报）
  - 绿色: FN（漏检）

Usage:
    python -m crocs.scripts.visualize \
        --image_dir data/test/images --vector_dir data/test/vectors \
        --change_dir data/test/changes --sam2_checkpoint sam2.1_hiera_base_plus.pt \
        --sam2_config configs/sam2.1/sam2.1_hiera_b+.yaml \
        --ckpt checkpoints/crocs/crocs_best.pt --threshold 0.48 \
        --num_samples 20 --output_dir visualizations/
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

from crocs.models.polygon_encoder import PolygonEncoder
from crocs.models.sam_encoder import AdaptedSAMEncoder
from crocs.matching.soft_matching import compute_change_score, postprocess_change_map
from crocs.data.dataset import BuildingChangeDataset, collate_fn
from crocs.utils.config import load_config
from torch.utils.data import DataLoader


def load_model(sam2_checkpoint, sam2_config, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    poly_encoder = PolygonEncoder().to(device)
    sam_encoder = AdaptedSAMEncoder(
        sam2_checkpoint=sam2_checkpoint,
        sam2_config=sam2_config,
        no_adapter=ckpt.get("no_adapter", False),
        no_fpn=ckpt.get("no_fpn", False),
    ).to(device)

    poly_encoder.load_state_dict(ckpt["poly_encoder"])
    if "sam_encoder" in ckpt:
        sam_encoder.load_state_dict(ckpt["sam_encoder"], strict=False)
    else:
        raise RuntimeError(
            "Checkpoint is in old adapter format (pre-SpatialAdapter). "
            "Please re-train with the current code."
        )

    poly_encoder.eval()
    sam_encoder.eval()
    return poly_encoder, sam_encoder


def make_color_map(binary_pred, gt):
    """生成颜色编码的变化检测图。

    颜色方案:
      TP: 白色  (真变化，正确检测)
      TN: 黑色  (无变化，正确识别)
      FP: 红色  (假变化，误报)
      FN: 绿色  (漏检)

    Returns:
        (H, W, 3) uint8 RGB image
    """
    H, W = binary_pred.shape
    pred = binary_pred.bool()
    target = gt.bool()

    tp = pred & target
    fp = pred & ~target
    fn = ~pred & target

    result = np.zeros((H, W, 3), dtype=np.uint8)

    # FP: 红色
    result[fp.numpy()] = [255, 0, 0]

    # FN: 绿色
    result[fn.numpy()] = [0, 255, 0]

    # TP: 白色
    result[tp.numpy()] = [255, 255, 255]

    return result


def main():
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).parent.parent.parent
    default_config = str(project_root / "configs" / "default.yaml")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--image_dir", default=None)
    parser.add_argument("--vector_dir", default=None)
    parser.add_argument("--change_dir", default=None)
    parser.add_argument("--sam2_checkpoint", default=None, help="SAM2 Hiera checkpoint (.pt)")
    parser.add_argument("--sam2_config", default=None, help="SAM2 Hiera config YAML")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--threshold", type=float, default=0.48)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--output_dir", default="visualizations")
    args_raw = parser.parse_args()

    cfg = load_config(args_raw.config) if Path(args_raw.config).exists() else {}

    image_dir = args_raw.image_dir
    vector_dir = args_raw.vector_dir
    change_dir = args_raw.change_dir
    sam2_ckpt = args_raw.sam2_checkpoint
    sam2_config = args_raw.sam2_config
    ckpt_path = args_raw.ckpt

    if image_dir is None and cfg:
        image_dir = cfg.get("data", {}).get("test", {}).get("image_dir")
    if vector_dir is None and cfg:
        vector_dir = cfg.get("data", {}).get("test", {}).get("vector_dir")
    if change_dir is None and cfg:
        change_dir = cfg.get("data", {}).get("change", {}).get("test_dir")
    if sam2_ckpt is None and cfg:
        sam2_ckpt = cfg.get("sam2", {}).get("checkpoint")
    if sam2_config is None and cfg:
        sam2_config = cfg.get("sam2", {}).get("config",
                        "configs/sam2.1/sam2.1_hiera_b+.yaml")
    if ckpt_path is None and cfg:
        ckpt_path = cfg.get("stage1", {}).get("output_dir", "checkpoints/crocs") + "/crocs_best.pt"

    assert image_dir and vector_dir and change_dir, "image_dir, vector_dir, change_dir required"
    assert sam2_ckpt, "sam2_checkpoint required"

    output_dir = Path(args_raw.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    poly_encoder, sam_encoder = load_model(sam2_ckpt, sam2_config, ckpt_path, device)

    dataset = BuildingChangeDataset(
        image_dir=image_dir, vector_dir=vector_dir, change_dir=change_dir,
    )
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

    threshold = args_raw.threshold
    num_samples = args_raw.num_samples

    # 第一遍：跑所有 patch，记录 F1 和结果
    records = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Running inference"):
            images = batch["image"].to(device)
            hist_masks = batch["hist_mask"].to(device)
            owner_maps = batch["owner_map"].to(device)

            F_proj, seg_prob = sam_encoder(images)

            for b in range(images.shape[0]):
                M = len(batch["polygons"][b])

                F_proj_b = F_proj[b].permute(1, 2, 0)
                seg_prob_b = seg_prob[b].permute(1, 2, 0)
                hist_mask_b = hist_masks[b]
                owner_map_b = owner_maps[b]

                if M > 0:
                    z_p = poly_encoder(batch["polygons_preprocessed"][b])
                    score_d, score_a = compute_change_score(
                        z_p, F_proj_b, seg_prob_b, hist_mask_b, owner_map_b,
                        return_both=True,
                    )
                else:
                    score_d = torch.zeros(128, 128, 1, device=device)
                    score_a = seg_prob_b * (1 - hist_mask_b)

                img_h, img_w = batch["change_gt"][b].shape[1:]  # 256 or 512

                sd_up = F.interpolate(
                    score_d.permute(2, 0, 1).unsqueeze(0),
                    size=(img_h, img_w), mode="bilinear",
                ).squeeze()
                sa_up = F.interpolate(
                    score_a.permute(2, 0, 1).unsqueeze(0),
                    size=(img_h, img_w), mode="bilinear",
                ).squeeze()
                hm_up = F.interpolate(
                    hist_mask_b.squeeze(-1).unsqueeze(0).unsqueeze(0).float(),
                    size=(img_h, img_w), mode="nearest",
                ).squeeze()

                # 2D binary prediction
                pred_2d = torch.maximum(
                    (sa_up >= threshold).float() * (1 - hm_up),
                    (sd_up >= threshold).float() * hm_up,
                )
                binary = postprocess_change_map(
                    pred_2d, 0.5,
                    median_kernel=3, morph_close_kernel=3, morph_close_iter=1,
                )

                gt = batch["change_gt"][b].squeeze(0).to(device)
                image_np = images[b].cpu().permute(1, 2, 0).numpy()
                image_np = (image_np * 255).clip(0, 255).astype(np.uint8)

                # 计算每张图 F1
                pred_bool = binary.bool()
                gt_bool = gt.bool()
                tp = (pred_bool & gt_bool).sum().float()
                fp = (pred_bool & ~gt_bool).sum().float()
                fn = (~pred_bool & gt_bool).sum().float()
                f1 = (2 * tp / (2 * tp + fp + fn + 1e-8)).item()

                records.append({
                    "patch_id": batch["patch_id"][b],
                    "f1": f1,
                    "tp": tp.item(),
                    "fp": fp.item(),
                    "fn": fn.item(),
                    "image_np": image_np,
                    "binary": binary.bool().cpu(),
                    "gt": gt.bool().cpu(),
                })

    # 按 F1 降序排列，取前 N
    records.sort(key=lambda r: r["f1"], reverse=True)
    top_records = records[:num_samples]

    print(f"Total patches with GT: {len(records)}")
    print(f"Top {num_samples} F1 range: {top_records[-1]['f1']:.4f} ~ {top_records[0]['f1']:.4f}")

    # 生成可视化
    for i, rec in enumerate(top_records):
        color_map = make_color_map(rec["binary"], rec["gt"])

        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.imshow(color_map)
        ax.axis("off")

        fname = output_dir / f"{i + 1:02d}_{rec['patch_id']}_F1{rec['f1']:.3f}.png"
        fig.savefig(str(fname), dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    print(f"Saved {num_samples} visualizations to {output_dir}/")


if __name__ == "__main__":
    main()
