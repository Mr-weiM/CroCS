# CroCS: Zero-Shot Building Change Detection via Asymmetric Vector-Image Contrastive Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**CroCS** (Cross-modal Contrastive Sensing) is a zero-shot building change detection framework that detects building changes using only **historical GIS vector polygons** and a **single current remote sensing image** — no bi-temporal image pairs, no change labels.

![Framework Overview](figures/fig1_overall_architecture.png)

## Key Features

- **Zero-shot inference**: No change labels required at any stage — training or inference
- **Single-temporal**: Only needs the current image + historical vector data (no historical image required)
- **Cross-modal contrastive learning**: Aligns polygon geometry embeddings with per-pixel image embeddings in a shared hyperspherical space
- **Softmax-calibrated matching**: Temperature-scaled softmax with a background class converts similarity scores into interpretable change probabilities
- **State-of-the-art performance**: F1 = 80.01% on WHU, 79.80% on Zhengzhou-CD, surpassing semi-supervised methods while using less supervision

## Table of Contents

- [Installation](#installation)
- [Datasets](#datasets)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
  - [Data Preprocessing](#data-preprocessing)
  - [Training & Inference](#training--inference)

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/crocs.git
cd crocs

# Install dependencies
pip install -e .
```

**Requirements**: Python 3.10+, PyTorch 2.0+, CUDA-capable GPU (recommended).

## Datasets

### WHU Building Dataset

Nadir aerial imagery (0.1–0.3 m GSD) from Christchurch, New Zealand. Building extraction masks serve as the source of historical vector polygons.

| Split | Patches | Description |
|-------|---------|-------------|
| Train | ~4,500 | Model training (no change labels) |
| Val | ~600 | Threshold selection |
| Test | 2,596 | Evaluation |

### Zhengzhou-CD

A self-built dataset of 666 patches (256 × 256, 0.8 m GSD) with PNG images and GeoJSON vector polygons in pixel coordinates. Features training-testing spatial isolation for rigorous cross-domain evaluation.

> **Note**: All datasets require historical building vector polygons (GeoJSON format). Change labels are only used for evaluation, never for training.

**Data download**: https://pan.baidu.com/s/1i1gAuUHt6kflWhdxazlISQ code: c5k6

## Repository Structure

```
crocs/
├── data/                    # Data loading & preprocessing
│   ├── dataset.py           # BuildingChangeDataset class
│   ├── polygon_utils.py     # Polygon rasterization, normalization, geometric features
│   └── augmentation.py      # Geometric & color augmentation
├── utils/                   # Configuration & utilities
│   ├── config.py            # YAML config loader with CLI override
│   ├── logger.py            # Training logger
│   └── training_helpers.py  # Checkpoint management, learning rate scheduling
├── comparison/              # Comparison framework
│   ├── methods/             # 7 comparison methods (CVA, PCA-KMeans, MAD, DCVA, DSFA, FC-EF, S2C)
│   └── scripts/             # Run comparison experiments
├── scripts/                 # Utility scripts
│   ├── preprocess_zhengzhou.py   # Zhengzhou dataset preprocessing
│   ├── visualize.py              # Change detection result visualization
│   ├── visualize_comparison.py   # Multi-method comparison visualization
│   └── select_vis_patches.py     # Patch selection for visualization
├── configs/
│   └── default.yaml         # Default training configuration
└── tools/
    └── raster_to_shp.py     # Raster to shapefile conversion utility
```

> **Note**: The core model implementations (SpatialAdapter, PolygonEncoder, contrastive loss, and soft-matching inference) are currently under active development and will be released upon paper acceptance. In the meantime, all preprocessing, evaluation, and visualization tools are fully available.

## Usage

### Data Preprocessing

**Zhengzhou-CD dataset**:
```bash
python -m crocs.scripts.preprocess_zhengzhou \
    --input_dir /path/to/raw_data \
    --output_dir /path/to/zhengzhou_cd
```

### Training & Inference

The training and inference scripts reference the full CroCS pipeline. Model weights and core modules will be released upon paper acceptance.

```bash
# Training (requires core modules)
python -m crocs.scripts.train --config configs/default.yaml

# Inference (requires core modules)
python -m crocs.scripts.test --config configs/default.yaml --mode find_threshold
```
