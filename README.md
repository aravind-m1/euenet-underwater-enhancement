# EUENET — Edge-Guided Attention Network for Underwater Image Enhancement

A lightweight **TensorFlow/Keras** model for underwater image enhancement, trained and evaluated on the [UIEB](https://li-chongyi.github.io/proj_benchmark.html) benchmark.

## Model overview

EUENET combines three core blocks:

| Block | Role |
|-------|------|
| **SGFB** | Sobel-guided fusion for edge-aware encoding |
| **DSLKM** | Depthwise separable large-kernel module (`13×9×5`) |
| **MEISM** | Multi-scale edge integration at scales `[3, 6]` |

Training uses **L1 + SSIM** loss and **AdamW** (`lr=1e-4`, `weight_decay=1e-5`) for 200 epochs on UIEB (562 train / 242 validation pairs).

## Results (UIEB validation, 242 images)

| Metric | Value |
|--------|-------|
| PSNR | **22.15** |
| SSIM | **0.8907** |
| MSE | **0.00789** |
| MAE | **0.06656** |

Per-image metrics are in [`results/metrics_eval.txt`](results/metrics_eval.txt). All 242 enhanced outputs are in [`results/enhanced_results/`](results/enhanced_results/).

## Repository layout

```
euenet-underwater-enhancement/
├── euenet/
│   ├── model.py       # Architecture (EUENet_Slimmed)
│   ├── data.py        # UIEB data pipeline
│   ├── train.py       # Training script
│   └── evaluate.py    # Inference + metrics
├── checkpoints/
│   └── unet_best.keras
├── results/
│   ├── metrics_eval.txt
│   └── enhanced_results/   # pred_0562.png … pred_0803.png
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

## Training

Place the UIEB dataset so the root contains `trainA`, `trainB`, `valA`, and `valB` folders, then run:

```bash
python -m euenet.train --data-dir /path/to/UIEB --checkpoint-dir checkpoints --epochs 200
```

## Evaluation / inference

```bash
python -m euenet.evaluate --data-dir /path/to/UIEB --checkpoint checkpoints/unet_best.keras --output-dir results
```

To reproduce the bundled results, use the provided checkpoint and validation split; enhanced images are already saved under `results/enhanced_results/`.

## Comparison with base paper (summary)

| Aspect | Base paper | This model |
|--------|------------|------------|
| Framework | PyTorch | TensorFlow/Keras |
| Loss | L1 + VGG + LPIPS | L1 + SSIM |
| Optimizer | SGD | AdamW |
| Model size | ~309 MB | ~33 MB checkpoint |

## Citation

If you use this code or weights, please cite the UIEB benchmark and acknowledge this implementation.

## License

Research and educational use. UIEB dataset terms apply separately when downloading the dataset for training.
