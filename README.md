Crop Leaf Disease — Training & Evaluation
=======================================

Overview
--------
This repository trains and evaluates `RBNet` variants for crop disease classification (wheat, cotton). Implementations include CBAM attention and a lightweight CNN-Transformer hybrid block.

Quick setup
-----------
Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Run training (example):

```bash
python -m training.train --crop wheat --model rbnet_cbam_hybrid --epochs 25 --batch_size 16
```

Run testing (example):

```bash
python -m training.test --crop wheat --model rbnet_cbam_hybrid
```

Notes & recommendations
-----------------------
- For reproducibility the training script accepts `--seed` and sets deterministic cuDNN flags.
- TensorBoard logging is used when available; logs are written to `results/logs/`.
- Checkpoints and metrics are saved under `results/`.
- On Windows the dataloader `num_workers` may need to be `0`. Pass `--num_workers 0` if you encounter dataloader worker errors.

Next improvements for an IEEE-standard submission
------------------------------------------------
- Add `configs/` (YAML) for experiment definitions and scripts to run grid ablations.
- Add experiment tracking (Weights & Biases) and automatic script to collect multiple-run stats.
- Implement Grad-CAM visualizations and class-wise ROC/PR curves.
- Add a `notebooks/` demo showing dataset samples, training curves, and Grad-CAMs.

License
-------
Add your preferred license here.
