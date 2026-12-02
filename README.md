# Hybrid CNN–ViT for Autism Spectrum Disorder Detection

Research project at NIT Calicut (M.Tech, CSE – AI & Data Analytics). It screens for ASD from children's facial images with a **hybrid CNN + Vision Transformer** model. A **cross-attention module** fuses the two branches. A **dual explainability** module shows which face regions each prediction relied on, using Grad-CAM for the CNN branch and Attention Rollout for the ViT branch.

> **Team:** Ansika Kundu, Jayati Paul, Marri Varsha, Tiwari Ajit Abhay — Dept. of CSE, NIT Calicut.
> This is a research prototype, not a diagnostic tool.

## Results

We compared five CNN backbones inside the same hybrid pipeline. Results are on the held-out test set (300 images, 150 per class):

| CNN backbone (+ ViT-Small/16) | Epochs | Accuracy | F1 | Precision | Recall | Specificity | AUC-ROC |
|---|---|---|---|---|---|---|---|
| **ResNet-50** | 30 | **0.8467** | **0.8477** | 0.8421 | **0.8533** | 0.8400 | **0.9128** |
| Xception | 15 | 0.8333 | 0.8264 | 0.8623 | 0.7933 | 0.8733 | 0.8977 |
| MobileNet-V3-Large | 30 | 0.8267 | 0.8143 | 0.8769 | 0.7600 | 0.8933 | 0.9088 |
| EfficientNet-B3 | 30 | 0.8000 | 0.7794 | 0.8689 | 0.7067 | 0.8933 | 0.8904 |
| ResNet-34 | 30 | 0.7967 | 0.7973 | 0.7947 | 0.8000 | 0.7933 | 0.8795 |

**Best result: ResNet-50 + ViT reached 84.67% accuracy and 0.91 AUC-ROC.**

**Explainability findings (16 test samples per model):**
- MobileNet-V3 and EfficientNet-B3 hybrids focused on clinically relevant mid-face regions (around the eyes and nasal bridge).
- ResNet and Xception hybrids often looked at forehead or skin texture instead.
- Some models made wrong predictions with high confidence, up to 96% for ResNet-50. This shows that accuracy alone isn't enough for a screening tool: confidence calibration and saliency checks should be reported alongside it.

## Architecture

```
Input face (3×224×224)
   ├── CNN branch (ResNet-50 / ResNet-34 / Xception / EfficientNet-B3 / MobileNet-V3)
   │      → projection → 512-d   (local texture features)
   └── ViT branch (ViT-Small/16, timm)
          → [CLS] projection → 512-d   (global facial structure)
                    │
     Bidirectional cross-attention fusion  ← novel component
     (CNN queries ViT features, ViT queries CNN features)
                    │
           256-d fused vector → Dropout → Linear → ASD / non-ASD
```

**Training:** two phases.
1. Warm-up: backbones frozen, only the fusion module and head are trained.
2. Full fine-tuning: all layers are trained.

It uses AdamW, cosine learning-rate schedule, focal loss, gradient clipping and a weighted sampler.

**Explainability:**
- **Grad-CAM** on the CNN's last convolutional layer, for local evidence
- **Attention Rollout** across all ViT layers, for global evidence

Both are shown side by side for each test image.

## Data

The images are **not included** in this repo. Use these public datasets:
1. Piosenka Autism Image Dataset — R. C. Contreras, Zenodo (2025), doi:10.5281/zenodo.14890016
2. ASD Detection using Facial Traits (DFDK) — Thillaikarasi & Kumaresan, Mendeley Data V2 (2025), doi:10.17632/f9dycfvwbt.2

Faces were detected with MTCNN, aligned and augmented before training: rotation ±15°, horizontal flip, scaling, and brightness/contrast changes. This repo starts **after** augmentation and expects:

```
data/augmented/
    autistic/*.jpg
    control/*.jpg
```

## How to run

```bash
pip install -r requirements.txt

python main.py --config config.yaml            # train + evaluate + explain
python main.py --eval-only    --checkpoint outputs/checkpoints/checkpoint_best.pt
python main.py --explain-only --checkpoint outputs/checkpoints/checkpoint_best.pt
python predict.py --image path/to/face.jpg --checkpoint outputs/checkpoints/checkpoint_best.pt
```

Choose the backbone with `model.cnn_backbone` in `config.yaml`: `resnet50`, `resnet34`, `xception`, `efficientnet_b3` or `mobilenet_v3_large`. Set `model.fusion_type` to `attention`, `concat` or `add` to compare fusion methods.

**Outputs:**
- `outputs/checkpoints/`: model checkpoints
- `outputs/evaluation/`: metrics.json, confusion matrix, ROC and PR curves, training curves
- `outputs/explanations/`: original | Grad-CAM | Attention Rollout panels
- TensorBoard logs in `outputs/logs/`

## Repository layout

```
├── config.yaml          # all hyperparameters
├── main.py              # pipeline entry point
├── dataset.py           # data loading and transforms
├── trainer.py           # two-phase training loop
├── evaluation.py        # metrics and plots
├── explainability.py    # Grad-CAM + Attention Rollout
├── predict.py           # single-image inference
└── models/
    ├── hybrid_model.py  # CNN branch, ViT branch, CrossAttentionFusion
    └── losses.py        # focal loss
```

**Stack:** Python, PyTorch, torchvision, timm, scikit-learn, OpenCV, Matplotlib, TensorBoard
