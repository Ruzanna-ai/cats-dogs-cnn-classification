# Cats vs. Dogs Image Classification (PyTorch)

End-to-end computer vision experiment on the Kaggle Cats and Dogs dataset (`samuelcortinhas/cats-and-dogs-image-classification`), progressing from a custom CNN trained from scratch to two-stage transfer learning with pretrained `ResNet50` on Apple Silicon (`MPS`).

## Dataset & Split Strategy

* **Source:** Kaggle Cats and Dogs dataset (JPEG images, ~100x100 to 2000x1000 px, pre-organized into `train/` and `test/` class folders with 70 images per class in `test/`)
* **Data loading:** `torchvision.datasets.ImageFolder` with a deterministic 80/20 `train` / `validation` split (`torch.Generator().manual_seed(42)`)
* **Leakage prevention:**
  * `train` subset uses `train_transform` (augmentations matched to the experiment)
  * `validation` subset (wrapped via `Subset` indices) and `test` set use deterministic `eval_transform`
  * `test/` is held out for a single final evaluation after checkpoint selection

## Model Progression

| Approach | Key Setup | Best / Final Validation | Test Result |
| :--- | :--- | :--- | :--- |
| Custom CNN (baseline) | 3 conv blocks (`16 -> 32 -> 64`), `AdaptiveAvgPool2d`, `BCEWithLogitsLoss`, 10 epochs | `val_acc`: `0.5495–0.6306`, `val_loss`: `0.6930–0.7396` | Not evaluated |
| Custom CNN + `BatchNorm2d` | Added `BatchNorm2d` after each `Conv2d`, 20 epochs | `val_acc` up to `0.6577`, `val_loss`: `0.6747–0.7352` | Not evaluated |
| `ResNet50` (transfer learning) | `ResNet50_Weights.DEFAULT`, Stage 1 head-only (8 epochs) + Stage 2 `layer4` fine-tuning (5 epochs), best `val_loss` checkpoint (`best_resnet50.pt`) | `val_loss`: `0.0571`, `val_acc`: `0.9730` | **Test loss:** `0.0724`, **Test acc:** `0.9643` (135/140) |

### Final Test Confusion Matrix (`best_resnet50.pt`)

| | Predicted Class 0 | Predicted Class 1 |
| :--- | :---: | :---: |
| **Actual Class 0** | 68 | 2 |
| **Actual Class 1** | 3 | 67 |

## Environment & Workflow

* **Editor & env:** VS Code with Conda environment `myenv` (Python 3.13) and PyTorch `MPS` backend
* **Checkpoints & artifacts:** Save best weights to `best_resnet50.pt` (exclude large `.pt` weights and local caches via `.gitignore` if keeping the repo lightweight)

## Caveats & Notes

* The `test` set is compact (140 images total) and `val_loss` was still decreasing at the end of Stage 2 (`0.0571`), so treat `0.9643` test accuracy as a strong baseline rather than a guarantee across broader real-world distributions.
* Inspecting the 5 misclassified test images (2 false positives, 3 false negatives) is a useful follow-up before any new architecture run.