# MS3: ResNet-18 final-stage fine-tuning

Two five-epoch continuations of the MS2 checkpoint compare head-only training against unfreezing `layer4` plus the head. No external images were added. The same manifest, seed, optimizer and preprocessing are used; the extra backbone learning rate is the intended experimental difference.

**These are exploratory results on the historical image-level split. Known same-scene overlap across splits prevents interpreting them as independent generalization estimates.**

| Run | Best added epoch* | Val loss | Test accuracy | Test macro-F1 | SoftPoop F1 | SoftPoop recall | Diarrhoea F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MS2 baseline | 5 | 0.6941 | 63.58% | 0.6289 | 0.4815 | 38.81% | 0.7669 |
| Head continuation | 5 | 0.6786 | 64.51% | 0.6432 | 0.5172 | 44.78% | 0.7742 |
| Layer4 + head | 5 | 0.5678 | 68.83% | 0.6889 | 0.5812 | 50.75% | 0.8244 |

*For the MS2 baseline, the epoch is its original training epoch. For continuations, epochs count from the common saved MS2 checkpoint. Each best checkpoint is selected only by minimum validation cross-entropy. The test split is evaluated after that selection.

![Comparison](comparison.png)

![Confusion matrices](confusion_matrices.png)

## Configuration

- Initial weights: `artifacts/vision/resnet18-v1/best.pt`; each run records its SHA-256.
- Images: 1,617; split sizes 969 train / 324 validation / 324 test, unchanged from MS2.
- Both continuations: 5 epochs, batch size 32, seed 42, Adam, head LR `1e-4`, weight decay 0, no augmentation.
- Fine-tuning: `layer4` LR `1e-5`; 8,395,780 trainable parameters, versus 2,052 in the head-only control.
- `layer4` denotes the final residual stage (two BasicBlocks), not the whole backbone.
- BatchNorm running statistics stay fixed in both runs. Layer4 BatchNorm affine parameters are trainable only in the fine-tuning run.
- Device: local Apple MPS. Both used the locked Torch/TorchVision versions in their configs.
- Each continuation resets Adam state; both load the same model weights, not a saved optimizer state.

## Validation and artifacts

- 21 unit/API/data-preparation tests passed before training.
- Actual saved checkpoints were compared against baseline: only the intended parameter groups changed; earlier layers and all BatchNorm buffers remained identical.
- Both saved models passed local `/health` and `/predict` checks with the existing four-class API schema. See each `verification.json`.
- W&B offline logs contain epoch-level loss, accuracy, macro-F1, per-class F1 and recall, plus selected validation/test metrics.
- Run configurations, histories, metrics, tracking references and checkpoint verification are copied into this report directory. Weights and offline W&B logs remain under `artifacts/vision/<model-version>/`.
- Training commands and W&B synchronization instructions are in the repository README. The inference service has not been switched to either new checkpoint.

## Remaining MS3 work

These runs do not yet constitute Vertex AI training or a hosted W&B dashboard. Sync to the intended W&B team project and run the reproducible training/pipeline on Vertex AI. Keep the historical leakage limitation explicit; a future cleaned/grouped split requires a fresh baseline trained without its holdout images.
