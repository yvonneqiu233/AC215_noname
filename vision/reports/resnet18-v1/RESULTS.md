# ResNet-18 MS2 baseline — recorded results

Recorded on October 19, 2026. These are measured outputs of the training run, not example metrics.

## Dataset and frozen split

Source: [public DFML subset](https://github.com/ZhouGuoXiong/MC-SCMNet/tree/d3e3518b123233be01af1d85dec812d3b834d1a2) at revision `d3e3518b123233be01af1d85dec812d3b834d1a2`.

The source contains 1,623 images. Three groups of identical-pixel images have conflicting class labels; all six copies were excluded, leaving 1,617 images. No source files were deleted or relabeled. See [conflicts.json](conflicts.json) for the exact paths, labels and hashes. There were no additional same-label exact duplicates.

| Class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Diarrhoea | 189 | 63 | 63 |
| LackOfWater | 288 | 96 | 96 |
| Normal | 292 | 98 | 98 |
| SoftPoop | 200 | 67 | 67 |
| **Total** | **969** | **324** | **324** |

Split: stratified image-level 60/20/20, seed 42. The exact [manifest](manifest.json) is preserved and its image checksums are verified before training. No dog/capture IDs were available, so these scores do not measure generalization to unseen dogs.

Manifest SHA-256: `7be99a0e55834cdc8d4cfc880a667758055d2869567618ce10062a85d643502f`.

## Method

- ImageNet-pretrained Torchvision ResNet-18 (`IMAGENET1K_V1`).
- Freeze the entire backbone, including BatchNorm running statistics; train only the 512-to-4 final layer (2,052 parameters).
- Five epochs; Adam; learning rate 0.001; no weight decay; cross-entropy loss; batch size 32; seed 42.
- EXIF correction, RGB, bilinear resize of shorter edge to 256, center crop 224, [0, 1] scaling and ImageNet normalization. Identical preprocessing at training and inference; no random augmentation.
- Device: `mps`; Torch `2.14.1`; Torchvision `0.29.1`.
- Select the lowest validation cross-entropy, giving epoch **5**. Evaluate test data after selection; no test-based tuning.

Full settings and source-file hashes: [config.json](config.json).

## Results

| Split | Accuracy | Macro F1 | Cross-entropy |
| --- | ---: | ---: | ---: |
| Validation | 72.84% | 0.7170 | 0.6941 |
| Test | 63.58% | 0.6289 | 0.8252 |

Always predicting the training-set majority class (`Normal`) gives **30.25%** test accuracy.

### Test performance by class

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Diarrhoea | 0.7286 | 0.8095 | 0.7669 | 63 |
| LackOfWater | 0.6330 | 0.7188 | 0.6732 | 96 |
| Normal | 0.5769 | 0.6122 | 0.5941 | 98 |
| SoftPoop | 0.6341 | 0.3881 | 0.4815 | 67 |

### Test confusion matrix

Rows are true labels; columns are predictions.

| True / predicted | Diarrhoea | LackOfWater | Normal | SoftPoop |
| --- | ---: | ---: | ---: | ---: |
| Diarrhoea | 51 | 4 | 5 | 3 |
| LackOfWater | 6 | 69 | 15 | 6 |
| Normal | 2 | 30 | 60 | 6 |
| SoftPoop | 11 | 6 | 24 | 26 |

### Training history

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.2125 | 46.13% | 1.0157 | 55.25% |
| 2 | 0.8861 | 64.81% | 0.8492 | 67.59% |
| 3 | 0.7787 | 70.28% | 0.7810 | 69.44% |
| 4 | 0.7006 | 74.10% | 0.7339 | 74.69% |
| 5 | 0.6378 | 78.12% | 0.6941 | 72.84% |

Training metrics accumulate over batches while the classifier is changing; validation metrics use the fixed end-of-epoch model.

Machine-readable details: [metrics.json](metrics.json), [history.json](history.json), [predictions.json](predictions.json).

## Saved model and checks

- Local checkpoint: `artifacts/vision/resnet18-v1/best.pt` (excluded from Git).
- Checkpoint SHA-256: `8869bdede8736d0303a362efb58a76922facfe4eb154b73d5de33c068d6a90ed`.
- Full weights, class order, preprocessing specification, model version and dataset manifest hash are stored in the checkpoint.
- 19 automated tests passed, covering split integrity, label-conflict exclusion, frozen weights/BatchNorm, checkpoint loading and HTTP contracts.
- All 120 saved backbone tensors exactly match the original ImageNet weights, including BatchNorm buffers.
- Real-image CPU API checks used the first test image from each class in manifest order, and matched the saved MPS evaluation predictions.
- The CPU Docker image built successfully and served a real-image prediction with external networking disabled.
- Detailed checks: [verification.json](verification.json).

The checkpoint and associated run artifacts have been uploaded to the shared DVC remote `pawguide-storage`, tracked by `artifacts/vision/resnet18-v1.dvc`. Restore them with `uvx --from 'dvc[gs]' dvc pull artifacts/vision/resnet18-v1.dvc -r pawguide-storage` and verify the checkpoint SHA-256 above. Raw images are a separate snapshot published using the [Vision version-management and recovery workflow](../../../README.md#vision-data-and-model-versioning). To reproduce training, use this report directory as `--prepared`, the restored raw snapshot as `--data`, and a new output directory.

## Limitations and next steps

This is one exploratory baseline with source-folder labels. Labels have not been expert-reviewed; related captures and near-duplicates may cross the image-level split. Center cropping may remove off-center content, and softmax probabilities are not calibrated. These results do not demonstrate clinical accuracy or generalization to new dogs.

MS3 priorities: obtain dog/capture group IDs and assess near-duplicates; improve label review and data coverage; compare augmentation and controlled additional fine-tuning using validation data. Reserve a suitable independent test set for the later evaluation.

References: [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [PyTorch transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
