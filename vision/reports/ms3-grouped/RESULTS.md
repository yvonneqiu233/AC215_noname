# MS3: grouped-split ResNet-18 experiments

Three completed runs follow the [predeclared plan and execution amendments](PLAN.md), using the existing DFML images, fresh ImageNet initialization, seed 42, and one frozen visual-group split. No external images were added.

A fourth, supplemental no-augmentation Vertex run was requested after these three
experiments. Its same-environment comparison with the light-augmentation Vertex
run is documented separately in [CLOUD_COMPARISON.md](CLOUD_COMPARISON.md).
The original three-run table and validation ranking below are preserved.

**Original three-run validation macro-F1 winner: `resnet18-grouped-layer4-v2`.** The predeclared validation ranking is unchanged.

**Final MS3 deployment choice (November 10): `resnet18-grouped-noaug-vertex-v2`.** After the supplemental cloud comparison, Cindy selected the unaugmented Vertex checkpoint, which has the higher validation macro-F1 among the two Vertex runs (0.7836 vs 0.7743). This supersedes the earlier light-augmentation handoff. Test ranking is not the selection criterion; the original three-run comparison is preserved below. No running service has been changed here.

| Run | Best epoch / completed | Val macro-F1 | Test accuracy | Test macro-F1 | SoftPoop F1 | SoftPoop recall | Diarrhoea F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Head only (local MPS) | 5 / 8 | 0.7174 | 70.68% | 0.7112 | 0.6519 | 65.67% | 0.8130 |
| Layer4 + head (local MPS) | 9 / 10 | 0.7836 | 70.68% | 0.7148 | 0.7211 | 79.10% | 0.7931 |
| Layer4 + light (Vertex CPU) | 5 / 8 | 0.7743 | 73.15% | 0.7341 | 0.7402 | 70.15% | 0.7874 |

Each checkpoint maximizes validation macro-F1, with earliest-epoch tie breaking. Early stopping uses patience 3 and a 10-epoch cap. Test evaluation occurs after checkpoint selection. The three runs were fixed in advance; no test-driven parameter search was performed.

![Comparison](comparison.png)

![Confusion matrices](confusion_matrices.png)

## Data audit and limitations

- Audited 1,623 source images; excluded all six exact-pixel copies with conflicting labels, retaining 1,617 images. No originals were modified.
- SIFT retrieval with mirror variants plus RANSAC found 148 non-singleton visual components (340 source images); the retained set has 1,428 groups.
- AI visual inspection covered all eight generated contact sheets. This was not expert or independent human review.
- One 27-image screenshot component spans different scenes and is kept together conservatively because of shared UI/source presentation. Mixed-label components retain source labels except the exact-pixel exclusions. See [review decisions](data-audit/review.json).
- In the historical retained split, 78 inferred groups crossed sets. In the new split, zero inferred groups cross sets; 899 images changed assignment. Sizes remain 969/324/324.
- Visual grouping can miss near-duplicates; dog/capture identities are unknown. The results are not leakage-free estimates or proof of generalization to unseen dogs. Source labels remain unverified.
- The test images differ from the historical experiment. Do not subtract old and new test scores and call that a measured model improvement.
- This is one seed, not a significance study; the probability scores are not calibrated.

## Training and verification

- Head LR 0.001; layer4 LR 0.00001 where enabled; Adam, weight decay 0, batch size 32. All BatchNorm running statistics are frozen.
- Light augmentation is training-only: horizontal flip p=0.5, rotations within 10 degrees, brightness 0.9–1.1. It creates no new independently labeled data. No extra random cropping or hue/saturation changes.
- Validation/test/serving use the same deterministic resize, center crop, normalization, and class order.
- Saved weights were verified against fresh ImageNet initialization: only intended parameters changed and BatchNorm buffers were preserved.
- Saved checkpoints passed local FastAPI health and prediction checks. There were 28 passing unit/API/data-preparation tests, including augmentation isolation and selection-metric behavior.
- The controls used local Apple MPS with offline W&B logs subsequently synced as local-control. The light augmentation run executed on Vertex AI CPU with online W&B. Hardware and loader-worker counts differ, so this is not a strictly isolated augmentation ablation. Cloud Run deployment is separate.
- The two layer4 runs share the ResNet18 architecture, trainable layers, ImageNet initialization, frozen split, seed, optimizer and learning rates. The intended training change is light augmentation; execution also changes from MPS/zero loader workers to CPU/four workers. Their scores compare different training configurations, not the causal effect of local versus Vertex execution. Even identical configurations need not produce identical weights across hardware.

## Reproduction

Use the reviewed [groups.csv](data-audit/groups.csv) and frozen manifest. For the cloud experiment, follow [Vertex execution](VERTEX.md), using the recorded bundle, immutable image digest, and job specification. The local controls are reproducible with `vision/run_grouped_experiments.py`; that script is not the cloud submission. Each run saves source hashes, split hash, configuration, history, metrics, predictions and checkpoint. The report includes small run artifacts; model weights and W&B logs are in `artifacts/vision/<model-version>/`.

## Successful cloud execution

The Vertex job `3837577408102268928` in `new-acp-workspace` succeeded, and W&B run
[ssev7a2y](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/ssev7a2y)
is finished. Its eight epoch records and final metrics match downloaded artifacts.
The run early-stopped after epoch 8 and retained epoch 5. The immutable image source
hashes, weight checksum, frozen layers/BatchNorm buffers, and current API compatibility
were verified. See [execution details and screenshots](VERTEX.md).

The cloud candidate has the highest observed test macro-F1 in this comparison,
but its validation macro-F1 is below the unaugmented layer4 control. The latter
remains the winner within the original three runs under the predeclared validation
rule. The final deployment choice comes from the supplemental two-cloud-run
comparison linked above and uses validation macro-F1. This single-seed comparison
does not establish statistical superiority.

## Automated preprocessing and evaluation

Vertex Pipeline `pawguide-vision-eval-20261110-v4` succeeded on November 10,
2026 at 5:22:47 PM ET. Its three dependent container tasks validated the frozen
data and preprocessed the holdouts, evaluated the fixed cloud checkpoint, and
published an integrity-checked report to GCS. All 648 held-out predictions and
probabilities exactly matched those saved by the original cloud training run.
This demonstrates repeatable evaluation in this execution, not another training
experiment, a new independent test set, or a reason to change model selection.
See [workflow instructions and evidence](../../pipelines/README.md).

The final no-augmentation checkpoint subsequently passed its own Pipeline,
`pawguide-vision-noaug-eval-20261110-v1`, with all three tasks successful and all
648 predictions/probabilities matching the no-augmentation training outputs.
The workflow instructions now default to that final checkpoint; the earlier
light-run evidence above is preserved.
