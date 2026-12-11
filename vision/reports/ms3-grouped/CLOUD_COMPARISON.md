# Supplemental Vertex comparison: augmentation vs none

This fourth run was requested after the original three experiments. Both runs below trained from ImageNet on Vertex AI in `new-acp-workspace/us-central1`; this is not a comparison of local training against cloud training.

## Configuration verification

All recorded configuration fields match except `augmentation`, `augmentation_parameters` and the unique `model_version`. Both jobs use the same immutable container, frozen dataset/split, n1-standard-8 CPU, four loader workers, four threads, seed 42, batch size 32, layer4 + head, Adam, head LR 0.001, layer4 LR 0.00001, frozen BatchNorm statistics, ten-epoch cap and patience three. See [configuration diff](vertex/noaug/config-diff.json) and [comparison data](cloud-comparison.json).

No augmentation still applies deterministic RGB conversion, resize/center crop and ImageNet normalization. Validation, test and serving preprocessing are unchanged.

## Results

| Run | Best epoch / completed | Val macro-F1 | Test accuracy | Test macro-F1 | SoftPoop F1 | SoftPoop recall | Diarrhoea F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vertex: light augmentation | 5 / 8 | 0.7743 | 73.15% | 0.7341 | 0.7402 | 70.15% | 0.7874 |
| Vertex: no augmentation | 9 / 10 | 0.7836 | 70.68% | 0.7148 | 0.7211 | 79.10% | 0.7931 |

Among these two cloud runs, the validation macro-F1 winner is **`resnet18-grouped-noaug-vertex-v2`**. Each checkpoint was selected by validation macro-F1 before test evaluation; test metrics are descriptive. Cindy subsequently confirmed this no-augmentation Vertex model for the final MS3 deployment handoff. Christina performs the actual Cloud Run update.

No augmentation raises validation macro-F1 by 0.0092, while light augmentation
has higher observed test accuracy (by 2.47 percentage points) and test macro-F1
(by 0.0193). For SoftPoop, no augmentation correctly identifies 53 of 67 images
versus 47 with light augmentation, but also produces 27 false positives versus
13. Thus its higher SoftPoop recall comes with lower precision and F1.

As a secondary reproducibility check, the new cloud model and original local
unaugmented layer4 model predict the same class on all 324 validation and 324
test images. Their classification metrics/confusion matrices match, while
probabilities differ slightly (maximum absolute difference 0.0040 validation,
0.0053 test). This does not imply bit-identical weights or universal cross-device
equivalence. See [per-image comparison](vertex/noaug/local-control-comparison.json).

![Cloud comparison](cloud-comparison.png)

| Test class | Light precision / recall / F1 | None precision / recall / F1 |
| --- | --- | --- |
| Diarrhoea | 0.7812 / 0.7937 / 0.7874 | 0.8679 / 0.7302 / 0.7931 |
| LackOfWater | 0.6975 / 0.8646 / 0.7721 | 0.7048 / 0.7708 / 0.7363 |
| Normal | 0.7037 / 0.5816 / 0.6369 | 0.6512 / 0.5714 / 0.6087 |
| SoftPoop | 0.7833 / 0.7015 / 0.7402 | 0.6625 / 0.7910 / 0.7211 |

![Cloud confusion matrices](cloud-confusion-matrices.png)

## Evidence and reproduction

- Light Vertex job: `3837577408102268928`.
- No-augmentation Vertex job: `3793350652386607104`; [final job record](vertex/noaug/final-job.json).
- `resnet18-grouped-light-vertex-v2` W&B: [ssev7a2y](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/ssev7a2y).
- `resnet18-grouped-noaug-vertex-v2` W&B: [9t57na4u](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/9t57na4u).

No-augmentation outputs: `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-noaug-vertex-v2-20261110/`. The immutable image, input data checksum, service account and all command arguments are recorded in [job-spec.json](vertex/noaug/job-spec.json).

The model package is also archived in the shared GCS-backed DVC remote. From the
repository root, restore it with:

```bash
uvx --from 'dvc[gs]' dvc pull artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc -r pawguide-storage
```

Checkpoint SHA-256: `88a4fab1ee22fa1dc24c68bf416e898534d3273b34495c22a5b6a3fc1adf5f82`.
See [fresh-cache restore verification](vertex/noaug/dvc-verification.json).

To reproduce, copy that spec, use a fresh output URI/model version (existing outputs cannot be overwritten), and submit from the repository root:

```bash
gcloud ai custom-jobs create \
  --project=new-acp-workspace --region=us-central1 \
  --display-name=pawguide-vision-noaug-reproduction \
  --config=/absolute/path/to/new-job-spec.json
```

The service account retrieves W&B credentials from the recorded Secret Manager version. No API key belongs in the job spec or Git. The artifact receipt, checkpoint hash, best-epoch selection, unchanged earlier layers/BatchNorm buffers, API compatibility, W&B epoch history and final metrics are verified in the saved run reports.

## Interpretation limits

This is a single-seed follow-up using already examined holdouts. It is not an independent confirmatory evaluation, and observed metric differences do not establish statistical significance or guarantee generalization to new dogs. Augmentation changes realized training inputs; equal seeds do not mean equal optimization trajectories. The dedicated evaluation Pipeline is recorded in [the workflow evidence](../../pipelines/README.md); the model has not been deployed by this training/evaluation workflow.

## Final deployment handoff and Pipeline verification

Cindy confirmed `resnet18-grouped-noaug-vertex-v2` as the final model. Pipeline
`pawguide-vision-noaug-eval-20261110-v1` completed all three steps on November 10, 2026 at 06:48:10 PM ET.
It revalidated/preprocessed the frozen data, evaluated this exact checkpoint and
published the report. All 648 labels and probability vectors matched its original
training outputs. See [Pipeline verification](pipeline/attempt-noaug-v1/status.json)
and [current handoff](vertex/recommended-model.json). Christina deploys the service;
Yvonne verifies backend integration against this model version/hash.
