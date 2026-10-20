# Containerized Vision preparation — MS2 evidence

Verified locally in Docker on 2026-10-20. This is data preparation evidence,
not a new training run or a clean-clone GCS recovery test.

## Command and artifacts

After restoring `data/vision/raw-v1.dvc`, run from the repository root:

```bash
docker compose --profile vision-data run --rm --build vision-prepare
```

The command completed with exit code 0. See [run.log](run.log) and
[preprocessing.json](preprocessing.json).
The latter includes the input DVC pointer, manifest hash, preprocessing settings
and a concrete input/output example. Full generated manifests and audits remain
under `data/vision/container-runs/prepared-container-v1/` (ignored by Git).

## Observed results

- 1,623 source images audited; six conflicting-label copies excluded.
- 1,617 retained images: 969 training, 324 validation, 324 test.
- Generated `manifest.json` is byte-identical to the recorded
  [baseline manifest](../resnet18-v1/manifest.json). Dataset counts and split
  information are retained in the [baseline metadata](../resnet18-v1/metadata.json).
- Every retained image passed shared EXIF/RGB, resize, center-crop and ImageNet
  normalization; every output was finite float32 with shape `3 × 224 × 224`.
- Example input: `Diarrhoea/Diarrhoea_0.jpg`; output range approximately
  -1.6127 to 1.8550. Exact input SHA-256 and output metadata are in
  `preprocessing.json`; normalized values need not lie between 0 and 1.
- A second run with the same output name correctly exited 1 without overwriting
  it.
- All 10 existing `test_prepare.py` tests passed inside the preparation image.
- Both preparation and inference Docker targets built successfully. Normal
  Compose startup excludes `vision-prepare`; the application was not started.

The restored raw snapshot has no upstream Git checkout, so `source_commit` in
the generated metadata (also printed in `run.log`) is null. Its DVC pointer and the matching baseline manifest identify
the data. Initial local reading failed on iCloud-only placeholders; downloading
those source files locally resolved the issue before the successful logged run.
Dog/capture IDs remain unknown, so this exploratory image split does not prove
performance on unseen dogs. Tensors are validated in memory, not persisted.

For setup and output versioning, see the
[main README](../../../README.md#containerized-data-preparation-ms2).
