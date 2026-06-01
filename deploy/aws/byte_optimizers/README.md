# Byte optimizer assets (build-context staging)

This directory is the staging slot for the optional CPU **int8 ONNX** optimizer models
that the API image bakes in at build time:

- `byte_compressor_pruner.int8.onnx` — C4 learned token pruner
  (`apps/api/byte_compressor/local.py`, env `BYTE_COMPRESSOR_PRUNER_PATH`).
- `byte_rag_cross_encoder.int8.onnx` — R4 cross-encoder re-scorer
  (`apps/api/byte_rag/cross_encoder.py`, env `BYTE_RAG_CROSS_ENCODER_PATH`).

The `.onnx` files are large and are **not** committed to git. They live in the deploy
bucket under `models/` and are pulled into this directory during the build by
`deploy/aws/buildspec.yml` (an `aws s3 sync`), then copied into the image by
`deploy/aws/Dockerfile.api` to `/app/.byte_models/byte_optimizers/`.

Only this README is tracked, so the directory exists in the source archive and the
`COPY` always succeeds. When the models are absent (e.g. a local `docker build` that
skips the sync), the loaders find no file and degrade to off — both phases are strictly
optional by design.

These graphs carry a leading `Mod(input_ids, vocab)` guard so the loaders' built-in
hash tokenizer (whose id space is larger than the model vocabulary) never indexes the
embedding table out of range.

## Producing the assets

Run the offline build tool on a box with the ML libraries installed (never in CI, never the
prod venv — it pulls heavy deps):

```
pip install 'optimum[onnxruntime]' onnx
python scripts/build_byte_optimizers.py \
  --pruner-source <permissive token-classification model id/path> \
  --cross-encoder-source <permissive sequence-classification model id/path> \
  --upload --bucket <deploy-bucket> --region us-east-1
```

It exports → injects the `Mod(input_ids, vocab)` guard → int8-quantizes → writes the two
filenames above → optionally uploads to `s3://<deploy-bucket>/models/`. Then redeploy
(`scripts/deploy_aws.ps1`) so the build stages and bakes them in.

## Correctness caveat (read before expecting gains)

The loaders tokenize with a **dependency-free hash tokenizer**, not the source model's real
tokenizer. With the Mod guard a dropped-in off-the-shelf model **runs and degrades safely** (the
compressor's faithfulness guard reverts lossy pruning; the cross-encoder is one diluted RRF
signal), but its scores are **not semantically meaningful** because the input ids do not map to
the model's tokens. To get real accuracy gains, EITHER train a Byte-owned model over this hash
id-space, OR teach the loaders a matching real tokenizer. Until then, treat ONNX as
**wired-and-safe, not proven** — and gate any activation on `dominance_benchmark`.
