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
embedding table out of range. See the model runbook for how the assets are produced.
