# Byte optimizer assets (build-context staging)

This directory stages the optional CPU int8 ONNX optimizer models that the API image bakes in at build time:

- `byte_compressor_pruner.int8.onnx`: the learned token pruner behind Context Distill (`apps/api/byte_compressor/local.py`, env `BYTE_COMPRESSOR_PRUNER_PATH`).
- `byte_rag_cross_encoder.int8.onnx`: the cross-encoder re-scorer behind the RAG reranker (`apps/api/byte_rag/cross_encoder.py`, env `BYTE_RAG_CROSS_ENCODER_PATH`).

The `.onnx` files are large and are not committed to git. They live in the deploy bucket under `models/` and are pulled into this directory during the build by `deploy/aws/buildspec.yml` (an `aws s3 sync`), then copied into the image by `deploy/aws/Dockerfile.api` to `/app/.byte_models/byte_optimizers/`.

Only this README is tracked, so the directory exists in the source archive and the `COPY` always succeeds. When the models are absent (for example a local `docker build` that skips the sync), the loaders find no file and the layer degrades to off. Both phases are optional by design.

Each model may ship with a `vocab.txt` next to it. The S3 sync pulls both `*.onnx` and `*.vocab.txt`. When the vocab is present, the loaders tokenize with a real WordPiece vocabulary, so the model sees in-vocab ids and its keep and relevance scores are meaningful. When no vocab is present, the loaders fall back to a dependency-free hash tokenizer and degrade gracefully: the compressor's faithfulness guard reverts any lossy pruning, and the cross-encoder becomes one diluted signal in the rank fusion rather than a deciding one.

The graphs carry a leading `Mod(input_ids, vocab)` guard so the hash-tokenizer fallback (whose id space is larger than the model vocabulary) never indexes the embedding table out of range. With a real in-vocab vocabulary the guard is a harmless no-op.

## Producing the assets

Run the offline build tool on a machine with the ML libraries installed. Do not run it in CI or in the production virtual environment, because it pulls heavy dependencies:

```
pip install 'optimum[onnxruntime]' onnx
python scripts/build_byte_optimizers.py \
  --pruner-source <permissive token-classification model id or path> \
  --cross-encoder-source <permissive sequence-classification model id or path> \
  --upload --bucket <deploy-bucket> --region us-east-1
```

It exports the source models, injects the `Mod(input_ids, vocab)` guard, int8-quantizes, writes the two filenames above with their vocab files, and optionally uploads to `s3://<deploy-bucket>/models/`. Redeploy afterward (`scripts/deploy_aws.ps1`) so the build stages and bakes them in.

## Before expecting gains

Treat a freshly dropped-in model as wired and safe, not proven. A model whose `vocab.txt` does not match its training tokenizer runs without error but produces weak scores. To get real accuracy gains, either train a Byte-owned model with a matching vocabulary, or bake the source model's real vocabulary alongside it. Gate any activation on `dominance_benchmark` so a change has to demonstrate a measured win before it ships active.
