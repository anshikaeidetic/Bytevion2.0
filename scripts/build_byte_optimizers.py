#!/usr/bin/env python
"""Build the optional Byte Compressor/Reranker local ONNX optimizer assets (C4 + R4).

This is an OFFLINE, ops-only build tool — it is never imported by the API and never runs in CI
(it needs heavy ML libraries that are not in the prod venv). Run it on a build box that has
``optimum[onnxruntime]`` + ``onnx`` installed, then upload the artifacts and redeploy.

What it produces (the exact filenames the image bakes in, see deploy/aws/Dockerfile.api):
  * byte_compressor_pruner.int8.onnx     — C4 per-token keep/drop classifier (token-classification)
  * byte_rag_cross_encoder.int8.onnx     — R4 (query, chunk) re-scorer (sequence-classification)

Pipeline per asset: export the source model to ONNX -> inject a leading ``Mod(input_ids, vocab)``
guard -> int8 dynamic-quantize -> write to the byte_optimizers staging dir -> (optional) upload to
the deploy bucket's models/ prefix. The Mod guard is REQUIRED: the runtime loaders
(byte_compressor.local / byte_rag.cross_encoder) tokenize with a dependency-free hash tokenizer
whose id space is far larger than any embedding table, so the graph must wrap ids into range or it
indexes out of bounds.

IMPORTANT correctness caveat (read before relying on these for gains):
  The loaders hash tokens into ids; they do NOT use the source model's real tokenizer/vocab. With
  the Mod guard a dropped-in off-the-shelf model RUNS and DEGRADES SAFELY (the compressor's
  faithfulness guard reverts lossy pruning; the cross-encoder is just one diluted RRF signal), but
  its scores are NOT semantically meaningful because the input ids do not correspond to the model's
  tokens. To get real accuracy gains, EITHER train a Byte-owned model over this hash id-space, OR
  teach the loaders a matching real tokenizer (a deliberate dependency they currently avoid). Until
  then, treat ONNX as wired-and-safe, not proven — gate any activation on the dominance benchmark.

The source model ids are NOT hardcoded (kept out of the repo): pass Apache-2.0 / permissively
licensed token-classification and sequence-classification model ids via the flags below.

Usage:
  python scripts/build_byte_optimizers.py \
      --pruner-source <permissive-token-classification-model-id-or-path> \
      --cross-encoder-source <permissive-sequence-classification-model-id-or-path> \
      [--out-dir deploy/aws/byte_optimizers] [--upload --bucket <deploy-bucket> --region us-east-1]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = _REPO_ROOT / "deploy" / "aws" / "byte_optimizers"
_PRUNER_NAME = "byte_compressor_pruner.int8.onnx"
_CROSS_ENCODER_NAME = "byte_rag_cross_encoder.int8.onnx"


def _fail(message: str) -> NoReturn:
    print(f"build_byte_optimizers: {message}", file=sys.stderr)
    raise SystemExit(2)


def _require(module: str) -> None:
    try:
        __import__(module)
    except Exception:  # pragma: no cover - ops-only path
        _fail(f"missing build dependency '{module}'. Install on the build box: pip install 'optimum[onnxruntime]' onnx")


def _export_to_onnx(source: str, task: str, work: Path) -> Path:
    """Export a source model to fp32 ONNX via optimum. ``task`` is 'token-classification' (pruner)
    or 'text-classification' (cross-encoder). Returns the path to the exported model.onnx."""
    _require("optimum")
    _require("onnx")
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTModelForTokenClassification

    out = work / task
    out.mkdir(parents=True, exist_ok=True)
    cls = ORTModelForTokenClassification if task == "token-classification" else ORTModelForSequenceClassification
    print(f"  exporting {source} ({task}) -> ONNX ...")
    model = cls.from_pretrained(source, export=True)
    model.save_pretrained(out)
    onnx_files = list(out.glob("*.onnx"))
    if not onnx_files:
        _fail(f"no .onnx produced for {source}")
    return onnx_files[0]


def _infer_vocab_size(onnx_path: Path) -> int:
    """Read the embedding table's row count from the graph so the Mod guard wraps ids correctly."""
    import onnx

    model = onnx.load(str(onnx_path))
    best = 0
    for init in model.graph.initializer:
        # The word-embedding matrix is the largest 2-D int/float initializer; its first dim is vocab.
        if len(init.dims) == 2 and int(init.dims[0]) > best and int(init.dims[0]) >= 1000:
            best = int(init.dims[0])
    if best <= 0:
        _fail(f"could not infer vocab size from {onnx_path}; pass --vocab explicitly")
    return best


def _inject_mod_guard(onnx_path: Path, vocab_size: int, out_path: Path) -> None:
    """Prepend ``input_ids = Mod(input_ids_raw, vocab_size)`` so the loaders' hash ids never index
    the embedding table out of range. Rewires the graph input to a raw alias and feeds the modded
    tensor to every consumer that referenced ``input_ids``."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    names = [i.name for i in graph.input]
    if "input_ids" not in names:
        _fail(f"graph {onnx_path} has no 'input_ids' input (got {names})")

    raw_name = "input_ids_raw"
    for inp in graph.input:
        if inp.name == "input_ids":
            inp.name = raw_name
    vocab_init = numpy_helper.from_array(np.asarray(vocab_size, dtype=np.int64), name="byte_vocab_size")
    graph.initializer.append(vocab_init)
    mod_node = helper.make_node("Mod", inputs=[raw_name, "byte_vocab_size"], outputs=["input_ids"], name="byte_input_ids_mod_guard")
    graph.node.insert(0, mod_node)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    print(f"  injected Mod(input_ids, {vocab_size}) guard -> {out_path.name}")


def _quantize_int8(fp32_path: Path, out_path: Path) -> None:
    """Dynamic int8 quantization (CPU-friendly, no calibration data needed)."""
    _require("onnxruntime")
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(model_input=str(fp32_path), model_output=str(out_path), weight_type=QuantType.QInt8)
    print(f"  int8-quantized -> {out_path.name} ({out_path.stat().st_size // 1024} KiB)")


def _export_vocab(source: str, vocab_path: Path) -> None:
    """Write the source model's WordPiece vocab (one token per line, id == line index) next to the
    ONNX so the runtime loader tokenizes with the model's REAL vocabulary — meaningful ids, not hash
    noise. This is what makes the baked model actually useful (see byte_api.byte_wordpiece)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source)
    vocab = tok.get_vocab()  # token -> id
    ordered = [token for token, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    vocab_path.write_text("\n".join(ordered), encoding="utf-8")
    print(f"  exported vocab ({len(ordered)} tokens) -> {vocab_path.name}")


def _build_one(source: str, task: str, final_name: str, out_dir: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exported = _export_to_onnx(source, task, work)
        vocab = _infer_vocab_size(exported)
        guarded = work / "guarded.onnx"
        _inject_mod_guard(exported, vocab, guarded)
        final = out_dir / final_name
        _quantize_int8(guarded, final)
        _export_vocab(source, final.with_suffix(".vocab.txt"))  # real tokenizer -> meaningful ids
        return final


def _upload(path: Path, bucket: str, region: str) -> None:
    dest = f"s3://{bucket}/models/{path.name}"
    print(f"  uploading {path.name} -> {dest}")
    subprocess.run(["aws", "s3", "cp", str(path), dest, "--region", region], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Byte C4/R4 int8 ONNX optimizer assets.")
    parser.add_argument("--pruner-source", default="", help="token-classification model id/path for the C4 pruner")
    parser.add_argument("--cross-encoder-source", default="", help="sequence-classification model id/path for the R4 cross-encoder")
    parser.add_argument("--out-dir", default=str(_DEFAULT_OUT), help="staging dir for the .onnx assets")
    parser.add_argument("--upload", action="store_true", help="upload the assets to the deploy bucket's models/ prefix")
    parser.add_argument("--bucket", default="", help="deploy bucket name (required with --upload)")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args(argv)

    if not args.pruner_source and not args.cross_encoder_source:
        _fail("supply at least one of --pruner-source / --cross-encoder-source")
    if args.upload and not args.bucket:
        _fail("--upload requires --bucket")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    if args.pruner_source:
        print("Building C4 token pruner:")
        built.append(_build_one(args.pruner_source, "token-classification", _PRUNER_NAME, out_dir))
    if args.cross_encoder_source:
        print("Building R4 cross-encoder:")
        built.append(_build_one(args.cross_encoder_source, "text-classification", _CROSS_ENCODER_NAME, out_dir))

    if args.upload:
        for path in built:
            _upload(path, args.bucket, args.region)
            vocab_path = path.with_suffix(".vocab.txt")
            if vocab_path.is_file():
                _upload(vocab_path, args.bucket, args.region)  # ship the real vocab alongside the model

    print("Done. Assets:")
    for path in built:
        print(f"  {path}")
    print("Reminder: gate activation on dominance_benchmark — and see the hash-tokenizer caveat in this file's docstring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
