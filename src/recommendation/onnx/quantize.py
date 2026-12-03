"""Experimental INT8 weights; preserve the FP32 bundle and require explicit opt-in."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.common.config import load_config
from src.recommendation.onnx.runtime import digest, session, validated_manifest


def infer_shapes_file(input_path: str, output_path: str = "", check_type: bool = False,
                      strict_mode: bool = False, data_prop: bool = False) -> None:
    """Same ONNX inference in memory, avoiding native Unicode-path I/O on Windows.

    These exported models are below 2GB; large external-data models are not supported.
    """
    graph = onnx.load(input_path)
    result = onnx.shape_inference.infer_shapes(graph, check_type, strict_mode, data_prop)
    onnx.save(result, output_path or input_path)


def quantize_graph(source: Path, prepared: Path, target: Path, cfg: dict) -> None:
    # ORT calls infer_shapes_path internally more than once. Only the offline
    # conversion call uses this scoped compatibility wrapper; no inference is mocked.
    with patch("onnx.shape_inference.infer_shapes_path", infer_shapes_file):
        quant_pre_process(source, prepared, skip_symbolic_shape=True)
        quantize_dynamic(prepared, target, weight_type=QuantType.QInt8,
                         op_types_to_quantize=cfg["op_types"], per_channel=cfg["per_channel"],
                         reduce_range=cfg["reduce_range"])


def quantize(folder: Path) -> dict:
    original = validated_manifest(folder)
    cfg = load_config("onnx")
    src, dest = folder / "onnx", folder / "onnx_int8"
    if (dest / "manifest.json").exists():
        raise FileExistsError(f"Already quantized: {dest}")
    dest.mkdir(exist_ok=True)
    prep = dest / "preprocessed"
    prep.mkdir(exist_ok=True)
    for name in ("user_tower.onnx", "deepfm.onnx", "session.onnx"):
        quantize_graph(src / name, prep / name, dest / name, cfg["quantization"])
        onnx.checker.check_model(str(dest / name))
        session(dest / name, cfg["threads"])
    # Tree ensembles are retained at FP32; INT8 does not describe every operation.
    for path in src.glob("final_rank_*.onnx"):
        shutil.copy2(path, dest / path.name)
    manifest = dict(original)
    manifest.pop("validation_max_abs_error", None)
    manifest.update(precision="mixed-int8-fp32", experimental=True,
                    quantization=cfg["quantization"],
                    parent_manifest_sha256=digest(src / "manifest.json"),
                    onnx_sha256={p.name: digest(p) for p in dest.glob("*.onnx")})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"bytes": {p.name: p.stat().st_size for p in dest.glob("*.onnx")}, "manifest": manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(quantize(args.model_dir.resolve()), indent=2))
