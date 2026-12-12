import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .eloreta_fixed import make_eloreta_filter


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_benchmark_filter(path, dataset):
    dataset = Path(dataset)
    with np.load(path, allow_pickle=False) as saved:
        inverse = saved["inverse_filter"].copy()
        info = json.loads(str(saved["metadata_json"]))
    for filename, key in (
        ("manifest.json", "dataset_manifest_sha256"),
        ("effective_gain.npy", "gain_sha256"),
        ("training_normalization.json", "normalization_sha256"),
    ):
        if sha256(dataset / filename) != info.get(key):
            raise ValueError(f"Filter does not match {filename}")
    if (
        inverse.shape != (1024, 64)
        or not np.isfinite(inverse).all()
        or (not info.get("converged"))
    ):
        raise ValueError("Invalid or unconverged eLORETA filter")
    return (inverse, info)


def main():
    p = argparse.ArgumentParser(
        description="Prepare a fixed eLORETA filter for PGMSR-Net."
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--regu", type=float, default=0.05)
    p.add_argument("--tol", type=float, default=1e-06)
    p.add_argument("--max-iter", type=int, default=200)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = args.dataset.resolve()
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "finished"
        or manifest["arguments"]["reference"] != "average"
    ):
        raise ValueError("requires a finished, average-referenced benchmark dataset")
    scale_path = dataset / "training_normalization.json"
    gain_path = dataset / "effective_gain.npy"
    scale = json.loads(scale_path.read_text(encoding="utf-8"))
    gain = np.load(gain_path, allow_pickle=False)
    if gain.shape != (64, 1024):
        raise ValueError(f"expected fixed-orientation gain [64,1024], got {gain.shape}")
    eeg_rms, source_rms = (float(scale["eeg_rms"]), float(scale["source_rms"]))
    if not np.isfinite([eeg_rms, source_rms]).all() or min(eeg_rms, source_rms) <= 0:
        raise ValueError("invalid normalization")
    gain_norm = gain.astype(np.float64) * (source_rms / eeg_rms)
    inverse, info = make_eloreta_filter(gain_norm, args.regu, args.max_iter, args.tol)
    if not info["converged"]:
        raise RuntimeError(f"eLORETA weights did not converge: {info}")
    info.update(
        {
            "gain_sha256": sha256(gain_path),
            "normalization_sha256": sha256(scale_path),
            "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
            "gain_shape": list(gain.shape),
            "inverse_shape": list(inverse.shape),
            "input": "average-referenced EEG divided by training eeg_rms",
            "output": "source values divided by training source_rms",
            "reference": "average",
            "eeg_rms": eeg_rms,
            "source_rms": source_rms,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, inverse_filter=inverse, metadata_json=json.dumps(info))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
