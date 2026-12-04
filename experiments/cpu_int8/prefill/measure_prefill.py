"""Score observed suffixes after a single batched prefill and cached decode."""
import argparse
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import VARIANTS, model_and_size, verify, write_json

PREFILLS = (1, 8, 16)


@torch.inference_mode()
def score_suffix(model, input_ids, prefill):
    ids = torch.tensor([input_ids], dtype=torch.long)
    top1, nll = [], []
    past = None
    for target in range(prefill, len(input_ids)):
        tokens = ids[:, :prefill] if target == prefill else ids[:, target-1:target]
        result = model(tokens, past_key_values=past, use_cache=True)
        scores = result.logits[:, -1]
        past = result.past_key_values
        top1.append(scores.argmax(-1).item())
        nll.append(torch.nn.functional.cross_entropy(scores, ids[:, target]).item())
    return {"top1": top1, "nll": nll}


def run(folder):
    archive = json.loads((HERE.parent / "raw.json").read_text())
    snapshot = verify(folder)
    if snapshot != archive["snapshot"]:
        raise ValueError("The archived and on-disk snapshot receipts differ.")
    versions = {key: version(key) for key in ("torch", "transformers")}
    if versions != archive["versions"]:
        raise ValueError(f"Expected pinned environment {archive['versions']}, found {versions}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    rows = []
    for row in archive["quality"]:
        if len(row["input_ids"]) <= max(PREFILLS) + 1:
            raise ValueError("Missing common cached predictions for this passage.")
        rows.append({"passage": row["passage"], "input_ids": row["input_ids"],
                     "runs": {str(p): {} for p in PREFILLS}})
    for variant in VARIANTS:
        model, _ = model_and_size(folder, variant == "int8")
        for row in rows:
            for prefill in PREFILLS:
                row["runs"][str(prefill)][variant] = score_suffix(model, row["input_ids"], prefill)
        del model
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    return {"snapshot": snapshot, "versions": versions, "engine": torch.backends.quantized.engine,
            "intra_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "cpu": cpu, "quality": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.snapshot.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        parser.error("Choose a new output path outside the snapshot.")
    write_json(args.output, run(args.snapshot))
