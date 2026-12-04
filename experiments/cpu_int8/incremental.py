"""Score the same targets one token at a time with a growing KV cache."""
import argparse
import json
from pathlib import Path

import torch

from measure import HERE, VARIANTS, model_and_size, verify, write_json


@torch.inference_mode()
def score(snapshot, reference):
    assert verify(snapshot) == reference["snapshot"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = reference["engine"]
    assert str(torch.__version__) == reference["versions"]["torch"]
    rows = [{"passage": r["passage"], "input_ids": r["input_ids"]} for r in reference["quality"]]
    for key in VARIANTS:
        model, _ = model_and_size(snapshot, key == "int8")
        for r in rows:
            top1, nll = [], []
            past = None
            ids = torch.tensor(r["input_ids"], dtype=torch.long)
            for i in range(len(ids) - 1):
                output = model(ids[i:i+1].view(1,1), past_key_values=past, use_cache=True)
                scores = output.logits[:, -1]
                past = output.past_key_values
                top1.append(scores.argmax(-1).item())
                nll.append(torch.nn.functional.cross_entropy(scores, ids[i+1:i+2]).item())
            r[key] = {"top1":top1,"nll":nll}
        del model
    return {"quality":rows, "snapshot":reference["snapshot"], "torch":str(torch.__version__)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--raw", type=Path, default=HERE / "raw.json")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new results path.")
    write_json(args.output, score(args.snapshot, json.loads(args.raw.read_text())))
