"""Measure dynamic quantization of decoder linear layers on a pinned CPU model."""
import argparse
from importlib.metadata import version
import json
import platform
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import torch
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.ao.quantization import quantize_dynamic
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "smollm2_cpu"))
from gate import verify, write_json

VARIANTS = ("fp32", "int8")
CONTEXTS = (16, 40)
STEPS = 8
REPEATS = 4


def model_and_size(path, quantized):
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
    decoder_linears = sum(isinstance(m, torch.nn.Linear) for m in model.model.modules())
    if quantized:
        quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    converted = [m for m in model.modules() if isinstance(m, DynamicLinear)]
    expected = decoder_linears if quantized else 0
    assert len(converted) == expected
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert model.lm_head.weight.dtype == torch.float32
    assert all(m.weight().dtype == torch.qint8 for m in converted)
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "model.pt"
        torch.save(model.state_dict(), file)
        size = file.stat().st_size
    return model, {"state_dict_bytes": size, "dynamic_linear_count": len(converted),
                   "decoder_linear_count_before_conversion": decoder_linears}


def greedy(model, ids):
    generated = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, use_cache=True,
        min_new_tokens=STEPS, max_new_tokens=STEPS, pad_token_id=model.config.eos_token_id,
    )
    return generated[0, ids.shape[1]:].tolist()


@torch.inference_mode()
def measure(folder):
    receipt = verify(folder)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    samples = json.loads((HERE / "samples.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    models, sizes = {}, {}
    for key in VARIANTS:
        models[key], sizes[key] = model_and_size(folder, key == "int8")
    quality = []
    for index, text in enumerate(samples["quality_texts"]):
        ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        row = {"passage": index, "input_ids": ids[0].tolist()}
        for key in VARIANTS:
            scores = models[key](ids, use_cache=False).logits[0, :-1]
            nll = torch.nn.functional.cross_entropy(scores, ids[0, 1:], reduction="none")
            row[key] = {"top1": scores.argmax(-1).tolist(), "nll": nll.tolist()}
        quality.append(row)
    timing = []
    for index, text in enumerate(samples["timing_texts"]):
        tokens = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        for context in CONTEXTS:
            ids = tokens[:, :context]
            assert ids.shape[1] == context
            for key in VARIANTS:
                greedy(models[key], ids)
            for pair in range(REPEATS):
                order = VARIANTS if pair % 2 == 0 else VARIANTS[::-1]
                row = {"passage": index, "context": context, "pair": pair, "order": list(order)}
                for key in order:
                    start = perf_counter()
                    output = greedy(models[key], ids)
                    row[key] = {"seconds": perf_counter()-start, "ids": output}
                timing.append(row)
    return {
        "snapshot": receipt, "versions": {k:version(k) for k in ("torch", "transformers")},
        "cpu": next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                     if s.startswith("model name")), platform.machine()) if Path("/proc/cpuinfo").exists() else platform.machine(),
        "engine": torch.backends.quantized.engine, "intra_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "steps": STEPS,
        "sizes": sizes, "quality": quality, "timing": timing,
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("snapshot", type=Path)
    args.add_argument("output", type=Path)
    parsed = args.parse_args()
    if parsed.output.exists():
        args.error("Choose a new results path.")
    write_json(parsed.output, measure(parsed.snapshot))
