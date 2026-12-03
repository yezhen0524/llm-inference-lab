"""SmolLM2 greedy parity gate. Download is an explicit subcommand."""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
WEIGHT = "model.safetensors"
SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
FILES = (WEIGHT, "config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json")
PROMPT = "Explain the relationship between memory bandwidth and autoregressive decoding. "


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, allow_nan=False)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(folder):
    if folder.exists():
        raise ValueError(f"Destination already exists: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true", timeout=60) as f:
        meta = json.load(f)
    if meta["sha"] != REV or meta["id"] != MODEL:
        raise ValueError("Unexpected identity in Hub metadata")
    entries = {item["rfilename"]: item for item in meta["siblings"]}
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        hashes = {}
        for name in FILES:
            entry = entries[name]
            path = staging / name
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", timeout=120) as src, path.open("wb") as dst:
                copyfileobj(src, dst, length=1024 * 1024)
            hashes[name] = digest(path)
            if path.stat().st_size != entry["size"]:
                raise ValueError(f"Size mismatch: {name}")
            if name == WEIGHT:
                if hashes[name] != SHA:
                    raise ValueError("Published weight digest mismatch")
            elif digest(path, git=True) != entry["blobId"]:
                raise ValueError(f"Git object mismatch: {name}")
        write_json(staging / "receipt.json", dict(model=MODEL, revision=REV, files=hashes))
        staging.rename(folder)


def verify(folder):
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    if receipt["model"] != MODEL or receipt["revision"] != REV or set(receipt["files"]) != set(FILES):
        raise ValueError("Unexpected receipt identity or file set")
    if set(p.name for p in folder.iterdir()) != set(FILES) | {"receipt.json"}:
        raise ValueError("Snapshot contains missing or additional files")
    if receipt["files"][WEIGHT] != SHA:
        raise ValueError("Unrecognized weight digest")
    for name in FILES:
        if digest(folder / name) != receipt["files"][name]:
            raise ValueError(f"Changed snapshot file: {name}")
    return receipt


def assess(reference, candidate):
    import numpy as np
    a, b = np.asarray(reference, dtype=np.float32), np.asarray(candidate, dtype=np.float32)
    if a.ndim != 1 or a.size < 2 or b.shape != a.shape:
        raise ValueError("Incompatible vocabulary vectors")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return dict(passed=False, reason="nonfinite")
    ref_id, test_id = int(np.argmax(a)), int(np.argmax(b))
    best = np.partition(a, -2)[-2:]
    close = bool(np.allclose(b, a, rtol=1e-4, atol=1e-3))
    return dict(passed=ref_id == test_id and close, reference_id=ref_id, candidate_id=test_id,
                close=close, max_abs_error=float(np.max(np.abs(b-a))), top_two_gap=float(best.max()-best.min()))


def trace_case(prompt, steps, eos, forward):
    prefix, cache, rows, generated = list(prompt), None, [], []
    for step in range(steps):
        ref, _ = forward(prefix, False, None)
        chunk = prefix if step == 0 else prefix[-1:]
        actual, cache = forward(chunk, True, cache)
        if cache is None:
            raise ValueError("Cached forward returned no KV state")
        record = assess(ref, actual)
        rows.append(dict(step=step, cached_input_length=len(chunk), **record))
        if not record["passed"]:
            return dict(passed=False, stop="mismatch", generated=generated, rows=rows)
        token = record["reference_id"]
        generated.append(token)
        prefix.append(token)
        if token == eos:
            break
    return dict(passed=True, stop="eos" if generated[-1] == eos else "length", generated=generated, rows=rows)


def run(folder, device):
    receipt = verify(folder)
    import torch
    import transformers
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    if device != "cpu" and not getattr(torch, device).is_available():
        raise RuntimeError(f"Requested device unavailable: {device}")
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(folder, **opts)
    model = AutoModelForCausalLM.from_pretrained(folder, use_safetensors=True,
                torch_dtype=torch.float32, attn_implementation="eager", **opts).eval().to(device)
    pattern = tok.encode(PROMPT, add_special_tokens=False)
    if not pattern:
        raise ValueError("Empty tokenization")
    def forward(ids, cached, past):
        out = model(input_ids=torch.tensor([ids], device=device),
                    use_cache=cached, past_key_values=past)
        return out.logits[0, -1].detach().float().cpu().numpy(), out.past_key_values
    cases = []
    with torch.inference_mode():
        for length in (1, 32, 128, 512):
            prompt = (pattern * ((length+len(pattern)-1)//len(pattern)))[:length]
            for steps in (1, 8):
                result = trace_case(prompt, steps, tok.eos_token_id, forward)
                cases.append(dict(input_ids=prompt, requested_steps=steps, **result))
    decode_rows = sum(max(0,len(c["rows"])-1) for c in cases)
    return dict(status="passed" if decode_rows and all(c["passed"] for c in cases) else "failed",
                snapshot=receipt, cases=cases, cache_reuse_steps=decode_rows,
                device=device, hardware=(platform.processor() or platform.machine()) if device=="cpu" else getattr(torch,device).get_device_name(0),
                dtype="float32", attention="eager", atol=1e-3, rtol=1e-4, seed=0,
                platform=platform.platform(), python=sys.version, torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, cuda_build=torch.version.cuda)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "verify", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("snapshot", type=Path)
        if name == "run":
            cmd.add_argument("--device", choices=["cpu","cuda","xpu"], default="cpu")
            cmd.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if a.cmd == "prepare":
        prepare(a.snapshot)
    elif a.cmd == "verify":
        print(json.dumps(verify(a.snapshot), indent=2))
    else:
        if a.snapshot.resolve() in (a.out.resolve(), *a.out.resolve().parents):
            parser.error("Choose an output path outside the snapshot")
        report = dict(model=MODEL, revision=REV, device=a.device)
        try:
            report.update(run(a.snapshot, a.device))
        except Exception as exc:
            report.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
        write_json(a.out, report)
        print(report["status"], a.out)
        return {"passed":0,"failed":1,"blocked":2}[report["status"]]
    return 0


if __name__ == "__main__":
    sys.exit(main())
