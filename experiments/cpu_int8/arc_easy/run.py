"""Score the fixed ARC-Easy subset using separate cached candidate branches."""
import argparse
import copy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import model_and_size, verify, write_json

REV = '210d026faf9955653af8916fad021475a3f00453'
PARQUET_SHA = '4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177'
N = 64


def load_items(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARQUET_SHA:
        raise ValueError('ARC-Easy test parquet digest differs')
    eligible = []
    for row in pq.read_table(path).to_pylist():
        answers = [s.strip() for s in row['choices']['text']]
        labels = row['choices']['label']
        if (row['question'].strip() and len(answers) == len(set(answers)) == 4
                and all(answers) and len(labels) == len(set(labels)) == 4 and row['answerKey'] in labels):
            eligible.append(row)
    if len(eligible) < N or len({row['id'] for row in eligible}) != len(eligible):
        raise ValueError('Insufficient eligible items or duplicate IDs')
    ranked = sorted(eligible, key=lambda row: (
        hashlib.sha256(('arc-int8-v1/' + row['id']).encode()).hexdigest(), row['id']))
    return len(eligible), ranked[:N]


def tokenize(tokenizer, row):
    prompt = 'Question: ' + row['question'].strip() + '\nAnswer:'
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)
    prefix = encode(prompt)
    options = []
    for answer in row['choices']['text']:
        all_ids = encode(prompt + ' ' + answer.strip())
        if all_ids[:len(prefix)] != prefix or len(all_ids) == len(prefix):
            raise ValueError(f"Invalid tokenization boundary in {row['id']}")
        options.append(all_ids[len(prefix):])
    return prefix, options


@torch.inference_mode()
def option_scores(model, prefix, options):
    prefill = model(torch.tensor([prefix]), use_cache=True)
    scores = []
    for option in options:
        past = copy.deepcopy(prefill.past_key_values)
        logits = prefill.logits[0, -1]
        token_logps = []
        for i, token in enumerate(option):
            token_logps.append(torch.log_softmax(logits, dim=-1)[token].item())
            if i + 1 < len(option):
                out = model(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]
        scores.append(token_logps)
    return scores


def run(snapshot, parquet):
    versions = {k: version(k) for k in ('torch', 'transformers', 'pyarrow')}
    if versions['torch'] != '2.8.0+cpu' or versions['transformers'] != '4.55.4':
        raise ValueError(f'Unexpected model runtime {versions}')
    receipt = verify(snapshot)
    n_eligible, rows = load_items(parquet)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = 'x86'
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    encoded = [tokenize(tokenizer, row) for row in rows]
    result = [{'id': row['id'], 'labels': row['choices']['label'], 'gold': row['answerKey'],
               'prompt_tokens': len(prefix), 'answer_lengths': list(map(len, options))}
              for row, (prefix, options) in zip(rows, encoded, strict=True)]
    model_details = {}
    for name in ('fp32', 'int8'):
        model, model_details[name] = model_and_size(snapshot, name == 'int8')
        for r, (prefix, options) in zip(result, encoded, strict=True):
            r[name] = option_scores(model, prefix, options)
        del model
    cpuinfo = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith('model name')), platform.machine()) if cpuinfo.exists() else platform.machine()
    return {'dataset_revision': REV, 'parquet_sha256': PARQUET_SHA, 'eligible': n_eligible,
            'protocol_sha256': hashlib.sha256((HERE / 'PROTOCOL.md').read_bytes()).hexdigest(),
            'snapshot': receipt, 'versions': versions, 'cpu': cpu, 'quant_backend': torch.backends.quantized.engine,
            'intra_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'model_details': model_details, 'items': result}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('parquet', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.output.exists() or args.snapshot.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        p.error('Choose an unused path outside the snapshot.')
    write_json(args.output, run(args.snapshot, args.parquet))
