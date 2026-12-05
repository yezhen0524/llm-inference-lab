# ARC-Easy accuracy after dynamic INT8 quantization

On 64 science questions with published answer keys, SmolLM2-135M in FP32 answered 33 correctly (51.56%). Quantizing the decoder's 210 linear layers to dynamic INT8 produced 29 correct answers (45.31%), a paired change of −6.25 percentage points. The models selected the same option on 52 questions. Of the 12 changed answers, six went from correct to wrong, two from wrong to correct and four from one incorrect option to a different incorrect option.

| On the same question | INT8 correct | INT8 wrong |
|---|---:|---:|
| FP32 correct | 27 | 6 |
| FP32 wrong | 2 | 29 |

Each question changes accuracy by 1.56 points. The exact two-sided McNemar p-value is 0.289 for the eight pairs whose correctness changed. This pilot gives a measured quality tradeoff for this sample and scoring rule. It has insufficient evidence to establish either general degradation or equivalent performance. All results are for CPU cached candidate scoring on this small pretrained model. Neither online request latency nor the model's training overlap with ARC is measured here.

## What the model did

The [scoring protocol and runner](https://github.com/yezhen0524/llm-inference-lab/tree/69c76be36d3609f03dc4e88ebe12400898a3ee58/experiments/cpu_int8/arc_easy) were committed before model inference. Exactly 64 of 2,365 eligible test questions were selected by a fixed hash of their source IDs. Each option was scored as a complete candidate response to `Question: …\nAnswer:` using mean token log probability. Dividing by the number of tokens limits the length penalty from adding log probabilities. Each option receives its own copy of the exact same prompt cache. This is a declared zero-shot likelihood evaluation and may differ from published benchmark protocols.

`predictions.csv` gives the gold key, predicted labels and four mean scores for both models on every question. The four `label_*` columns give the original labels in source order. `raw.json` contains the token log probabilities for all 512 item/model/choice combinations, plus source hashes, software, hardware and model settings. The questions and answer texts can be looked up by ID in [the pinned ARC-Easy test set](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy). See [the original AI2 Reasoning Challenge](https://allenai.org/data/arc) for dataset provenance.

## Reproduce

From the repository root, recompute the summary or the predictions with only Python's standard library:

```sh
python -I experiments/cpu_int8/arc_easy/analyze_arc.py
python -I experiments/cpu_int8/arc_easy/analyze_arc.py --csv
```

For inference, use x86 Linux with CPU PyTorch 2.8.0+cpu, Transformers 4.55.4, PyArrow 21.0.0 and Python 3.12. Download the pinned model and the pinned test data. The runner checks the source hashes and refuses to overwrite an existing output file.

```sh
python experiments/smollm2_cpu/gate.py prepare snapshot
curl --fail --location 'https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet' --output arc-easy-test.parquet
python experiments/cpu_int8/arc_easy/run.py snapshot arc-easy-test.parquet /tmp/arc-new.json
python -I experiments/cpu_int8/arc_easy/analyze_arc.py /tmp/arc-new.json
```
