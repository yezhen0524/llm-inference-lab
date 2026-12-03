# SmolLM2 预训练模型复现与 KV Cache 正确性检查

**适用时机**　12 月 20 日后，在已有 PyTorch 环境中先取得 CPU FP32 结果。首次准备约需 272 MB 下载空间，另外预留模型推理内存。选择 135M base 模型是为了在笔记本和台式机上使用相同权重与 tokenizer。输入为英文补全文本。

## 一次准备，离线复用

在解压目录执行。prepare 仅依赖 Python 标准库，需要访问 Hugging Face。首次下载使用新目录，可将完整目录复制到另一台机器。

~~~sh
python gate.py prepare snapshot
python gate.py verify snapshot
python gate.py run snapshot --device cpu --out results/cpu.json
~~~

run 需要可导入的 PyTorch、Transformers、NumPy 和 safetensors，以及支持本模型的 tokenizer 依赖。工具记录运行时软件版本。保留成功环境的包清单供下一次复现，例如执行 `python -m pip freeze > results/environment.txt`。首次验证使用 FP32 和 eager attention。Windows 的 PowerShell 与 Linux 可使用相同的验证命令。

之后可在对应设备环境分别执行。

~~~sh
python gate.py run snapshot --device cuda --out results/cuda.json
python gate.py run snapshot --device xpu --out results/xpu.json
~~~

## 模型身份

模型为 HuggingFaceTB/SmolLM2-135M，固定 revision 为 `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`。权重 SHA-256 为 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`。prepare 向固定 revision 请求文件元数据，核对权重 SHA-256 和其他文件的 Git blob ID，保存在临时目录，全部通过才交付 snapshot。verify 和每次 run 会重算 SHA-256。离线收据用于发现拷贝后的损坏，请连同首次获取的可信收据一同归档。

[官方模型记录](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [官方权重摘要](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/model.safetensors)

## 实验怎样判断正确

同一台设备、同一组权重和输入运行两条路径。参考路径每一步对完整前缀重算，缓存路径第一次处理完整 prompt，之后只处理一个新 token 并传入上一步 KV cache。每个 case 都重新初始化缓存。四种精确输入长度 1、32、128、512，与两个生成上限 1、8 交叉，共 8 组。遇到 EOS 提前结束。

每一步比较整个词表的最后位置 logits，要求所有值有限、贪心 token ID 相同，且每个候选值与参考值之差满足 `abs(diff) <= 0.001 + 0.0001 * abs(reference)`。这些是本工具选择的初始 FP32 阈值。记录参考结果 top-1 与 top-2 间距、最大绝对误差、两个 token ID 和输入长度，便于区分近似平局与明显偏移。遇到首次分歧时结束该 case，保留发生分歧前的共同前缀。至少观察到一次实际重复使用缓存的步骤才允许总体通过。

| 状态 | 退出码 | 如何解读 |
|---|---:|---|
| passed | 0 | 当前设备全部 case 满足阈值并覆盖了缓存复用 |
| failed | 1 | 查看首个失败 case 的 rows、top_two_gap、max_abs_error，以及总体 cache_reuse_steps |
| blocked | 2 | 查看 error 中的缺失文件、依赖、设备可用性或运行异常 |

CPU、CUDA、XPU 报告各自验证同设备上的完整前缀与缓存前向。若要研究跨设备差异，先核对 snapshot、input_ids、生成参数，再逐项比较 generated 和 stop。某一步的 top-1 发生变化时，后续 token 已经基于不同前缀，应从第一处分歧分析。

## 如何接入已有两个仓库

**Inference**　在同一模型、设备和输入模式下先拿到 passed 报告，再从现有仓库运行已有的计时入口。把示例路径替换为 snapshot 的实际绝对路径。

~~~sh
python -m inference.hf_benchmark --model /absolute/path/to/snapshot --device cpu --dtype float32 --lengths 32 128 --steps 8 --out artifacts/hf_cpu.json
~~~

已有入口会交替运行 cached/full generation 并统计耗时。请一起保存本包输出的身份收据和实际 generated IDs。正确性检查包含每步复制整个词表到 CPU 的开销，性能测量使用仓库原有的专用入口。[对应仓库代码](https://github.com/yezhen0524/llm-inference-lab/blob/779e01785dd4f3157802dbd24895bfb58ee9e08c/inference/hf_benchmark.py)

**Serving**　当后端支持该模型和接口时，从同一 snapshot 启动后端，并记录启动命令、engine 版本及模型标签。以同一请求经由 direct 和 gateway 访问后端。对于这个 base 模型，先核实后端 chat template 的明确配置，再进行 chat contract 测试。模板、special tokens 和输入 ID 均匹配时才比较生成 token。HTTP 字符串比对仅作为接口检查。使用两条路径的实际 usage、终止事件和请求时序做 SLO 评估。[已有后端验收说明](https://github.com/yezhen0524/llm-serving-lab/blob/8d1229e6f657f84c5cb7ababd45174ca926e2b85/docs/backend_acceptance.md)

## 本次执行记录

`checks.txt` 是标准库 unittest 调用的实际输出。测试使用小型夹具检查权重摘要出错时的清理、文件修改、正确和错误的 logits、非有限值、逐步缓存输入、EOS 和分歧停止。运行测试需要 NumPy。真实模型路径的状态见 `current_run.json`。后续用新文件名保存本机实测结果，以保留两次执行的区别。

### 本轮 CPU 环境复现

使用 Python 3.12、CPU 版 PyTorch 2.8.0 和 Transformers 4.55.4。在 Linux 可建立独立环境并在运行前设置线程数，完整的核心包版本见 cpu_environment.json。

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install transformers==4.55.4 numpy
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
~~~

GPU 环境使用与对应驱动匹配的 PyTorch。CPU 基线在 Linux 上取得，Windows 和加速器的可运行性需要对应设备验证。

## 本轮实测结果

CPU FP32 下 8 组 case 通过，36 次逐步 logits 对照，其中 28 次实际复用历史 KV，最大绝对误差 0.000047684。

在仓库提交 779e017 的 hf_benchmark 入口，batch size 1，实际固定生成 8 个 token，每个长度每种模式预热一次，交替次序做 5 对计时。表中倍数取两组中位数之比。30 条原始记录均已复算，15 对 token ID 全部匹配。计时包含生成 API 和 streamer 回调。正确性检查明确选择 eager，计时入口使用其 Transformers 默认 attention 实现。

| 输入 token | 完整重算中位数（s） | 缓存中位数（s） | 中位数之比 | 单对比值范围 |
|---:|---:|---:|---:|---:|
| 32 | 0.937 | 0.526 | 1.78× | 1.66–1.85× |
| 128 | 2.048 | 0.660 | 3.10× | 2.78–3.32× |
| 512 | 9.150 | 1.595 | 5.73× | 5.41–6.01× |

精确计时参数为 `--lengths 32 128 512 --steps 8 --warmup 1 --repeats 5 --device cpu --dtype float32`。原始记录见 cpu_timing.json。
