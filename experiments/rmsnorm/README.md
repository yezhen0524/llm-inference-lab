# Weighted RMSNorm from hand calculation to Ada compilation

For each input row, compute y[j] = w[j] x[j] / sqrt(mean(x²) + epsilon). This harness checks a Triton FP32 kernel against an independent C++17 implementation with FP64 accumulation and the PyTorch functional operation. One program handles a row; columns beyond its true width have masked loads and stores. The reduction denominator is the logical width even when the block is larger.

## Checks completed

CPU interpreter, torch 2.8.0+cpu, Triton 3.4.0, Python 3.12.16, Linux with c++. Widths 1, 5, 64, 257 and 1024 passed the reference checks, maximum absolute deviation 4.77e−7. Two input layouts have extra row padding; multirow cases include a zero row. An offline Triton compilation produced sm_89 PTX and ELF cubins for all five widths. See cpu_interpreter.json and compile_sm89.json. Compiler output hashes are recorded for this environment and may vary with toolchain paths or versions.

From the repository root in an isolated Linux environment with a C++ compiler, PyTorch and Triton 3.4.0:

    TRITON_INTERPRET=1 python experiments/rmsnorm/check.py --device cpu --output /tmp/rmsnorm-cpu.json
    python experiments/rmsnorm/compile_sm89.py

On a CUDA-enabled Linux environment with the GPU visible, leave TRITON_INTERPRET unset and run:

    python experiments/rmsnorm/check.py --device cuda --output rmsnorm-gpu.json

The CUDA entry checks both implementations on the actual 256 × 1024 tensors passed to the timer. It copies those inputs to the host for the C++ reference before timing and saves the observed errors under benchmark_input_check. The CPU interpreter verified 262,144 FP32 outputs per implementation at this shape, with maximum absolute error 1.91e−6 for each. The CPU and CUDA random generators may produce different values for seed 42. A failed numerical check stops the run before timing.

For Windows hosts, run this Linux harness inside an existing GPU-enabled Linux/WSL2 environment with a C++ compiler. The runner builds reference.cpp as a Linux shared object. In that environment, the following read-only checks confirm the compiler, Python libraries and GPU visibility before a CUDA run:

    c++ --version
    python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())"

After validation, the runner times twenty alternating pairs on the same 256 × 1024 tensor using CUDA events, ten warmup calls per implementation and fifty calls per timed interval. Both eager entry points return a freshly allocated output. The metric is elapsed time on the stream across each loop divided by the number of calls; host dispatch starvation can affect it. GPU timings are pending. Interpreter timing is deliberately omitted.

## Worked exercise

Choose x = [3, 4], w = [2, 1], epsilon = 0 for this nonzero row. The mean square is 12.5 and y ≈ [1.69706, 1.13137]. Subtracting a row mean would compute a different normalization. For width 5 with an eight-lane block, only five values contribute and the divisor is 5. For a zero row with positive epsilon, the normalized output is zero. For padded rows the next input row starts at its stride, while the contiguous output uses its logical width. These cases expose four different potential indexing or arithmetic mistakes.

References: [Triton interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) and [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html).
