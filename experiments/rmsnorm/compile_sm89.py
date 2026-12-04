"""Offline compilation test for Ada sm_89 using Triton 3.4.0."""
import hashlib
import json

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from check import norm_kernel


def main():
    report = []
    for width in (1, 5, 64, 257, 1024):
        block = 1 << (width - 1).bit_length()
        signature = {"X":"*fp32", "W":"*fp32", "Y":"*fp32", "STRIDE":"i32",
                     "WIDTH":"constexpr", "BLOCK":"constexpr", "EPS":"constexpr"}
        src = ASTSource(norm_kernel, signature, constexprs={"WIDTH":width, "BLOCK":block, "EPS":1e-5})
        kernel = compile(src, target=GPUTarget("cuda", 89, 32))
        assert ".target sm_89" in kernel.asm["ptx"]
        cubin = kernel.asm["cubin"]
        assert cubin.startswith(b"\x7fELF")
        report.append({"width":width, "target":"sm_89", "cubin_bytes":len(cubin),
                       "sha256":hashlib.sha256(cubin).hexdigest()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
