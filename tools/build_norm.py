"""Offline build. The operator only needs a compatible CUDA driver at runtime."""

import sys
from pathlib import Path

from cuda.bindings import nvrtc

root = Path(__file__).resolve().parents[1] / "rs_fast_vae"


def checked(result):
    if result[0]:
        raise RuntimeError(str(result[0]))
    return result[1] if len(result) > 1 else None


for target in sys.argv[1:] or ["89", "120"]:
    sm = int(target)
    code = (root / "norm.cu").read_bytes()
    program = checked(nvrtc.nvrtcCreateProgram(code, b"norm.cu", 0, [], []))
    try:
        options = [f"--gpu-architecture=sm_{sm}".encode(), b"--fmad=false", b"--ftz=false"]
        checked(nvrtc.nvrtcCompileProgram(program, len(options), options))
        binary = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, binary))
        (root / f"norm-sm{sm}.cubin").write_bytes(binary)
    finally:
        nvrtc.nvrtcDestroyProgram(program)
