from pathlib import Path

from rs_fast_vae.wan import attention as a

for sm, f, t in ((89, False, False), (120, False, False), (120, True, False), (120, False, True)):
    dst = Path(a.__file__).with_name(a.file_name(sm, f, t))
    dst.write_bytes(a.compile_attention(sm, f, t))
    print(dst.name, dst.stat().st_size)
