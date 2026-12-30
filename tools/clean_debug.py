"""Remove local source directories only in CUDA ELF line-number tables."""

import re
import struct

_LINE_TABLES = {b".debug_line", b".nv_debug_line_sass", b".nv.merc.debug_line"}
_SOURCE = re.compile(rb"(?:/|[A-Za-z]:[\\/])[^\x00]*?[\\/]rs_fast_vae(?:[\\/]wan)?(?=\x00)")


def clean_debug(data):
    if not data.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("Expected 64-bit little-endian ELF")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, index = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * stride) for i in range(count)]
    start, size = sections[index][4:6]
    names = data[start : start + size]
    out = bytearray(data)

    def anonymous(match):
        suffix = match[0].replace(b"\\", b"/").split(b"/rs_fast_vae")[-1]
        return (b"rs_fast_vae" + suffix).rjust(len(match[0]), b"/")

    for pos, kind, flags, _, start, size, *_ in sections:
        name = names[pos:].split(b"\0", 1)[0]
        if name in _LINE_TABLES and kind == 1 and not flags & 6:
            out[start : start + size] = _SOURCE.sub(anonymous, data[start : start + size])
    for _, kind, flags, _, start, size, *_ in sections:
        if (flags & 6 or kind != 1) and out[start : start + size] != data[start : start + size]:
            raise ValueError("Unsafe ELF overlap")
    if len(out) != len(data):
        raise ValueError("ELF size changed")
    return bytes(out)
