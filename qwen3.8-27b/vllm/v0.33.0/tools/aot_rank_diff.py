#!/usr/bin/env python3
"""Compare the Triton reduction kernels stored per TP rank in a vLLM AOT compile cache.

For every entry torch_aot_compile/<hash>/ that has rank_0_0/model and rank_1_0/model, find each
TTGIR function `triton_red_*` inside the pickled artifact, and key it by (name, pointer-argument
count) so that two kernels with the same name but different signatures stay apart. For each key
print the largest i32 block size in its TTGIR (the reduction block, e.g. 2048 or 8192) per rank,
and mark keys whose values differ between ranks.
  aot_rank_diff.py <.../torch_compile_cache/torch_aot_compile> [hash prefix]
"""
import os
import pickletools
import re
import sys
import zlib

FUNC = re.compile(r"tt\.func public @(triton_red_\w+)\(")


def kernels(path):
    out = {}

    def walk(buf, depth=0):
        if depth > 6:
            return
        try:
            ops = list(pickletools.genops(buf))
        except Exception:
            return
        for _, arg, _ in ops:
            if not isinstance(arg, bytes) or len(arg) < 64:
                continue
            if arg[:2] in (b"\x80\x03", b"\x80\x04", b"\x80\x05"):
                walk(arg, depth + 1)
            elif arg[:2] in (b"\x78\x9c", b"\x78\xda"):
                try:
                    walk(zlib.decompress(arg), depth + 1)
                except zlib.error:
                    pass
            elif b"tt.func public @triton_red_" in arg:
                s = arg.decode("utf-8", "ignore")
                m = FUNC.search(s)
                if not m:
                    continue
                sig = s[m.end():].split(") attributes")[0]
                blocks = [int(x) for x in re.findall(r"tensor<(\d+)xi32", s)]
                key = (m.group(1), len(re.findall(r"!tt\.ptr<", sig)))
                out.setdefault(key, set()).add(max(blocks) if blocks else None)

    with open(path, "rb") as f:
        walk(f.read())
    return out


def main():
    aot, prefix = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    for h in sorted(os.listdir(aot)):
        r0, r1 = (os.path.join(aot, h, f"rank_{r}_0", "model") for r in (0, 1))
        if not h.startswith(prefix) or not (os.path.isfile(r0) and os.path.isfile(r1)):
            continue
        k0, k1 = kernels(r0), kernels(r1)
        diff = [k for k in sorted(set(k0) | set(k1)) if k0.get(k) != k1.get(k)]
        print(f"{h[:12]}: {len(set(k0) | set(k1))} reduction kernels, {len(diff)} differ between ranks")
        for k in diff:
            print(f"  {k[0]} ({k[1]} pointer args): rank0 {sorted(k0.get(k, []))} rank1 {sorted(k1.get(k, []))}")


if __name__ == "__main__":
    main()
