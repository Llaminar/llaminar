#!/usr/bin/env python3
"""Write one GGUF file with the first N layers of the released DeepSeek-V4.1 GGUF, for the token sequences of one panel.

usage: slice_gguf_layers.py FIRST_SPLIT.gguf OUT.gguf N HISTORIES.json

Tensors are copied byte for byte, except the n-gram table: it keeps the rows of the retained Engram layers and its full
extent, but the file holds only the rows that the panel's tokens hash to. All others are holes and read as zero, so the file
is valid for these sequences only. Its logits are not those of the released model, because the head follows layer N-1.

Metadata is copied byte for byte, except that per-layer lists are cut, the last retained KV source becomes the candidate
source, and the drafter and split keys are dropped.

HISTORIES.json is the workload of llaminar_model_kld_canary (llaminar.deepseek41-frozen-history.v1).
"""
import argparse
import importlib.util
import json
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np
from reference.deepseek41 import _BLOCK, DeepSeekV41Config, DeepSeekV41Reference, GGUFShards

_spec = importlib.util.spec_from_file_location("deepseek4_slice", ROOT / "scripts/deepseek4/slice_gguf_layers.py")
v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v4)

TABLE, ALIGN, PART = "per_layer_token_embd.weight", 32, 64 << 20


def metadata(head, cut, scalars):
    """Raw entries with arrays cut to their first cut[key] items and the given scalars replaced."""
    out = []
    count, = struct.unpack_from("<Q", head, 16)
    for key, kind, start, value, end in v4.walk(head, 24, count):
        short = key.removeprefix("deepseek41.")
        if key.startswith("split.") or short.startswith("dspark."):
            continue
        if short in scalars:
            out.append(head[start:value] + struct.pack("<" + v4.SCALAR[kind], scalars[short]))
        elif short in cut:
            element, length = struct.unpack_from("<IQ", head, value)
            if length < cut[short]:
                raise ValueError(f"{key} has {length} entries, needs {cut[short]}")
            size = cut[short] * struct.calcsize("<" + v4.SCALAR[element])
            out.append(head[start:value] + struct.pack("<IQ", element, cut[short]) + head[value + 12:value + 12 + size])
        else:
            out.append(head[start:end])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("layers", type=int)
    parser.add_argument("histories", type=Path)
    a = parser.parse_args()
    source = GGUFShards(a.first)
    c = DeepSeekV41Config.from_metadata(source.metadata)
    kv, index, engram = ([layer for layer in layers if layer < a.layers] for layers in (c.kv_sources, c.index_sources, c.engram_layers))
    if not 0 < a.layers <= c.n_layer or not kv or not engram:
        parser.error("the slice needs a KV source and an Engram layer")
    heads = len(engram) * (c.engram_ngram - 1) * c.engram_heads
    cut = {"attention.compress_ratios": a.layers, "swiglu_clamp_exp": a.layers, "swiglu_clamp_shexp": a.layers,
           "attention.kv_source_layers": len(kv), "attention.indexer.source_layers": len(index), "ple.layers": len(engram),
           "ple.layer_multipliers": len(engram) * c.engram_ngram, "ple.head_offsets": heads, "ple.head_vocab_sizes": heads}
    keys = metadata(a.first.read_bytes(), cut, {"block_count": a.layers, "attention.indexer.candidate_source_layer": kv[-1]})

    hasher, rows = DeepSeekV41Reference(c, source), []
    for case in json.loads(a.histories.read_text())["cases"]:
        rows.append(hasher.engram_rows(case["prompt_ids"] + case["continuation_ids"])[:, :len(engram)].reshape(-1))
    rows = np.unique(np.concatenate(rows))

    # The table comes last, so everything before it is dense.
    keep = [n for n in source.tensors if n != TABLE and (not (m := re.match(r"blk\.(\d+)\.", n)) or int(m[1]) < a.layers)] + [TABLE]
    infos, copies, offset = b"", [], 0
    for name in keep:
        view, begin, dims, kind = source.tensors[name]
        dims = [dims[0], sum(c.engram_primes[:heads])] if name == TABLE else dims
        values, width = _BLOCK[kind]
        size = int(np.prod(dims, dtype=np.int64)) // values * width
        infos += struct.pack("<Q", len(name)) + name.encode() + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
        if name == TABLE:
            stride = dims[0] // values * width
            copies += [(view, begin + int(r) * stride, offset + int(r) * stride, stride) for r in rows]
        else:
            copies += [(view, begin + at, offset + at, min(PART, size - at)) for at in range(0, size, PART)]
        offset += size + -size % ALIGN
    header = b"GGUF" + struct.pack("<IQQ", 3, len(keep), len(keys)) + b"".join(keys) + infos
    header += bytes(-len(header) % ALIGN)

    with open(a.out, "xb") as out:
        out.truncate(len(header) + offset)
        os.pwrite(out.fileno(), header, 0)

        def copy(part):
            view, begin, to, size = part
            data = memoryview(view)[begin:begin + size]
            done = 0
            while done < size:
                done += os.pwrite(out.fileno(), data[done:], len(header) + to + done)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(copy, copies))
    stat = a.out.stat()
    print(json.dumps({"layers": a.layers, "tensors": len(keep), "bytes": stat.st_size, "stored_bytes": stat.st_blocks * 512, "table_rows": len(rows)}))


if __name__ == "__main__":
    main()
