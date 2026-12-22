#!/usr/bin/env python3
"""Write a single-file GGUF holding the first N main layers of a (split) DeepSeek-V4 GGUF.

usage: slice_gguf_layers.py FIRST_SPLIT.gguf OUT.gguf N

Every kept tensor is copied byte for byte with its original type, name and
shape; metadata is copied byte for byte except: ``<arch>.block_count`` is set
to N, the per-layer arrays (``<arch>.attention.compress_ratios``,
``<arch>.swiglu_clamp_exp``, ``<arch>.swiglu_clamp_shexp``) are truncated to
their first N entries and every ``split.*`` key is dropped, so the result is a
single file that no longer declares shard siblings.

The output is a TEST model: it holds real layer shapes and real layer weights
of the release checkpoint, but its logits are not the released model's because
the output head follows layer N-1 instead of the final layer. Never present
results on it as real-model accuracy.

A receipt JSON (``OUT.gguf.json``) is written next to the output with the
source path, N, source/destination layer counts, tensor count, byte count and
the SHA-256 of the written file.

Validation: N must satisfy 1 <= N <= the source ``block_count``, the input
must be a GGUF v3 (or a split set whose first shard is), and the output must
not already exist. All failures are hard errors on stderr with exit 1; the
output file is only created after the whole plan is validated.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from reference.loaders.gguf_parser import GGUFParser

# GGUF metadata value type codes (GGUFValueType, v3).
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
# Architecture-relative names of the per-layer metadata arrays that must be
# cut to N together with block_count (DeepSeek-V4 GGUF export layout).
PER_LAYER = ('attention.compress_ratios', 'swiglu_clamp_exp', 'swiglu_clamp_shexp')

MAGIC = 0x46554747


def walk(buf, pos, kv_count):
    """Yield (key, value_type, key_start, value_start, end) for each metadata entry.

    The spans are exact offsets into the raw header bytes so unchanged entries
    can be re-emitted byte for byte instead of re-encoded.
    """
    def string(p):
        n, = struct.unpack_from('<Q', buf, p)
        return buf[p + 8:p + 8 + n], p + 8 + n

    def skip(t, p):
        if t in SCALAR:
            return p + struct.calcsize('<' + SCALAR[t])
        if t == 8:
            return string(p)[1]
        if t == 9:
            et, n = struct.unpack_from('<IQ', buf, p)
            p += 12
            if et in SCALAR:
                return p + n * struct.calcsize('<' + SCALAR[et])
            for _ in range(n):
                p = skip(et, p)
            return p
        raise ValueError(f'unknown GGUF value type {t}')
    for _ in range(kv_count):
        start = pos
        key, pos = string(pos)
        t, = struct.unpack_from('<I', buf, pos)
        pos += 4
        end = skip(t, pos)
        yield key.decode(), t, start, pos, end
        pos = end


def validate(parser, first, out, layers):
    """Validate the whole slice plan; raise ValueError on any violation."""
    arch = parser.metadata.get('general.architecture')
    if not arch:
        raise ValueError(f'{first}: missing general.architecture')
    total = parser.metadata.get(f'{arch}.block_count')
    if total is None:
        raise ValueError(f'{first}: missing {arch}.block_count')
    if not 1 <= layers <= total:
        raise ValueError(f'N must satisfy 1 <= N <= {total} (source block_count); got {layers}')
    if not out.parent.is_dir():
        raise ValueError(f'output directory does not exist: {out.parent}')
    if out.exists():
        raise ValueError(f'output must be fresh: {out}')


def main(first, out, layers):
    """Slice ``first`` (a GGUF v3, possibly the first shard of a split set) to ``out`` with N layers."""
    first, out, layers = Path(first), Path(out), int(layers)
    parser = GGUFParser(first)
    sizes = []  # (memoryview, byte size) per kept tensor; released before parser.close()
    parser.open()
    parser.parse()
    try:
        validate(parser, first, out, layers)
        arch = parser.metadata['general.architecture']
        total = parser.metadata[f'{arch}.block_count']

        head = first.read_bytes()[:64 << 20]
        magic, version, _, kv_count = struct.unpack_from('<IIQQ', head, 0)
        if magic != MAGIC:
            raise ValueError(f'{first}: not a GGUF (bad magic)')
        if version != 3:
            raise ValueError(f'{first}: unsupported GGUF version {version} (need 3)')

        # Metadata: copy raw spans, rewriting block_count and the per-layer
        # arrays in place and dropping every split.* key.
        kvs = []
        for key, t, start, value, end in walk(head, 24, kv_count):
            short = key[len(arch) + 1:] if key.startswith(arch + '.') else None
            if key.startswith('split.'):
                continue
            if short == 'block_count':
                if t not in SCALAR:
                    raise ValueError(f'{key}: not a scalar ({t})')
                kvs.append(head[start:value] + struct.pack('<' + SCALAR[t], layers))
            elif short in PER_LAYER:
                et, n = struct.unpack_from('<IQ', head, value)
                if t != 9 or et not in SCALAR or n < layers:
                    raise ValueError(f'{key}: not an array of scalars with >= N entries')
                width = struct.calcsize('<' + SCALAR[et])
                kvs.append(head[start:value] + struct.pack('<IQ', et, layers) +
                           head[value + 12:value + 12 + layers * width])
            else:
                kvs.append(head[start:end])

        # Keep every tensor of the first N layers plus the non-layer tensors
        # (embeddings, output projection, ...), in aggregate shard order.
        tensors = parser.tensors.values() if isinstance(parser.tensors, dict) else parser.tensors
        keep = [t for t in tensors
                if not (m := re.match(r'blk\.(\d+)\.', t.name)) or int(m.group(1)) < layers]
        align = int(parser.metadata.get('general.alignment', 32))
        pad = lambda n: (-n) % align

        infos, offset = [], 0
        for t in keep:
            data = parser.read_tensor_data(t)
            size = len(data)
            name = t.name.encode()
            # GGUF stores tensor dimensions in the reverse of the parser's
            # row-major order; write the original on-disk order back.
            infos.append(struct.pack('<Q', len(name)) + name +
                         struct.pack('<I', len(t.dimensions)) +
                         struct.pack(f'<{len(t.dimensions)}Q', *reversed(t.dimensions)) +
                         struct.pack('<IQ', int(t.type), offset))
            sizes.append((data, size))
            offset += size + pad(size)

        header = struct.pack('<IIQQ', magic, version, len(keep), len(kvs)) + \
            b''.join(kvs) + b''.join(infos)

        digest = hashlib.sha256()
        with out.open('xb') as f:
            def write(b):
                f.write(b)
                digest.update(b)
            write(header)
            write(b'\0' * pad(len(header)))
            for data, size in sizes:
                for i in range(0, size, 256 << 20):
                    write(data[i:i + (256 << 20)])
                write(b'\0' * pad(size))

        receipt = dict(schema='llaminar.pcai.sliced-test-gguf.v1',
                       source_first_split=str(first), layers=layers, source_layers=total,
                       tensors=len(keep), bytes=out.stat().st_size, sha256=digest.hexdigest(),
                       note="TEST model: first N real layers; logits are not the released model's")
        Path(str(out) + '.json').write_text(json.dumps(receipt, indent=1))
        return receipt
    finally:
        for view, _ in sizes:  # release the mmap-backed views before the parsers close
            view.release()
        parser.close()


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('first', help='first split of the source GGUF (e.g. ...-00001-of-00005.gguf)')
    ap.add_argument('out', help='output single-file GGUF (must not exist)')
    ap.add_argument('n', type=int, help='number of main layers to keep (1 <= N <= block_count)')
    args = ap.parse_args(argv)
    try:
        print(json.dumps(main(args.first, args.out, args.n)))
    except ValueError as e:
        print(f'slice_gguf_layers.py: error: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(cli())
