#!/usr/bin/env python3
"""Report the llaminar2_core shared-library link layout and guard the host span.

The CUDA/HIP device images are hoisted before .rodata by
cmake/CoreDeviceImageSections.ld because they are referenced only through
absolute 64-bit pointers, while host code and host data must stay inside
the x86-64 PC32 window (+-2 GiB). This wrapper runs after the real link,
prints the measured section layout and fails fast if the host-side
code<->data span approaches the 2 GiB limit, so the first build reports the
exact HIP section names and sizes CI can produce and this pod cannot.

RULE_LAUNCH_LINK contract: the real link command is appended to argv.
"""
import os
import struct
import subprocess as sp
import sys

# Sections that hold device images: pure data behind absolute pointers.
DEVICE_PREFIXES = ('.nv_fatbin', '__nv_relfatbin', '.hip_fatbin',
                   '__CLANG_OFFLOAD_BUNDLE__', '.offload')
# Host-side span budget; the PC32 window is 2^31 bytes. Keep a quarter-GiB
# headroom against alignment growth and new host data.
SPAN_BUDGET = 1.9 * 1024**3


def parse_sections(data):
    """Return [(name, addr, size, alloc)] for a 64-bit little-endian ELF."""
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3A)
    secs = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
            for i in range(shnum)]
    s = secs[shstrndx]
    names = data[s[4]:s[4] + s[5]]
    def name(off):
        return names[off:names.index(b'\0', off)].decode()
    out = []
    for x in secs:
        n = name(x[0])
        out.append((n, x[3], x[5], bool(x[2] & 0x2)))  # SHF_ALLOC = 0x2
    return out


def main(args):
    rc = sp.run(args).returncode
    if rc:
        return rc
    output = None
    try:
        output = args[args.index('-o') + 1]
    except (ValueError, IndexError):
        return 0
    if not output.endswith('.so') or 'llaminar2_core' not in output:
        return 0
    if not os.path.exists(output):
        return 0
    try:
        sections = parse_sections(open(output, 'rb').read())
    except Exception as exc:  # never mask a good link; report and continue
        print(f'CoreLinkLayout: could not parse {output}: {exc}',
              file=sys.stderr)
        return 0
    device = sum(size for name, _, size, alloc in sections
                 if alloc and name.startswith(DEVICE_PREFIXES))
    text_min = None
    host_max = 0
    for name, addr, size, alloc in sections:
        if not alloc:
            continue
        if name.startswith(DEVICE_PREFIXES):
            continue
        if name.startswith('.text'):
            text_min = addr if text_min is None else min(text_min, addr)
        if addr:
            host_max = max(host_max, addr + size)
    host_span = (host_max - text_min) if text_min is not None else 0
    big = sorted(((name, size) for name, _, size, alloc in sections
                  if alloc and size > 16 * 1024 * 1024),
                 key=lambda t: -t[1])
    print(f'CoreLinkLayout: device images {device / 2**20:.1f} MiB; '
          f'host code->data span {host_span / 2**20:.1f} MiB')
    for name, size in big:
        print(f'CoreLinkLayout:   {name} {size / 2**20:.1f} MiB')
    if host_span >= SPAN_BUDGET:
        print(f'CoreLinkLayout: FATAL host span {host_span / 2**20:.1f} MiB '
              f'within {SPAN_BUDGET / 2**20:.1f} MiB of the PC32 window; '
              f'hoist more device-image sections or reduce host data',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
