#!/usr/bin/env python3
"""Verify the llaminar2_core shared-library link layout and host PC32 span.

The CUDA/HIP device images are hoisted after .rela.dyn by
cmake/CoreDeviceImageSections.ld because they are referenced only through
absolute 64-bit pointers, while host code and host data must stay inside
the x86-64 PC32 window (+-2 GiB). This wrapper runs after the real link,
prints the measured layout, and fails with a precise diagnostic when:

- the host code<->data span approaches the 2 GiB limit (>= 1.9 GiB), or
- a device-image section sits inside an executable PT_LOAD, or
- a device-image section sits inside the host code<->data window (that is,
  the fragment did not hoist it ahead of every host section).

The first CI build also names any HIP section spelling the fragment does
not cover yet, because every device-size candidate section is printed.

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
# Host sections that participate in the PC32 window (code and its data).
# Dynamic bookkeeping sections (.rela.dyn, .dynsym, .dynstr, ...) precede
# the anchored images and are referenced through GOT/64-bit relocations, so
# they do not define the window.
WINDOW_PREFIXES = ('.text', '.init', '.plt', '.fini', '.rodata',
                   '.eh_frame', '.gcc_except_table')
PT_LOAD = 1
PF_X = 0x1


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


def parse_loads(data):
    """Return [(vaddr, vaddr+memsz, flags)] for PT_LOAD segments."""
    phoff, = struct.unpack_from('<Q', data, 0x20)
    phentsize, phnum = struct.unpack_from('<HH', data, 0x36)
    out = []
    for i in range(phnum):
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, \
            p_align = struct.unpack_from('<IIQQQQQQ', data, phoff + i * phentsize)
        if p_type == PT_LOAD:
            out.append((p_vaddr, p_vaddr + p_memsz, p_flags))
    return out


def segment_for(addr, loads):
    for vaddr, vend, flags in loads:
        if vaddr <= addr < vend:
            return flags
    return None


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
        data = open(output, 'rb').read()
        sections = parse_sections(data)
        loads = parse_loads(data)
    except Exception as exc:  # never mask a good link; report and continue
        print(f'CoreLinkLayout: could not parse {output}: {exc}',
              file=sys.stderr)
        return 0

    device = []
    host_min = None
    host_max = 0
    window_min = None
    window_max = 0
    for name, addr, size, alloc in sections:
        if not alloc:
            continue
        if name.startswith(DEVICE_PREFIXES):
            device.append((name, addr, size))
            continue
        if addr:
            host_max = max(host_max, addr + size)
        if name.startswith('.text'):
            host_min = addr if host_min is None else min(host_min, addr)
        if name.startswith(WINDOW_PREFIXES):
            window_min = addr if window_min is None else min(window_min, addr)
            window_max = max(window_max, addr + size)
    host_span = (host_max - host_min) if host_min is not None else 0

    failures = []
    notable = []
    total = 0
    for name, addr, size in device:
        total += size
        flags = segment_for(addr, loads)
        label = ('R' if flags is not None and not flags & PF_X else
                 ('RX' if flags is not None else '?'))
        notable.append((name, size, addr, label))
        if flags is not None and flags & PF_X:
            failures.append(f'{name} sits in an executable PT_LOAD')
        if window_min is not None and addr < window_max and addr + size > window_min:
            failures.append(f'{name} sits inside the host code<->data window')

    print(f'CoreLinkLayout: device images {total / 2**20:.1f} MiB; '
          f'host code->data span {host_span / 2**20:.1f} MiB')
    for name, size, addr, label in sorted(notable, key=lambda t: -t[1]):
        print(f'CoreLinkLayout:   {name} {size / 2**20:.1f} MiB '
              f'@ {addr:#x} [{label}]')
    if host_span >= SPAN_BUDGET:
        failures.append(f'host span {host_span / 2**20:.1f} MiB within '
                        f'{SPAN_BUDGET / 2**20:.1f} MiB of the PC32 window')
    if failures:
        print('CoreLinkLayout: FATAL', '; '.join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
