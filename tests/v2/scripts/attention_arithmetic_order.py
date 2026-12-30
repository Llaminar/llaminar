#!/usr/bin/env python3
"""Prove that the CPU attention and KV codec kernels fix their own floating-point order.

The build step compiles each translation unit twice with its production command, with -ffp-contract=fast and with -ffp-contract=off, and compares the
machine code of every function. GCC fuses a separate multiplication and addition
only under "fast". Equal code therefore means that each fused operation is
written in the source, and that result bytes cannot change with inlining or
with unrelated edits. A control with an open multiply-add has to differ, or
the comparison proves nothing. The test reads the receipt and runs no tool.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'cmake'))
from CPUCodegenEnvelope import target_command  # noqa: E402

# Builds the TurboQuant rotation once, before any request; not an attention kernel.
OUTSIDE = ('generate_rotation_matrix',)
CONTROL = 'float open_order(float a, float b, float c) { return a * b + c; }\n'


def functions(assembly):
    """
    Map each function to its instructions, without label numbers and directives.

    A constant stands in them by its value, so a function that loads another one differs. The
    table of constants belongs to the file: it is no part of the symbol before it.
    """
    typed = set(re.findall(r'^\s*\.type\s+([^\s,]+),\s*[@%]function', assembly, re.M))
    result, constants, alias, body = {}, {}, {}, None
    for line in assembly.splitlines():
        label = re.match(r'([A-Za-z_.][\w.$]*):', line)
        if label and label.group(1).startswith('.LC'):
            body = constants.setdefault(label.group(1), [])
        elif label and not label.group(1).startswith('.L'):
            body = result.setdefault(label.group(1), []) if label.group(1) in typed else None
        elif shared := re.match(r'\s*\.set\s+(\.LC\d+),\s*(\S+)', line):
            alias[shared.group(1)] = shared.group(2)
        elif re.match(r'\s*\.(section|text|data|bss)', line):
            body = None if body is not None and any(body is value for value in constants.values()) else body
        elif body is not None and not re.match(r'\s*\.(size|type|loc|cfi|p2align|align|weak|globl|hidden)', line):
            body.append(line)

    def value(match):
        place = alias.get(match.group(0), match.group(0))
        name = re.match(r'\.LC\d+', place)
        if not name or name.group(0) not in constants:
            raise SystemExit(f'{match.group(0)} has no value in the assembly.')
        # A constant may hold the address of another one.
        content = re.sub(r'\.LC\d+', value, ' '.join(' '.join(constants[name.group(0)]).split()))
        return '{' + content + '}' + place[name.end():]

    return {name: [re.sub(r'\.L(?!C\d)\w+', '.L', re.sub(r'\.LC\d+', value, line)) for line in lines]
            for name, lines in result.items()}


def differing(assemblies):
    """Names of functions whose code depends on the contraction setting."""
    fast, off = map(functions, assemblies)
    return sorted(name for name in fast.keys() | off.keys() if fast.get(name) != off.get(name)), len(fast)


def check_parser():
    """The table of constants belongs to no symbol, and a function that loads another value differs."""
    code = ('\t.type\tdata, {mark}gnu_unique_object\ndata:\n\t.zero\t16\n\t.section\t.rodata\n{table}\t.text\n'
            '\t.type\tkernel, {mark}function\nkernel:\n\tload\t{label}\n\tret\n')
    for mark in '@%':
        one = code.format(mark=mark, table='.LC0:\n\t.long\t1\n', label='.LC0')
        moved = code.format(mark=mark, table='.LC0:\n\t.long\t7\n.LC1:\n\t.long\t1\n', label='.LC1')
        other = code.format(mark=mark, table='.LC0:\n\t.long\t2\n', label='.LC0')
        if differing((one, moved)) != ([], 1) or differing((one, other)) != (['kernel'], 1):
            raise SystemExit('The comparison of assemblies is wrong; its result proves nothing.')


def compile_both(command, directory, source, output):
    """Assembly of one source under both settings; debug data would only add noise."""
    runs = []
    for setting in ('fast', 'off'):
        target = output.with_suffix(f'.{setting}.s')
        extra = ['-MD', '-MF', str(output.with_suffix('.d')), '-MT', str(output)] if setting == 'fast' else []
        runs.append((target, subprocess.Popen(
            [*command, '-g0', f'-ffp-contract={setting}', *extra, '-S', str(source), '-o', str(target)],
            cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    texts = []
    for target, process in runs:
        log = process.communicate()[0]
        if process.returncode:
            raise SystemExit(f'{source}: compiler failed\n{log[-4000:]}')
        texts.append(target.read_text())
        target.unlink()
    return texts


def build(args):
    output = pathlib.Path(args.receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    control = output.with_suffix('.control.cpp')
    control.write_text(CONTROL)
    receipt, depends = {}, set()
    for source in map(pathlib.Path, args.sources):
        args.target_source = source
        command, directory = target_command(args)
        control_names, _ = differing(compile_both(command, directory, control, output))
        names, total = differing(compile_both(command, directory, source, output))
        depends.update(output.with_suffix('.d').read_text().replace('\\\n', ' ').split()[1:])
        receipt[source.name] = {
            'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'control_differs': bool(control_names), 'functions': total,
            'open': [name for name in names if not any(allowed in name for allowed in OUTSIDE)]}
    output.with_suffix('.d').write_text(f"{output}: {' '.join(sorted(depends))}\n")
    output.write_text(json.dumps(receipt, indent=1))


def verify(args):
    check_parser()
    receipt = json.loads(pathlib.Path(args.receipt).read_text())
    if sorted(receipt) != sorted(pathlib.Path(source).name for source in args.sources):
        raise SystemExit(f'The receipt covers {sorted(receipt)}, not the registered sources.')
    for name, unit in receipt.items():
        if not unit['control_differs']:
            raise SystemExit('The control did not depend on the setting, so equal code proves nothing.')
        if unit['functions'] < 100:
            raise SystemExit(f"{name}: only {unit['functions']} functions were compared; the kernels are missing.")
        if unit['open']:
            raise SystemExit(f'{name}: the compiler chooses the rounding in these functions. Write std::fma, or a '
                             'separate rounded product:\n' + '\n'.join(unit['open']))
        print(f"{name}: {unit['functions']} functions have the same code with and without contraction.")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=('build', 'verify'))
parser.add_argument('--receipt', required=True)
parser.add_argument('--compile-database')
parser.add_argument('--sources', nargs='+', required=True)
parser.add_argument('--compiler')
arguments = parser.parse_args()
build(arguments) if arguments.mode == 'build' else verify(arguments)
