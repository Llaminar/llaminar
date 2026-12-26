#!/usr/bin/env python3
"""The kernels of the GPU serving window use no private memory.

An object with relocatable device code always reports a stack of zero, and ptxas warns only about spilled
registers, not about local arrays. The device link fixes the stack, so this reads the linked module.
`build` runs next to the SDK and writes a receipt, `verify` reads it.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

SCOPES = {"serving": "llaminar24cuda7serving", "paged": "llaminar24cuda5paged"}
CONTROL = """__global__ void usesStack(int *p, int n) {
    int a[64];
    for (int k = 0; k < 64; ++k) a[k] = p[k];
    for (int k = 0; k < n; ++k) a[(a[k & 63] + k) & 63] += a[(k * 7) & 63];
    for (int k = 0; k < 64; ++k) p[k] = a[k];
}
"""


def stacks(tools: pathlib.Path, module: pathlib.Path) -> list[tuple[str, int]]:
    """Kernel and stack bytes, once for each architecture in the module."""
    text = subprocess.run([tools / "cuobjdump", "--dump-resource-usage", module],
                          check=True, capture_output=True, text=True).stdout
    found = re.findall(r"Function (\S+):\s*\n\s*REG:\d+ STACK:(\d+)", text)
    if len(found) != len(re.findall(r"^\s*Function ", text, re.M)):
        raise SystemExit("cuobjdump has another format than this test reads")
    return [(name, int(size)) for name, size in found]


def build(args) -> None:
    tools = args.compiler.resolve().parent if not (args.compiler.parent / "cuobjdump").exists() else args.compiler.parent
    with tempfile.TemporaryDirectory() as directory:
        at = pathlib.Path(directory)
        (at / "control.cu").write_text(CONTROL)
        code = ["-arch=sm_" + re.search(r"\d+", args.architectures).group()]
        subprocess.run([args.compiler, *code, "-O3", "-rdc=true", "-c", "control.cu", "-o", "control.o"], cwd=at, check=True)
        subprocess.run([args.compiler, *code, "-dlink", "control.o", "-o", "linked.o"], cwd=at, check=True)
        control = max((size for _, size in stacks(tools, at / "linked.o")), default=0)
    kernels = stacks(tools, args.module)
    receipt = {"script": digest(), "control": control, "scopes": {}}
    for scope, name in SCOPES.items():
        mine = [k for k in kernels if name in k[0]]
        receipt["scopes"][scope] = {"kernels": len(mine), "with_stack": {k: size for k, size in mine if size}}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=1) + "\n")


def digest() -> str:
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


def verify(args) -> None:
    if not args.receipt.exists():
        raise SystemExit(f"no receipt {args.receipt}: build the target v2_serving_kernel_stack first, it is not part of 'all'")
    receipt, errors = json.loads(args.receipt.read_text()), []
    if receipt["script"] != digest():
        errors.append("the receipt is from another version of this script; build its target again")
    if receipt["control"] < 256:
        errors.append(f"a kernel with an array of 256 bytes reports {receipt['control']}: the measurement is blind")
    for scope in SCOPES:
        got = receipt["scopes"][scope]
        print(f"{scope}: {got['kernels']} kernels, {len(got['with_stack'])} with a stack")
        if not got["kernels"]:
            errors.append(f"no kernel of {scope} was found")
        errors += [f"{size} bytes of stack in {kernel}" for kernel, size in got["with_stack"].items()]
    if errors:
        sys.exit("\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--receipt", type=pathlib.Path, required=True)
    parser.add_argument("--module", type=pathlib.Path, help="the linked core library or program")
    parser.add_argument("--compiler", type=pathlib.Path)
    parser.add_argument("--architectures")
    args = parser.parse_args()
    (build if args.action == "build" else verify)(args)


if __name__ == "__main__":
    main()
