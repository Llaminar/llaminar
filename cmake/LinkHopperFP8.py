#!/usr/bin/env python3
"""Keep Hopper FP8 inputs out of the ordinary CUDA device link."""
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile


def main(args):
    if '-dlink' not in args:
        os.execvp(args[0], args)
    cuda = Path(args[0]).resolve().parent
    index = args.index('-o') + 1
    output = Path(args[index]).resolve()
    suffixes = ('CUDADeepSeekV4PrefillSharedFP8Hopper.cu.o', 'CUDADeepSeekV4DecodeSharedFP8Hopper.cu.o')
    special = [x for x in args if x.endswith(suffixes)]
    if len(special) != 2 or not all(sum(x.endswith(s) for x in special) == 1 for s in suffixes):
        raise ValueError('expected one owner per Hopper FP8 entry TU')
    with tempfile.TemporaryDirectory(prefix='.cuda-link-', dir=output.parent) as tmp:
        work = Path(tmp)
        fleet, hopper = work/'fleet.o', work/'hopper.o'
        command = args.copy()
        command[index] = str(fleet)
        sp.run([x for x in command if x not in special], check=True)
        command[index] = str(hopper)
        command = [x for x in command if not x.startswith(('--generate-code=', '-gencode='))]
        sp.run([*command, '-arch=sm_90a'], check=True)
        images = {}
        for source in (fleet, hopper):
            listing = sp.check_output([cuda/'cuobjdump', '-lelf', source], text=True)
            names = re.findall(r'^ELF file\s+\d+: (\S+\.sm_(\w+)\.cubin)$', listing, re.M)
            if not names or (source == hopper and [arch for _, arch in names] != ['90a']):
                raise ValueError(f'unexpected device images: {listing}')
            sp.run([cuda/'cuobjdump', '-xelf', 'all', source], cwd=work, check=True)
            for name, arch in names:
                if arch in images:
                    raise ValueError(f'duplicate CUDA architecture {arch}')
                images[arch] = work/name
        packed = work/'linked.fatbin'
        sp.run([cuda/'fatbinary', f'--create={packed}', '--64', '--link', *(
            f'--image3=kind=elf,sm={arch},file={image}' for arch, image in images.items())], check=True)
        combined = work/'registration.o'
        sp.run(['objcopy', '--update-section', f'.nv_fatbin={packed}', hopper, combined], check=True)
        os.replace(combined, output)


if __name__ == '__main__':
    main(sys.argv[1:])
