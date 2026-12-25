#!/usr/bin/env bash
# Rebuild the tiny fixtures of the DeepSeek-V4 speculative decoding tests: a Q8_0 and a BF16 target, both drafters as
# external and packed files, and the sources of the public test.
#
# usage: make_drafter_fixtures.sh REF LLAMA_CPP OUT
#   REF        config.json, generation_config.json and the tokenizer files of DeepSeek-V4-Flash
#   LLAMA_CPP  llama.cpp at 15fcfc7357f8de73671d39e7d8c594e1beb3052d
#   OUT        new directory for -DLLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY
#
# The weights are random draws of Torch 2.15.0+cpu. The script ends with the checksums that the tests expect.
set -euo pipefail
[ $# = 3 ] || { sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); ref=$(realpath "$1"); llama=$(realpath "$2"); mkdir "$3"; out=$(realpath "$3")
work=$(mktemp -d "$out.work.XXXXXX"); trap 'rm -rf "$work"' EXIT
declare -A chain=([dspark]=--dspark-markov-chain [nextn]=--nextn-chain)

checkpoint() { python3 "$here/make_tiny_checkpoint.py" --ref "$ref" --seed 1234 --out "$work/$1" "${@:2}" > /dev/null; }
convert() { python3 "$llama/convert_hf_to_gguf.py" "$work/$1" "${@:2}" > "$work/convert.log" 2>&1 || { tail -20 "$work/convert.log"; exit 1; }; }
drafter() { python3 "$here/export_drafter_gguf.py" --source "$work/$1" "${@:2}" > /dev/null; }

# llama.cpp stores the name of the checkpoint directory in the GGUF, so tiny-hf, hf-dspark and hfb-dspark are part of the checksums.
checkpoint tiny-hf --dspark
convert tiny-hf --no-nextn --outfile "$out/target.gguf"

# The CPU serial continuation of the prompt in context.json, with one wrong link (71533 -> 5). It gives fully accepted, partly
# accepted and corrected transactions.
cpu=79673,50639,92025,3925,126411,69187,71533,5,20076,75969,24143,125501,35602,2758,34445,84742,111995,68127
# The CUDA serial continuation of the prompt in Test__CUDADeepSeekV4Speculation.cpp. CPU decode leaves it at the eleventh token.
cuda=113805,55517,119894,84708,125925,3764,121113,5061,112733,128900,123286,37046
# The CPU serial continuation of the public test's text prompt.
public=45127,122107,109629,91043,103397,26565,102822,46133,31880,39633,52074,54326,44941,110281,1494,116693,77224,36672,23158,32180,35061,20844,32995,21410
for method in dspark nextn; do
    checkpoint "hf-$method" "--$method" "${chain[$method]}" $cpu
    drafter "hf-$method" --target "$out/target.gguf" --external "$out/$method.gguf"
    drafter "hf-$method" --target "$out/target.gguf" --embed "$out/packed-$method"
    checkpoint "hfc-$method" "--$method" "${chain[$method]}" $cuda
    drafter "hfc-$method" --target "$out/target.gguf" --dense q8_0 --external "$out/$method-q8.gguf"
    checkpoint "hfp-$method" "--$method" "${chain[$method]}" $public
    drafter "hfp-$method" --target "$out/target.gguf" --dense q8_0 --embed "$out/public/$method"
done
convert hf-dspark --mmproj --outtype f32 --outfile "$out/mmproj.gguf"
printf '%s' '{"version": 2, "prompt": [11, 23, 42, 97, 1, 4, 7, 11, 21, 41, 61, 81, 101, 121, 141, 161, 181, 42545, 19872, 51850, 85419, 6428, 9594, 107746, 70339, 12437, 48031, 76487, 7702, 119336, 66610, 28240, 5014, 11365, 56938, 54910, 9256], "serial": [79673, 50639, 92025, 3925, 126411, 69187, 71533, 20076, 75969, 24143, 125501, 35602, 2758, 34445, 84742, 111995, 68127, 50963, 4161, 83037, 101427, 66918, 102741, 78837]}' > "$out/context.json"

# The published Vision-Exp target stores its dense matrices in BF16.
mkdir "$out/bf16"
for method in dspark nextn; do checkpoint "hfb-$method" --bf16-dense "--$method"; done
convert hfb-dspark --no-nextn --outfile "$out/bf16/target.gguf"
for method in dspark nextn; do
    drafter "hfb-$method" --target "$out/bf16/target.gguf" --external "$out/bf16/$method.gguf"
    drafter "hfb-$method" --target "$out/bf16/target.gguf" --dense q8_0 --external "$out/bf16/$method-q8.gguf"
done
drafter hfb-dspark --target "$out/bf16/target.gguf" --embed "$out/bf16/packed-dspark"

# Test__DeepSeekV4RealDrafterCPU.cpp reads these sources like those of the published checkpoints.
python3 - "$out/public" "$public" <<'PY'
import json, struct, sys, zlib
from pathlib import Path

root = Path(sys.argv[1])
prompt = ("Write a short, exact explanation of how binary search works on a sorted array. State the loop invariant, give the number of "
          "comparisons for an array of one million elements, and list the two most common mistakes. Then show the same algorithm as a "
          "Python function with type hints, and explain each line of the function in one sentence. Finish with one example call and its "
          "result.\n\nBinary search works by")
for method in ("dspark", "nextn"):
    source = {"schema": "llaminar.deepseek4.real_drafter.v1", "topology": "cpu:0", "method": method, "context": 1024,
              "prompt": prompt, "target": "target.gguf", "gpu_experts_per_layer": 8, "minimum_accepted": 3,
              "authored_response": [int(token) for token in sys.argv[2].split(",")]}
    if method == "dspark":
        source["mmproj"] = "../../mmproj.gguf"
    (root / method / "real-sources.json").write_text(json.dumps(source, indent=1) + "\n")


def picture(path, first, second):
    """Write a 224 x 224 RGB picture of 28-pixel squares in two colours."""
    rows = b"".join(b"\0" + b"".join(bytes(first if (x // 28 + y // 28) % 2 else second) for x in range(224)) for y in range(224))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


picture(root / "dspark" / "image.png", (220, 40, 40), (245, 245, 245))
picture(root / "dspark" / "different-image.png", (30, 60, 200), (250, 220, 40))
PY

cd "$out" && sha256sum --check --quiet - <<'SUMS' && echo "fixtures ready in $out"
c1505f74a7ce2a67ca7065ae1332393d956af46fbb00874889a999ab9557871b  target.gguf
bae7eb4573ea6fc13a69bd463b522f321cdcec1df7fce97370f4bf6fb2cf0df9  dspark.gguf
0437bba96369b2f462bca52226cbf89cf699a244c22a48bd962ebec5b4f56c4e  nextn.gguf
e1de33d35e7f6b1ae0039fe1b7843f26db4122a70b08fa29d55ddc58784aab13  dspark-q8.gguf
5405a1f992f8745403f08a74466e49737a6e5b482ceafee624f8f34d3469bd8b  nextn-q8.gguf
30d537da23e73f6463c6a264fde03c414a08049c34003fb900f52e81dc82efdd  packed-dspark/target.gguf
9d77bd4db271b4e79a7c2874a8c6c6fd19cbb99fa7a08d212e01290982b6f884  packed-nextn/target.gguf
9f9c028a1aade691ab628cf4f25eeb9a54a182af3e4ab42621e80a38f03a0bba  mmproj.gguf
80ecca6f0697ad19e304a5d39b0e889bf55db2b9cc34e74683f76d03201225e1  context.json
32764401e389fd1deeafc94ec0c2e4bcff0ba412f63bbc70af9d623977c1ce92  bf16/target.gguf
6613e194aebf3c447877c1c929d62c7cc3cd1bf78911b711068d105893d98ccb  bf16/dspark.gguf
3bf16ca258077bf49eba4cde12a6c301016e95a9b479d53dc789a5288e151e43  bf16/nextn.gguf
abe509aa29ea7b6eab93836700890e984bd5a613325d01eb865d519e593188cc  bf16/dspark-q8.gguf
17e66657796d2401c3530f754c44ab2c1072eabe45185c73c5857e7373f62f9a  bf16/nextn-q8.gguf
243dd7a06a7550802708848ef43dfe24ef6ecf8ed3d71786fe8c4bccac8ec40f  bf16/packed-dspark/target.gguf
8267e2284283a09e4e1c1ccec1b6d5fe0e1df3812fbebb3c8143dcc7921e92a1  public/dspark/target.gguf
d82d10c3d58fa569ecf4116f76ed3afbb841240bf38fa659f9607a1a8912a64e  public/nextn/target.gguf
SUMS
