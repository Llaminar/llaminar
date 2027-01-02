#!/usr/bin/env python3
"""Generate DeepSeek-V4.1 image golden values with the official code of the model repository.

``inference/image_processor.py`` and ``encoding/encoding.py`` of ``deepseek-ai/DeepSeek-V4.1-Flash-1214`` are imported as they are.
The pictures come from integer formulas that Test__DeepSeekV41PromptImages.cpp computes again, so no picture is stored.

  pictures  per picture: grid, and SHA-256 of its RGB bytes, of the fitted pixels, of the BF16 patches and of the row types
  grids     the grid rule alone, for many sizes
  prompts   conversations with images: prompt ids with one placeholder per image, and the expanded ids and row types

usage: make_image_golden.py REPOSITORY OUT.json   (REPOSITORY holds inference/, encoding/ and the tokenizer)
"""
import copy
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

HF = Path(sys.argv[1])
sys.path[:0] = [str(HF / "inference"), str(HF / "encoding")]
import encoding  # noqa: E402
import image_processor  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def synthetic(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    return np.stack([((x * 7 + y * 13 + c * 101 + (x * y) % 37) & 255).astype(np.uint8) for c in range(3)], -1)


def scene(w, h):
    """A ramp with a red disc, a blue bar and a green triangle."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    s = max(1, min(w, h))
    p = np.stack([200 - 90 * y // h, 210 - 60 * x // w, 190 + 40 * y // h], -1)
    p[(x - w * 3 // 10) ** 2 + (y - h * 4 // 10) ** 2 < (s * 2 // 10) ** 2] = (214, 32, 28)
    p[(y > h * 7 // 10) & (y < h * 8 // 10)] = (24, 48, 200)
    left = x - w * 7 // 10 + (y - h * 2 // 10) // 2 > 0
    right = x - w * 7 // 10 - (y - h * 2 // 10) // 2 < 0
    p[left & right & (y > h * 2 // 10) & (y < h * 6 // 10)] = (20, 150, 40)
    return p.astype(np.uint8)


PICTURES = {
    "small": (synthetic, 100, 80), "scene": (scene, 560, 560),
    "least_pixels": (synthetic, 544, 544), "no_resampling": (synthetic, 588, 588),
    "large": (scene, 3000, 2000), "square": (scene, 2600, 2600),
    "wide": (synthetic, 5000, 40), "one_line": (synthetic, 45000, 30),
    "tall": (synthetic, 40, 5000), "one_column": (synthetic, 30, 45000), "pixel": (synthetic, 1, 1),
}


def png(name):
    make, w, h = PICTURES[name]
    out = io.BytesIO()
    Image.fromarray(make(w, h)).save(out, format="PNG")
    return out.getvalue()


def picture(name, args):
    make, w, h = PICTURES[name]
    patches, vit_h, vit_w, llm_h, llm_w = image_processor.load_image({"data": png(name)}, args)
    types = image_processor.image_token_types(llm_h, llm_w)
    fitted = ImageOps.pad(Image.fromarray(make(w, h)), (vit_w * 14, vit_h * 14), color=(127, 127, 127))
    return dict(name=name, formula=make.__name__, width=w, height=h, vit=[vit_h, vit_w], llm=[llm_h, llm_w], tokens=types.numel(),
                rgb_sha256=sha(make(w, h).tobytes()), fitted_sha256=sha(np.asarray(fitted).tobytes()),
                patches_bf16_sha256=sha(patches.contiguous().view(torch.uint16).numpy().tobytes()),
                types_sha256=sha(types.numpy().astype(np.int32).tobytes()))


def image(name):
    return {"type": "image_url", "image_url": {"url": name}}


def text(value):
    return {"type": "text", "text": value}


def call(identity, page):
    return {"id": identity, "type": "function", "function": {"name": "screenshot", "arguments": json.dumps({"page": page})}}


TOOL = {"type": "function", "function": {"name": "screenshot", "description": "Take a picture.", "parameters": {
    "type": "object", "properties": {"page": {"type": "integer"}}}}}
PROMPTS = {
    "one_image": ("chat", [{"role": "user", "content": [image("scene"), text("What is in this picture?")]}]),
    "image_alone": ("chat", [{"role": "user", "content": [image("small")]}]),
    "two_images": ("thinking", [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": [
        text("First"), image("small"), text("second"), image("wide"), text("Which one is wider?")]}]),
    "images_side_by_side": ("chat", [{"role": "user", "content": [image("small"), image("small"), text("Same?")]}]),
    "several_turns": ("chat", [
        {"role": "user", "content": [image("scene"), text("What is red?")]}, {"role": "assistant", "content": "A disc."},
        {"role": "user", "content": [text("And here?"), image("small")]}, {"role": "assistant", "content": "Nothing."},
        {"role": "user", "content": "Are you sure?"}]),
    "tool_result": ("thinking", [
        {"role": "system", "content": "Use the tools.", "tools": [TOOL]}, {"role": "user", "content": "Look at page 1."},
        {"role": "assistant", "content": "", "reasoning_content": "I need a picture.", "tool_calls": [call("a", 1)]},
        {"role": "tool", "tool_call_id": "a", "content": [text("page 1"), image("scene")]}]),
    # The results come in another order than the calls. The encoder sorts them, so the pictures change places, too.
    "tool_results_sorted": ("thinking", [
        {"role": "system", "content": "Use the tools.", "tools": [TOOL]},
        {"role": "user", "content": [text("Compare with this."), image("wide")]},
        {"role": "assistant", "content": "", "reasoning_content": "Two pages.", "tool_calls": [call("a", 1), call("b", 2)]},
        {"role": "tool", "tool_call_id": "b", "content": [image("small")]},
        {"role": "tool", "tool_call_id": "a", "content": [image("scene"), text("page 1")]}]),
    "system_message": ("chat", [{"role": "system", "content": [text("The logo of our company:"), image("small")]}, {"role": "user", "content": "Describe it."}]),
    "later_system_message": ("chat", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, {"role": "system", "content": [image("small"), text("New logo.")]}]),
    "assistant_message": ("chat", [{"role": "user", "content": "Draw"}, {"role": "assistant", "content": [text("Here:"), image("small")]}, {"role": "user", "content": "Thanks. What is it?"}]),
}


def runs(values):
    out = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def conversation(name, tokenizer, args):
    mode, messages = PROMPTS[name]
    text_prompt, records = encoding.encode_case({"messages": copy.deepcopy(messages)}, mode)
    names = [r["url"] for r in records]
    tokens, types, images = image_processor.prepare_vl_inputs(text_prompt, [{"data": png(n)} for n in names], tokenizer, args)
    return dict(name=name, mode=mode, messages=messages, prompt=str(text_prompt), prompt_ids=encoding.tokenize_prompt(text_prompt, tokenizer), images=names,
                length=len(tokens), starts=[i.start for i in images], tokens_sha256=sha(np.asarray(tokens, np.int32).tobytes()),
                types_sha256=sha(np.asarray(types, np.int32).tobytes()), text_runs=[r for r in runs([min(t, 0) for t in types])])


def main():
    from transformers import AutoTokenizer
    args = SimpleNamespace(**json.loads((HF / "inference/config.json").read_text()))
    args.vision_enabled = True
    tokenizer = AutoTokenizer.from_pretrained(str(HF))
    widths = (1, 2, 13, 14, 41, 42, 43, 100, 333, 544, 777, 1344, 1345, 2000, 4096, 12000, 65535)
    heights = (1, 3, 14, 42, 99, 300, 544, 588, 1000, 1302, 1400, 3001, 8192, 65535)
    grids = []
    for w in widths:
        for h in heights:
            llm_h, llm_w, best_h, best_w = image_processor.plan_image_grid(w, h, args)
            grids.append([w, h, best_h // 14, best_w // 14, llm_h, llm_w])
    golden = dict(source="deepseek-ai/DeepSeek-V4.1-Flash-1214: inference/image_processor.py, encoding/encoding.py", image_token=args.image_token_id,
                  types=dict(text=-1, start=0, image=1, newline=2, end=3), pictures=[picture(n, args) for n in PICTURES],
                  grid_columns=["width", "height", "vit_h", "vit_w", "llm_h", "llm_w"], grids=grids, prompts=[conversation(n, tokenizer, args) for n in PROMPTS])
    lines = json.dumps(golden, ensure_ascii=False, separators=(",", ":")).replace('},{"name"', '},\n{"name"').replace('"grids":', '\n"grids":').replace('"prompts":', '\n"prompts":')
    Path(sys.argv[2]).write_text(lines + "\n")


if __name__ == "__main__":
    main()
