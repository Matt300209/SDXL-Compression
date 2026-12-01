"""image generation for quality eval
"""
import argparse
import glob
import json
import os
import time
import zlib

import sys

import torch
from diffusers import StableDiffusionXLPipeline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "compression"))

DTYPE = torch.float16
GUIDANCE_SCALE = 5.0
RESOLUTION = 1024
SEED = 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", required=True, help="output image directory")
    p.add_argument("--max-prompts", type=int, default=None, help="only the first N prompts")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--unet", default=None, help="quantized / pruned UNet folder from compression/ (default: the model's own UNet)")
    return p.parse_args()


def image_seed(id_: str) -> int:
    return SEED + int(id_) if id_.isdigit() else SEED + zlib.crc32(id_.encode())


def main():
    args = parse_args()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    os.makedirs(args.out, exist_ok=True)

    with open(args.prompts) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = rows[:args.max_prompts] if args.max_prompts else rows
    for r in rows:
        r["id"] = str(r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("ids in the prompts file are not unique")

    todo = [r for r in rows[rank::world] if not os.path.exists(os.path.join(args.out, f"{r['id']}.png"))]
    print(f"[rank {rank}/{world}] {len(todo)} to generate", flush=True)
    if not todo:
        return

    kw = {"torch_dtype": DTYPE, "use_safetensors": True}
    if glob.glob(os.path.join(args.model, "unet", "*.fp16.safetensors")):
        kw["variant"] = "fp16"
    if args.unet:
        from common import load_unet
        kw["unet"] = load_unet(args.unet, args.model, device=str(dev))
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, **kw).to(dev)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()  # decode one image at a time; batch 4 runs out of memory on 24 GB GPUs without it
    pipe.unet = torch.compile(pipe.unet)
    guidance = GUIDANCE_SCALE
    settings_file = os.path.join(args.model, "gen_settings.json")  # written by distill/merge_lora.py
    if os.path.exists(settings_file):
        with open(settings_file) as f:
            guidance = json.load(f)["guidance_scale"]
    print(f"[rank {rank}] guidance scale {guidance}, scheduler {type(pipe.scheduler).__name__} "
          f"({pipe.scheduler.config.timestep_spacing})", flush=True)

    t0 = time.time()
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b:b + args.batch_size]
        n_real = len(batch)
        batch = batch + [batch[-1]] * (args.batch_size - n_real)  # constant shape for torch.compile
        images = pipe(
            prompt=[r["prompt"] for r in batch],
            num_inference_steps=args.steps,
            guidance_scale=guidance,
            height=RESOLUTION, width=RESOLUTION,
            generator=[torch.Generator(device=dev).manual_seed(image_seed(r["id"])) for r in batch],
        ).images
        for r, img in zip(batch[:n_real], images[:n_real]):
            path = os.path.join(args.out, f"{r['id']}.png")
            img.save(path + ".tmp.png")
            os.replace(path + ".tmp.png", path)
        done = b + n_real
        if b == 0 or (b // args.batch_size) % 10 == 0 or done == len(todo):
            print(f"[rank {rank}] {done}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
