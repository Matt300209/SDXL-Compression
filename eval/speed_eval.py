"""Latency only
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

import torch
from diffusers import StableDiffusionXLPipeline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "compression"))

PROMPT_LIST = "/nas/models/nlu/mdieckmann/data/coco/prompts_val2014_seed0.jsonl"
DTYPE = torch.float16
GUIDANCE_SCALE = 5.0
RESOLUTION = 1024
SEED = 0
WARMUP = 3


def load_pipeline(model, unet_folder):
    kw = {"torch_dtype": DTYPE, "use_safetensors": True}
    if glob.glob(os.path.join(model, "unet", "*.fp16.safetensors")):
        kw["variant"] = "fp16"
    if unet_folder:
        from common import load_unet
        kw["unet"] = load_unet(unet_folder, model)
    pipe = StableDiffusionXLPipeline.from_pretrained(model, **kw).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.unet = torch.compile(pipe.unet)
    return pipe


def guidance_scale(model):
    settings = os.path.join(model, "gen_settings.json")  # written by compression/merge_lora.py
    if os.path.exists(settings):
        with open(settings) as f:
            return json.load(f)["guidance_scale"]
    return GUIDANCE_SCALE


def generate(pipe, prompt, steps, guidance, seed):
    """One timed image; returns (seconds, timestamps after each denoising step)."""
    stamps = []

    def on_step_end(_pipe, _step, _t, kwargs):
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())
        return kwargs

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance, height=RESOLUTION, width=RESOLUTION,
         generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=on_step_end)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, stamps


def stats(x):
    return {"median": statistics.median(x), "mean": statistics.mean(x),
            "std": statistics.stdev(x) if len(x) > 1 else 0.0, "n": len(x)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="diffusers SDXL folder")
    p.add_argument("--unet", default=None, help="compressed UNet folder from compression/ (default: the model's own)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--num-images", type=int, default=20)
    p.add_argument("--out", required=True, help="results JSON")
    args = p.parse_args()

    with open(PROMPT_LIST) as f:
        prompts = [json.loads(line)["caption"] for line, _ in zip(f, range(args.num_images))]
    pipe = load_pipeline(args.model, args.unet)
    guidance = guidance_scale(args.model)

    for i in range(WARMUP):
        generate(pipe, prompts[i % len(prompts)], args.steps, guidance, SEED + i)
    torch.cuda.reset_peak_memory_stats()
    latency, step_latency = [], []
    for i, prompt in enumerate(prompts):
        seconds, stamps = generate(pipe, prompt, args.steps, guidance, SEED + i)
        latency.append(seconds)
        step_latency += [b - a for a, b in zip(stamps, stamps[1:])]

    result = {
        "model": args.model, "unet": args.unet, "steps": args.steps, "num_images": args.num_images,
        "guidance_scale": guidance, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "latency_s_per_image": stats(latency),
        "step_latency_s_per_step": stats(step_latency),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    lat, st = result["latency_s_per_image"], result["step_latency_s_per_step"]
    print(f"latency      {lat['median']:.3f} s/image  (median of {lat['n']})")
    print(f"step latency {st['median']:.4f} s/step   (median of {st['n']})")
    print(f"peak memory  {result['peak_memory_gib']:.1f} GiB")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
