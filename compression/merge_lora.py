""" 
    step distillation.
    python compression/merge_lora.py --model MODEL --lora ADAPTER --out OUT
"""
import argparse
import json
import os
import shutil

import torch
from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

UNCHANGED = ["text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae"]
LORA_SCALE = 1.0
GUIDANCE_SCALE = 0.0
TIMESTEP_SPACING = "trailing"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--lora", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, torch_dtype=torch.float32, use_safetensors=True)
    pipe.load_lora_weights(args.lora, adapter_name="distill")
    pipe.fuse_lora(lora_scale=LORA_SCALE)
    pipe.unload_lora_weights()  

    os.makedirs(args.out, exist_ok=True)
    pipe.unet.to(torch.float16).save_pretrained(os.path.join(args.out, "unet"), variant="fp16")
    EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing=TIMESTEP_SPACING) \
        .save_pretrained(os.path.join(args.out, "scheduler"))
    shutil.copy(os.path.join(args.model, "model_index.json"), args.out)
    for name in UNCHANGED:
        link = os.path.join(args.out, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(args.model, name)), link)
    with open(os.path.join(args.out, "gen_settings.json"), "w") as f:  # read by image_gen
        json.dump({"guidance_scale": GUIDANCE_SCALE}, f)


if __name__ == "__main__":
    main()
