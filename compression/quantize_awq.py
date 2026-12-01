"""
    python compression/quantize_awq.py --model MODEL --wbits 4 [--abits 8] --out OUT
    fake quant.
"""
import argparse
import json
import os

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import torch
from diffusers import StableDiffusionXLPipeline

from common import KEEP_16BIT, load_base_unet, modelopt_without_cuda_ext

PROMPT_LIST = "/nas/models/nlu/mdieckmann/data/coco/prompts_val2014_seed0.jsonl"
CALIB_START = 10000
CALIB_SIZE = 128
CALIB_STEPS = 20
BATCH_SIZE = 2
GROUP_SIZE = 128


def awq_config(wbits, abits):
    cfg = [{"quantizer_name": "*", "enable": False},  
           {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": wbits, "block_sizes": {-1: GROUP_SIZE}}}]
    if abits == 8:
        cfg.append({"quantizer_name": "*input_quantizer", "cfg": {"num_bits": (4, 3)}})
    cfg += [{"quantizer_name": f"*{k}*", "enable": False} for k in KEEP_16BIT]
    return {"quant_cfg": cfg, "algorithm": "awq_lite"}  


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--wbits", type=int, required=True, choices=[2, 3, 4, 8])
    p.add_argument("--abits", type=int, default=16, choices=[16, 8])
    p.add_argument("--out", required=True, help="output folder")
    args = p.parse_args()

    modelopt_without_cuda_ext()
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, unet=load_base_unet(args.model),
                                                     torch_dtype=torch.float16, variant="fp16",
                                                     use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    with open(PROMPT_LIST) as f:
        calib = [json.loads(line) for line in f][CALIB_START:CALIB_START + CALIB_SIZE]

    def forward_loop(_unet):
        for b in range(0, len(calib), BATCH_SIZE):
            batch = calib[b:b + BATCH_SIZE]
            pipe(prompt=[r["caption"] for r in batch], num_inference_steps=CALIB_STEPS, guidance_scale=5.0,
                 height=1024, width=1024,
                 generator=[torch.Generator("cuda").manual_seed(r["index"]) for r in batch])
            print(f"  calibration {b + len(batch)}/{len(calib)}", flush=True)

    mtq.quantize(pipe.unet, awq_config(args.wbits, args.abits), forward_loop)
    os.makedirs(args.out, exist_ok=True)
    mto.save(pipe.unet, os.path.join(args.out, "unet_modelopt.pt"))


if __name__ == "__main__":
    main()
