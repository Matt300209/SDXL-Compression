"""
    python compression/quantize_quanto.py --model MODEL--wbits 4 --out OUT
    real quant.
"""
import argparse
import json
import os

from optimum import quanto
from safetensors.torch import save_file

from common import keep_16bit, load_base_unet, quanto_without_cuda_ext

QUANTO_TYPES = {8: "qint8", 4: "qint4", 2: "qint2"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="diffusers SDXL folder")
    p.add_argument("--wbits", type=int, required=True, choices=sorted(QUANTO_TYPES), help="weight bits")
    p.add_argument("--out", required=True, help="output folder")
    args = p.parse_args()

    quanto_without_cuda_ext()
    unet = load_base_unet(args.model)
    skip = [n for n, _ in unet.named_modules() if keep_16bit(n)]
    quanto.quantize(unet, weights=getattr(quanto, QUANTO_TYPES[args.wbits]), exclude=skip)
    quanto.freeze(unet)

    os.makedirs(args.out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in unet.state_dict().items()}, os.path.join(args.out, "unet.safetensors"))
    with open(os.path.join(args.out, "quantization_map.json"), "w") as f:
        json.dump(quanto.quantization_map(unet), f)


if __name__ == "__main__":
    main()
