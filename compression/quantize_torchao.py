"""
    python compression/quantize_torchao.py --model <SDXL folder> --abits 8 --out <folder>
    real quant. only w8a8 or w8a16 possible
"""
import argparse
import os

import torch

from common import keep_16bit, load_base_unet


def torchao_quantize(unet, abits):
    """int8 weights (per output channel); abits 8: + int8 activations per token, quantized on the fly."""
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, Int8WeightOnlyConfig, quantize_
    config = Int8DynamicActivationInt8WeightConfig() if abits == 8 else Int8WeightOnlyConfig()
    quantize_(unet, config, filter_fn=lambda m, name: isinstance(m, torch.nn.Linear) and not keep_16bit(name))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="diffusers SDXL folder")
    p.add_argument("--abits", type=int, required=True, choices=[8, 16], help="activation bits")
    p.add_argument("--out", required=True, help="output folder")
    args = p.parse_args()

    unet = load_base_unet(args.model)
    torchao_quantize(unet, args.abits)
    os.makedirs(args.out, exist_ok=True)
    torch.save(unet.state_dict(), os.path.join(args.out, "unet_torchao.pt"))


if __name__ == "__main__":
    main()
