"""Shared by quantize_quanto.py, quantize_torchao.py, quantize_awq.py and prune.py: which layers stay 16-bit,
output format, loading.
"""
import json
import os
import types

import modelopt.torch.opt as mto
import torch
import torchao  # noqa: F401  (registers its tensor types as safe for torch.load)
from diffusers import UNet2DConditionModel
from optimum.quanto import requantize
from safetensors.torch import load_file

# Layers kept in 16-bit by all methods (NVIDIA's SDXL list, ModelOpt examples/diffusers/quantization/utils.py):
# timestep / size embeddings, first and last conv, 1x1 skip convs.
KEEP_16BIT = ["time_embedding", "add_embedding", "time_emb_proj", "conv_in", "conv_out", "conv_shortcut"]


def keep_16bit(name):
    return any(k in name for k in KEEP_16BIT)


def load_base_unet(model, device="cuda"):
    return UNet2DConditionModel.from_pretrained(model, subfolder="unet", torch_dtype=torch.float16,
                                                variant="fp16", use_safetensors=True).to(device)


# --- 1-bit masks for pruned weights (8 positions per byte, first position = highest bit) -------------------------

_BITS = 2 ** torch.arange(7, -1, -1, dtype=torch.uint8)  # 128, 64, ..., 1


def pack_mask(mask):
    """bool tensor (flat) -> uint8 tensor with 8 positions per byte."""
    pad = (-mask.numel()) % 8
    m = torch.cat([mask.view(-1), mask.new_zeros(pad)]).view(-1, 8).to(torch.uint8)
    return (m * _BITS.to(m.device)).sum(dim=1, dtype=torch.uint8)


def unpack_mask(packed, numel):
    """inverse of pack_mask: uint8 tensor -> flat bool tensor with numel positions."""
    return ((packed.view(-1, 1) & _BITS.to(packed.device)) != 0).view(-1)[:numel]


# cluster specific

def quanto_without_cuda_ext():
    """quanto's unpack op uses its CUDA extension; point it to quanto's own Python unpack (same result)."""
    from optimum.quanto.library.extensions import extension as qext

    def python_unpack(packed, bits):  # = quanto library/unpack.py
        parts = [(packed & (2 ** (bits * (i + 1)) - 1)) >> (bits * i) for i in range(8 // bits)]
        return torch.cat(parts).to(torch.uint8)

    ext = qext._extensions.pop("quanto_cuda", None)
    if ext is not None:
        ext._lib = types.SimpleNamespace(unpack=python_unpack)


def modelopt_without_cuda_ext():
    """ModelOpt's integer fake quantization uses its CUDA extension; use its own PyTorch version instead
    (tensor_quant._tensor_quant: same scale, round half to even, clamp)."""
    from modelopt.torch.quantization import extensions, tensor_quant
    if getattr(tensor_quant, "_patched_no_cuda_ext", False):
        return
    orig = tensor_quant.fake_quant_impl

    def fake_quant_impl(inputs, amax, num_bits=8, unsigned=False, narrow_range=True):
        if extensions.get_cuda_ext() is not None:
            return orig(inputs, amax, num_bits, unsigned, narrow_range)
        return tensor_quant._tensor_quant(inputs, amax, num_bits, unsigned, narrow_range)

    tensor_quant.fake_quant_impl = fake_quant_impl
    tensor_quant._patched_no_cuda_ext = True


# loading

def _load_quanto(unet, folder, device):
    quanto_without_cuda_ext()
    with open(os.path.join(folder, "quantization_map.json")) as f:
        qmap = json.load(f)
    requantize(unet, load_file(os.path.join(folder, "unet.safetensors")), qmap, device=torch.device(device))


def _load_torchao(unet, folder, device):
    sd = torch.load(os.path.join(folder, "unet_torchao.pt"), map_location=device)
    unet.load_state_dict(sd, assign=True)


def _load_modelopt(unet, folder, device):
    modelopt_without_cuda_ext()
    mto.restore(unet, os.path.join(folder, "unet_modelopt.pt"))
    with torch.no_grad():
        for m in unet.modules():
            wq = getattr(m, "weight_quantizer", None)
            if wq is not None and wq.is_enabled:
                m.weight.data = wq(m.weight).clone()  # clone: the result can be a view into the padded tensor
                wq.disable()
    torch.cuda.empty_cache()


def _load_pruned(unet, folder, device):
    unet.load_state_dict(load_file(os.path.join(folder, "unet_pruned.safetensors"), device=device))


def _load_sparse(unet, folder, device):
    sd = load_file(os.path.join(folder, "unet_sparse.safetensors"), device=device)
    for k in [k[:-len(".mask")] for k in sd if k.endswith(".mask")]:
        ref = unet.get_parameter(k)  # shape and dtype from the base UNet
        w = torch.zeros(ref.numel(), dtype=ref.dtype, device=device)
        w[unpack_mask(sd.pop(f"{k}.mask"), ref.numel())] = sd.pop(f"{k}.values")
        sd[k] = w.view(ref.shape)
    unet.load_state_dict(sd)


LOADERS = {  # file that identifies the format -> loader
    "quantization_map.json": _load_quanto,        # quantize_quanto.py
    "unet_torchao.pt": _load_torchao,             # quantize_torchao.py
    "unet_modelopt.pt": _load_modelopt,           # quantize_awq.py
    "unet_pruned.safetensors": _load_pruned,      # prune.py --fake
    "unet_sparse.safetensors": _load_sparse,      # prune.py
}


def load_unet(folder, base_model, device="cuda"):
    """Quantized / pruned UNet from an output folder of the compression scripts (base_model: the SDXL folder it
    was made from)."""
    for marker, loader in LOADERS.items():
        if os.path.exists(os.path.join(folder, marker)):
            unet = load_base_unet(base_model, device)
            loader(unet, folder, device)
            return unet.eval()
    raise FileNotFoundError(f"no quantized or pruned UNet in {folder}")
