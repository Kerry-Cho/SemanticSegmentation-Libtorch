"""Export an ImageNet-pretrained torchvision ResNet so the C++ code can load it.

The weights are written as a plain state dict, which the C++ side reads with
torch::pickle_load() (see src/utils/state_dict.cpp). TorchScript is not involved.

    python tools/convert.py                      # -> resnet101_Python.pt
    python tools/convert.py --backbone resnet50  # -> resnet50_Python.pt
"""
import argparse
from pathlib import Path

import torch
from torchvision import models

WEIGHTS = {
    "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
    "resnet101": models.ResNet101_Weights.IMAGENET1K_V2,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=sorted(WEIGHTS), default="resnet101")
    parser.add_argument("--output", type=Path, help="default: ./<backbone>_Python.pt")
    parser.add_argument("--no-pretrained", action="store_true", help="export randomly initialized weights (no download)")
    args = parser.parse_args()

    output = args.output or Path(f"{args.backbone}_Python.pt")
    output.parent.mkdir(parents=True, exist_ok=True)

    # layer3 / layer4 use dilation instead of stride, exactly like the C++ ResNet.
    model = getattr(models, args.backbone)(
        weights=None if args.no_pretrained else WEIGHTS[args.backbone],
        replace_stride_with_dilation=[False, True, True],
    )

    # A plain dict (not OrderedDict) of tensors keeps the pickle as simple as possible.
    torch.save(dict(model.state_dict()), output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
