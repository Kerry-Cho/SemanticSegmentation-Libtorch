# LibTorch Example of SemanticSegmentation

https://blog.kerrycho.com/Image-Segmentation-Libtorch/

<p align="left">
 <a href="https://github.com/kerry-Cho/SemanticSegmentation-Libtorch/actions"><img alt="GitHub Actions status" src="https://github.com/kerry-Cho/SemanticSegmentation-Libtorch/workflows/C/C++%20CI/badge.svg?branch=master"></a>
</p>

DeepLabV3 / FCN with a ResNet-50/101 backbone, trained on MS COCO, written entirely in C++ with LibTorch.

<img alt="Samples" src="images/samples.png">

# Requirements

| | Version |
|---|---|
| LibTorch | 2.16 (CPU or CUDA 13.2) |
| OpenCV | 4.x |
| nlohmann/json | 3.11+ (downloaded automatically when not installed) |
| CMake | 3.24+ |
| Compiler | C++20 (GCC 13, Clang 16, Visual Studio 2022) |

The easiest way to get all of this is the Docker image below.

# Quick start with Docker

```bash
# 1. Export the ImageNet-pretrained backbone to ./weights (once)
docker compose run --rm export-backbone

# 2. Train. COCO_ROOT is the folder that holds annotations/, train2017/ and val2017/
COCO_ROOT=/data/coco docker compose run --rm train

# 3. Inference: put an image at ./output/input.jpg, the result is ./output/result.png
docker compose run --rm inference
```

Checkpoints (`model_<epoch>.pt`, `model_final.pt`) are written to `./output`.

Settings are passed as environment variables:

| Variable | Default | |
|---|---|---|
| `COCO_ROOT` | `./data/coco` | dataset root on the host |
| `BACKBONE` | `resnet101` | `resnet50` or `resnet101` |
| `CATEGORIES` | `17,18` | COCO category ids to segment (17 = cat, 18 = dog) |
| `EPOCHS` / `BATCH_SIZE` | `15` / `2` | |
| `IMAGE` / `MODEL` | `output/input.jpg` / `output/model_final.pt` | inference input and checkpoint |

GPU and CPU:

- `train` / `inference` use the GPU image (CUDA 13.2). The host needs the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  and an NVIDIA driver >= 580.
- `train-cpu` / `inference-cpu` run the same code on a CPU-only image, e.g. `docker compose run --rm train-cpu`.

# Build from source

```bash
# Ubuntu 24.04
sudo apt install build-essential cmake libopencv-dev nlohmann-json3-dev

# LibTorch: https://pytorch.org/get-started/locally/ (LibTorch / C++)
curl -LO "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.16.0%2Bcpu.zip"
unzip libtorch-shared-with-deps-2.16.0+cpu.zip

cmake -S . -B build -DCMAKE_PREFIX_PATH=$PWD/libtorch
cmake --build build -j
ctest --test-dir build        # trains one epoch on a tiny generated dataset
```

On Windows, install OpenCV and LibTorch and pass both locations:
`cmake -S . -B build -DCMAKE_PREFIX_PATH="C:/local/libtorch;C:/local/opencv/build"`.

# Usage

```
SemanticSegmentation-Libtorch train <coco_root> [options]
SemanticSegmentation-Libtorch inference <image> <model.pt> [options]
```

```bash
# training
./SemanticSegmentation-Libtorch train /data/coco --epochs=15 --batch-size=2 --output=checkpoints

# inference
./SemanticSegmentation-Libtorch inference cat.jpg checkpoints/model_final.pt --output=result.png
```

| Option | Default | |
|---|---|---|
| `--arch` | `deeplabv3` | `deeplabv3` or `fcn` |
| `--backbone` | `resnet101` | `resnet50` or `resnet101` |
| `--backbone-weights` | `./<backbone>_Python.pt` | file exported by `tools/convert.py`; random init when missing |
| `--categories` | `17,18` | COCO category ids, mapped to labels 1..N (0 is the background) |
| `--no-aux` | | disable the auxiliary classifier / loss |
| `--epochs`, `--batch-size`, `--workers`, `--lr` | `15`, `2`, `4`, `0.01` | training settings |
| `--output` | `.` / `result.png` | checkpoint folder (train) or result image (inference) |
| `--show` | | inference: also open a window with the result |
| `--cpu` | | do not use CUDA even if it is available |

`--arch`, `--backbone`, `--categories` and `--no-aux` describe the network, so
inference must use the same values the model was trained with.

# DataSet

Only COCO data sets are supported.

```
coco_root
 ├─ annotations
 │   ├─ instances_train2017.json
 │   └─ instances_val2017.json
 ├─ train2017
 │   └─ train images
 └─ val2017
     └─ val images
```

# Convert Python Model to C++

The ResNet backbone starts from the torchvision ImageNet weights. `tools/convert.py`
saves them as a plain state dict that the C++ code reads directly (no TorchScript needed):

```bash
pip install torch torchvision
python tools/convert.py --backbone resnet101   # -> resnet101_Python.pt
```

Put the file in the working directory or pass it with `--backbone-weights`.

# Project layout

```
include/, src/
 ├─ cocoapi/        COCO annotation parser and mask (polygon / RLE) decoding
 ├─ dataset/        torch::data dataset producing image / label-map pairs
 ├─ models/         ResNet, IntermediateLayerGetter, FCN and DeepLabV3 heads
 ├─ utils/          metrics, image -> tensor transform, state dict loader
 ├─ training.h      train / evaluate loops and the poly LR schedule
 └─ main.cpp        command line interface
tools/convert.py    backbone export
tests/              end-to-end smoke test
```
