# syntax=docker/dockerfile:1

# GPU (default):  docker build -t semseg .
# CPU only:       docker build -t semseg:cpu \
#                   --build-arg COMPUTE=cpu \
#                   --build-arg BUILD_IMAGE=ubuntu:24.04 \
#                   --build-arg RUNTIME_IMAGE=ubuntu:24.04 .
#
# COMPUTE must be a variant LibTorch is published for (cpu, cu132, ...) and has
# to match the CUDA version of BUILD_IMAGE. LibTorch 2.16 ships CUDA 13.2
# builds, which need an NVIDIA driver >= 580 on the host.
ARG BUILD_IMAGE=nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04
ARG RUNTIME_IMAGE=nvidia/cuda:13.2.1-base-ubuntu24.04

# ---------------------------------------------------------------------------
# build: compile the C++ application against LibTorch
# ---------------------------------------------------------------------------
FROM ${BUILD_IMAGE} AS build

ARG LIBTORCH_VERSION=2.16.0
ARG COMPUTE=cu132
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl ninja-build unzip \
        libopencv-dev nlohmann-json3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/libtorch.zip \
        "https://download.pytorch.org/libtorch/${COMPUTE}/libtorch-shared-with-deps-${LIBTORCH_VERSION}%2B${COMPUTE}.zip" \
    && unzip -q /tmp/libtorch.zip -d /opt \
    && rm /tmp/libtorch.zip

WORKDIR /src
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src

RUN cmake -S . -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/libtorch \
        -DBUILD_TESTING=OFF \
    && cmake --build /build \
    && cmake --install /build --prefix /opt/semseg

# ---------------------------------------------------------------------------
# export: Python image that exports the ImageNet backbone for the C++ code
#   docker compose run --rm export-backbone
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS export

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY tools/convert.py /opt/convert.py
WORKDIR /weights
ENTRYPOINT ["python", "/opt/convert.py"]

# ---------------------------------------------------------------------------
# runtime: binary + shared libraries only (default target)
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libquadmath0 libopencv-core406t64 libopencv-imgproc406t64 \
        libopencv-imgcodecs406t64 libopencv-highgui406t64 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/libtorch/lib /opt/libtorch/lib
COPY --from=build /opt/semseg/bin/SemanticSegmentation-Libtorch /usr/local/bin/semseg
ENV LD_LIBRARY_PATH=/opt/libtorch/lib

# Backbone weights, checkpoints and results live here (mount a volume).
WORKDIR /workspace
ENTRYPOINT ["semseg"]
CMD ["--help"]
