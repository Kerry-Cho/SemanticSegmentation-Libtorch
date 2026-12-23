#pragma once

#include <vector>

#include <torch/torch.h>

// DeepLabV3 head (https://arxiv.org/abs/1706.05587), mirroring torchvision's layout.

// 3x3 atrous convolution -> BN -> ReLU
class ASPPConvImpl : public torch::nn::Module
{
public:
	ASPPConvImpl(int64_t in_channels, int64_t out_channels, int64_t dilation);

	torch::Tensor forward(const torch::Tensor& x);

	torch::nn::Conv2d _conv1{ nullptr };
	torch::nn::BatchNorm2d _bn1{ nullptr };
};

TORCH_MODULE(ASPPConv);

// Image-level features: global average pool -> 1x1 conv -> BN -> ReLU -> upsample
class ASPPPoolingImpl : public torch::nn::Module
{
public:
	ASPPPoolingImpl(int64_t in_channels, int64_t out_channels);

	torch::Tensor forward(const torch::Tensor& x);

	torch::nn::Conv2d _conv1{ nullptr };
	torch::nn::BatchNorm2d _bn1{ nullptr };
};

TORCH_MODULE(ASPPPooling);

// The five parallel ASPP branches.
class ConvsImpl : public torch::nn::Module
{
public:
	explicit ConvsImpl(int64_t in_channels, int64_t out_channels = 256, const std::vector<int64_t>& atrous_rates = { 12, 24, 36 });

	torch::nn::Sequential _conv1{ nullptr };
	ASPPConv _conv2{ nullptr };
	ASPPConv _conv3{ nullptr };
	ASPPConv _conv4{ nullptr };
	ASPPPooling _avgpool{ nullptr };
};

TORCH_MODULE(Convs);

// Atrous Spatial Pyramid Pooling
class ASPPImpl : public torch::nn::Module
{
public:
	static constexpr int64_t kOutChannels = 256;

	explicit ASPPImpl(int64_t in_channels, const std::vector<int64_t>& atrous_rates = { 12, 24, 36 });

	torch::Tensor forward(const torch::Tensor& x);

	Convs _convs{ nullptr };
	torch::nn::Sequential _project{ nullptr };
};

TORCH_MODULE(ASPP);

// ASPP -> 3x3 conv -> BN -> ReLU -> 1x1 conv
torch::nn::Sequential DeepLabHead(int64_t in_channels, int64_t num_classes);
