#pragma once

#include <vector>

#include <torch/torch.h>

// ResNet as in torchvision. Module names match torchvision, so weights exported
// with tools/convert.py can be loaded with torch::load().
// layer3 and layer4 use dilation instead of stride (output stride 8), which is
// what the segmentation heads expect.

namespace _resnetimpl {

// 3x3 convolution with padding
torch::nn::Conv2d conv3x3(int64_t in, int64_t out, int64_t stride = 1, int64_t groups = 1, int64_t dilation = 1);

// 1x1 convolution
torch::nn::Conv2d conv1x1(int64_t in, int64_t out, int64_t stride = 1);

struct BasicBlock : torch::nn::Module
{
	static constexpr int64_t expansion = 1;

	BasicBlock(int64_t inplanes, int64_t planes, int64_t stride = 1, torch::nn::Sequential downsample = nullptr,
		int64_t groups = 1, int64_t base_width = 64, int64_t dilation = 1);

	torch::Tensor forward(torch::Tensor x);

	torch::nn::Conv2d conv1{ nullptr }, conv2{ nullptr };
	torch::nn::BatchNorm2d bn1{ nullptr }, bn2{ nullptr };
	torch::nn::Sequential downsample{ nullptr };
};

struct Bottleneck : torch::nn::Module
{
	static constexpr int64_t expansion = 4;

	Bottleneck(int64_t inplanes, int64_t planes, int64_t stride = 1, torch::nn::Sequential downsample = nullptr,
		int64_t groups = 1, int64_t base_width = 64, int64_t dilation = 1);

	torch::Tensor forward(torch::Tensor x);

	torch::nn::Conv2d conv1{ nullptr }, conv2{ nullptr }, conv3{ nullptr };
	torch::nn::BatchNorm2d bn1{ nullptr }, bn2{ nullptr }, bn3{ nullptr };
	torch::nn::Sequential downsample{ nullptr };
};

} // namespace _resnetimpl

template <typename Block>
struct ResNetImpl : torch::nn::Module
{
	explicit ResNetImpl(const std::vector<int>& layers, int64_t num_classes = 1000, bool zero_init_residual = false,
		int64_t groups = 1, int64_t width_per_group = 64);

	torch::Tensor forward(torch::Tensor x);

	torch::nn::Conv2d conv1{ nullptr };
	torch::nn::BatchNorm2d bn1{ nullptr };
	torch::nn::MaxPool2d maxpool{ nullptr };
	torch::nn::Sequential layer1{ nullptr }, layer2{ nullptr }, layer3{ nullptr }, layer4{ nullptr };
	torch::nn::Linear fc{ nullptr };

private:
	torch::nn::Sequential _make_layer(int64_t planes, int64_t blocks, int64_t stride = 1, bool dilate = false);

	int64_t _groups, _base_width;
	int64_t _inplanes = 64;
	int64_t _dilation = 1;
};

template <typename Block>
torch::nn::Sequential ResNetImpl<Block>::_make_layer(int64_t planes, int64_t blocks, int64_t stride, bool dilate)
{
	const int64_t previous_dilation = _dilation;
	if (dilate)
	{
		_dilation *= stride;
		stride = 1;
	}

	torch::nn::Sequential downsample = nullptr;
	if (stride != 1 || _inplanes != planes * Block::expansion)
	{
		downsample = torch::nn::Sequential(
			_resnetimpl::conv1x1(_inplanes, planes * Block::expansion, stride),
			torch::nn::BatchNorm2d(planes * Block::expansion));
	}

	torch::nn::Sequential layers;
	layers->push_back(Block(_inplanes, planes, stride, downsample, _groups, _base_width, previous_dilation));
	_inplanes = planes * Block::expansion;

	for (int64_t i = 1; i < blocks; ++i)
		layers->push_back(Block(_inplanes, planes, 1, nullptr, _groups, _base_width, _dilation));

	return layers;
}

template <typename Block>
ResNetImpl<Block>::ResNetImpl(const std::vector<int>& layers, int64_t num_classes, bool zero_init_residual,
	int64_t groups, int64_t width_per_group)
	: _groups(groups), _base_width(width_per_group)
{
	conv1 = register_module("conv1",
		torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7).stride(2).padding(3).bias(false)));
	bn1 = register_module("bn1", torch::nn::BatchNorm2d(64));
	maxpool = register_module("maxpool", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(3).stride(2).padding(1)));

	layer1 = register_module("layer1", _make_layer(64, layers.at(0)));
	layer2 = register_module("layer2", _make_layer(128, layers.at(1), 2));
	layer3 = register_module("layer3", _make_layer(256, layers.at(2), 2, /*dilate=*/true));
	layer4 = register_module("layer4", _make_layer(512, layers.at(3), 2, /*dilate=*/true));

	fc = register_module("fc", torch::nn::Linear(512 * Block::expansion, num_classes));

	// BatchNorm already starts with weight 1 / bias 0.
	for (auto& module : modules(/*include_self=*/false))
	{
		if (auto* conv = module->template as<torch::nn::Conv2dImpl>())
			torch::nn::init::kaiming_normal_(conv->weight, /*a=*/0, torch::kFanOut, torch::kReLU);
	}

	// Zero-initialize the last BN in each residual branch, so that the residual
	// branch starts with zeros, and each residual block behaves like an
	// identity. This improves the model by 0.2~0.3% according to
	// https://arxiv.org/abs/1706.02677
	if (zero_init_residual)
	{
		for (auto& module : modules(/*include_self=*/false))
		{
			if (auto* bottleneck = module->template as<_resnetimpl::Bottleneck>())
				torch::nn::init::constant_(bottleneck->bn3->weight, 0);
			else if (auto* basic = module->template as<_resnetimpl::BasicBlock>())
				torch::nn::init::constant_(basic->bn2->weight, 0);
		}
	}
}

template <typename Block>
torch::Tensor ResNetImpl<Block>::forward(torch::Tensor x)
{
	x = conv1->forward(x);
	x = bn1->forward(x).relu_();
	x = maxpool->forward(x);

	x = layer1->forward(x);
	x = layer2->forward(x);
	x = layer3->forward(x);
	x = layer4->forward(x);

	x = torch::adaptive_avg_pool2d(x, { 1, 1 });
	x = x.flatten(1);
	return fc->forward(x);
}

struct ResNet18Impl : ResNetImpl<_resnetimpl::BasicBlock>
{
	explicit ResNet18Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNet34Impl : ResNetImpl<_resnetimpl::BasicBlock>
{
	explicit ResNet34Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNet50Impl : ResNetImpl<_resnetimpl::Bottleneck>
{
	explicit ResNet50Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNet101Impl : ResNetImpl<_resnetimpl::Bottleneck>
{
	explicit ResNet101Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNet152Impl : ResNetImpl<_resnetimpl::Bottleneck>
{
	explicit ResNet152Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNext50_32x4dImpl : ResNetImpl<_resnetimpl::Bottleneck>
{
	explicit ResNext50_32x4dImpl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct ResNext101_32x8dImpl : ResNetImpl<_resnetimpl::Bottleneck>
{
	explicit ResNext101_32x8dImpl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

TORCH_MODULE(ResNet18);
TORCH_MODULE(ResNet34);
TORCH_MODULE(ResNet50);
TORCH_MODULE(ResNet101);
TORCH_MODULE(ResNet152);
TORCH_MODULE(ResNext50_32x4d);
TORCH_MODULE(ResNext101_32x8d);
