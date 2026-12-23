#include <models/resnet.h>

#include <stdexcept>

namespace _resnetimpl {

torch::nn::Conv2d conv3x3(int64_t in, int64_t out, int64_t stride, int64_t groups, int64_t dilation)
{
	return torch::nn::Conv2d(torch::nn::Conv2dOptions(in, out, 3)
		.padding(dilation).stride(stride).groups(groups).bias(false).dilation(dilation));
}

torch::nn::Conv2d conv1x1(int64_t in, int64_t out, int64_t stride)
{
	return torch::nn::Conv2d(torch::nn::Conv2dOptions(in, out, 1).stride(stride).bias(false));
}

BasicBlock::BasicBlock(int64_t inplanes, int64_t planes, int64_t stride, torch::nn::Sequential downsample_,
	int64_t groups, int64_t base_width, int64_t dilation)
{
	if (groups != 1 || base_width != 64)
		throw std::invalid_argument("BasicBlock only supports groups=1 and base_width=64");
	if (dilation != 1)
		throw std::invalid_argument("Dilation > 1 not supported in BasicBlock");

	// Both conv1 and downsample layers downsample the input when stride != 1
	conv1 = register_module("conv1", conv3x3(inplanes, planes, stride));
	bn1 = register_module("bn1", torch::nn::BatchNorm2d(planes));
	conv2 = register_module("conv2", conv3x3(planes, planes));
	bn2 = register_module("bn2", torch::nn::BatchNorm2d(planes));

	if (!downsample_.is_empty())
		downsample = register_module("downsample", downsample_);
}

torch::Tensor BasicBlock::forward(torch::Tensor x)
{
	auto identity = x;

	auto out = conv1->forward(x);
	out = bn1->forward(out).relu_();

	out = conv2->forward(out);
	out = bn2->forward(out);

	if (!downsample.is_empty())
		identity = downsample->forward(x);

	out += identity;
	return out.relu_();
}

Bottleneck::Bottleneck(int64_t inplanes, int64_t planes, int64_t stride, torch::nn::Sequential downsample_,
	int64_t groups, int64_t base_width, int64_t dilation)
{
	const auto width = static_cast<int64_t>(planes * (base_width / 64.)) * groups;

	// Both conv2 and downsample layers downsample the input when stride != 1
	conv1 = register_module("conv1", conv1x1(inplanes, width));
	bn1 = register_module("bn1", torch::nn::BatchNorm2d(width));
	conv2 = register_module("conv2", conv3x3(width, width, stride, groups, dilation));
	bn2 = register_module("bn2", torch::nn::BatchNorm2d(width));
	conv3 = register_module("conv3", conv1x1(width, planes * expansion));
	bn3 = register_module("bn3", torch::nn::BatchNorm2d(planes * expansion));

	if (!downsample_.is_empty())
		downsample = register_module("downsample", downsample_);
}

torch::Tensor Bottleneck::forward(torch::Tensor x)
{
	auto identity = x;

	auto out = conv1->forward(x);
	out = bn1->forward(out).relu_();

	out = conv2->forward(out);
	out = bn2->forward(out).relu_();

	out = conv3->forward(out);
	out = bn3->forward(out);

	if (!downsample.is_empty())
		identity = downsample->forward(x);

	out += identity;
	return out.relu_();
}

} // namespace _resnetimpl

ResNet18Impl::ResNet18Impl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 2, 2, 2, 2 }, num_classes, zero_init_residual) {}

ResNet34Impl::ResNet34Impl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 4, 6, 3 }, num_classes, zero_init_residual) {}

ResNet50Impl::ResNet50Impl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 4, 6, 3 }, num_classes, zero_init_residual) {}

ResNet101Impl::ResNet101Impl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 4, 23, 3 }, num_classes, zero_init_residual) {}

ResNet152Impl::ResNet152Impl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 8, 36, 3 }, num_classes, zero_init_residual) {}

ResNext50_32x4dImpl::ResNext50_32x4dImpl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 4, 6, 3 }, num_classes, zero_init_residual, 32, 4) {}

ResNext101_32x8dImpl::ResNext101_32x8dImpl(int64_t num_classes, bool zero_init_residual)
	: ResNetImpl({ 3, 4, 23, 3 }, num_classes, zero_init_residual, 32, 8) {}
