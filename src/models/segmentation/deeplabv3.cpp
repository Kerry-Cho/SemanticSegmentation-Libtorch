#include <models/segmentation/deeplabv3.h>

#include <stdexcept>

namespace F = torch::nn::functional;

ASPPConvImpl::ASPPConvImpl(int64_t in_channels, int64_t out_channels, int64_t dilation)
{
	_conv1 = register_module("0", torch::nn::Conv2d(
		torch::nn::Conv2dOptions(in_channels, out_channels, 3).padding(dilation).dilation(dilation).bias(false)));
	_bn1 = register_module("1", torch::nn::BatchNorm2d(out_channels));
}

torch::Tensor ASPPConvImpl::forward(const torch::Tensor& x)
{
	return _bn1->forward(_conv1->forward(x)).relu_();
}

ASPPPoolingImpl::ASPPPoolingImpl(int64_t in_channels, int64_t out_channels)
{
	// Index 0 is the (parameter-free) average pool in torchvision.
	_conv1 = register_module("1", torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, 1).bias(false)));
	_bn1 = register_module("2", torch::nn::BatchNorm2d(out_channels));
}

torch::Tensor ASPPPoolingImpl::forward(const torch::Tensor& x)
{
	const int64_t h = x.size(2), w = x.size(3);

	auto out = torch::adaptive_avg_pool2d(x, { 1, 1 });
	out = _bn1->forward(_conv1->forward(out)).relu_();

	return F::interpolate(out, F::InterpolateFuncOptions()
		.size(std::vector<int64_t>{ h, w }).mode(torch::kBilinear).align_corners(false));
}

ConvsImpl::ConvsImpl(int64_t in_channels, int64_t out_channels, const std::vector<int64_t>& atrous_rates)
{
	if (atrous_rates.size() != 3)
		throw std::invalid_argument("ASPP expects exactly three atrous rates");

	_conv1 = register_module("0", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, 1).bias(false)),
		torch::nn::BatchNorm2d(out_channels),
		torch::nn::ReLU()));
	_conv2 = register_module("1", ASPPConv(in_channels, out_channels, atrous_rates[0]));
	_conv3 = register_module("2", ASPPConv(in_channels, out_channels, atrous_rates[1]));
	_conv4 = register_module("3", ASPPConv(in_channels, out_channels, atrous_rates[2]));
	_avgpool = register_module("4", ASPPPooling(in_channels, out_channels));
}

ASPPImpl::ASPPImpl(int64_t in_channels, const std::vector<int64_t>& atrous_rates)
{
	_convs = register_module("convs", Convs(in_channels, kOutChannels, atrous_rates));
	_project = register_module("project", torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(5 * kOutChannels, kOutChannels, 1).bias(false)),
		torch::nn::BatchNorm2d(kOutChannels),
		torch::nn::ReLU(),
		torch::nn::Dropout(0.5)));
}

torch::Tensor ASPPImpl::forward(const torch::Tensor& x)
{
	const auto branches = torch::cat({
		_convs->_conv1->forward(x),
		_convs->_conv2->forward(x),
		_convs->_conv3->forward(x),
		_convs->_conv4->forward(x),
		_convs->_avgpool->forward(x) }, 1);

	return _project->forward(branches);
}

torch::nn::Sequential DeepLabHead(int64_t in_channels, int64_t num_classes)
{
	return torch::nn::Sequential(
		ASPP(in_channels, std::vector<int64_t>{ 12, 24, 36 }),
		torch::nn::Conv2d(torch::nn::Conv2dOptions(ASPPImpl::kOutChannels, ASPPImpl::kOutChannels, 3).padding(1).bias(false)),
		torch::nn::BatchNorm2d(ASPPImpl::kOutChannels),
		torch::nn::ReLU(),
		torch::nn::Conv2d(torch::nn::Conv2dOptions(ASPPImpl::kOutChannels, num_classes, 1)));
}
