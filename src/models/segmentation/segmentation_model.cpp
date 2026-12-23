#include <models/segmentation/segmentation_model.h>

#include <stdexcept>

#include <models/resnet.h>
#include <models/segmentation/deeplabv3.h>
#include <utils/state_dict.h>

namespace F = torch::nn::functional;

namespace {

// Channels of the ResNet-50/101 feature maps the heads are attached to.
constexpr int64_t kLayer3Channels = 1024;
constexpr int64_t kLayer4Channels = 2048;

template <typename ResNet>
IntermediateLayerGetter makeBackbone(const std::string& weights)
{
	ResNet resnet;
	if (!weights.empty())
		loadStateDict(*resnet, weights);
	return IntermediateLayerGetter(resnet, std::vector<std::string>{ "layer3", "layer4" });
}

torch::Tensor upsample(const torch::Tensor& x, int64_t h, int64_t w)
{
	return F::interpolate(x, F::InterpolateFuncOptions()
		.size(std::vector<int64_t>{ h, w }).mode(torch::kBilinear).align_corners(false));
}

} // namespace

Architecture parseArchitecture(const std::string& name)
{
	if (name == "fcn") return Architecture::FCN;
	if (name == "deeplabv3") return Architecture::DeepLabV3;
	throw std::invalid_argument("unknown architecture '" + name + "' (expected fcn or deeplabv3)");
}

Backbone parseBackbone(const std::string& name)
{
	if (name == "resnet50") return Backbone::ResNet50;
	if (name == "resnet101") return Backbone::ResNet101;
	throw std::invalid_argument("unknown backbone '" + name + "' (expected resnet50 or resnet101)");
}

torch::nn::Sequential FCNHead(int64_t in_channels, int64_t num_classes)
{
	const int64_t inter_channels = in_channels / 4;

	return torch::nn::Sequential(
		torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, inter_channels, 3).padding(1).bias(false)),
		torch::nn::BatchNorm2d(inter_channels),
		torch::nn::ReLU(),
		torch::nn::Dropout(0.1),
		torch::nn::Conv2d(torch::nn::Conv2dOptions(inter_channels, num_classes, 1)));
}

SegmentationModelImpl::SegmentationModelImpl(const SegmentationModelOptions& options)
{
	switch (options.backbone)
	{
	case Backbone::ResNet50:
		_backbone = makeBackbone<ResNet50>(options.backbone_weights);
		break;
	case Backbone::ResNet101:
		_backbone = makeBackbone<ResNet101>(options.backbone_weights);
		break;
	}
	register_module("backbone", _backbone);

	switch (options.architecture)
	{
	case Architecture::FCN:
		_classifier = FCNHead(kLayer4Channels, options.num_classes);
		break;
	case Architecture::DeepLabV3:
		_classifier = DeepLabHead(kLayer4Channels, options.num_classes);
		break;
	}
	register_module("classifier", _classifier);

	if (options.aux_loss)
		_aux_classifier = register_module("aux_classifier", FCNHead(kLayer3Channels, options.num_classes));
}

std::unordered_map<std::string, torch::Tensor> SegmentationModelImpl::forward(torch::Tensor x)
{
	const int64_t h = x.size(2), w = x.size(3);

	const auto features = _backbone->forward(x);

	std::unordered_map<std::string, torch::Tensor> result;
	result.emplace("out", upsample(_classifier->forward(features["layer4"]), h, w));

	if (!_aux_classifier.is_empty())
		result.emplace("aux", upsample(_aux_classifier->forward(features["layer3"]), h, w));

	return result;
}
