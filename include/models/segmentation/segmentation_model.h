#pragma once

#include <string>
#include <unordered_map>

#include <torch/torch.h>

#include "../intermediate_layer_getter.h"

enum class Architecture { FCN, DeepLabV3 };
enum class Backbone { ResNet50, ResNet101 };

Architecture parseArchitecture(const std::string& name); // "fcn" | "deeplabv3"
Backbone parseBackbone(const std::string& name);         // "resnet50" | "resnet101"

struct SegmentationModelOptions
{
	Architecture architecture = Architecture::DeepLabV3;
	Backbone backbone = Backbone::ResNet101;
	// Number of output classes including the background.
	int64_t num_classes = 21;
	// Adds an FCN head on layer3 whose loss is used as an auxiliary loss.
	bool aux_loss = true;
	// ImageNet weights exported with tools/convert.py. Leave empty to start
	// from random weights, or when a full checkpoint is loaded afterwards.
	std::string backbone_weights;
};

class SegmentationModelImpl : public torch::nn::Module
{
public:
	explicit SegmentationModelImpl(const SegmentationModelOptions& options = {});

	// "out": N x num_classes x H x W logits; "aux": the same from the auxiliary head (if enabled).
	std::unordered_map<std::string, torch::Tensor> forward(torch::Tensor x);

	IntermediateLayerGetter _backbone{ nullptr };
	torch::nn::Sequential _classifier{ nullptr };
	torch::nn::Sequential _aux_classifier{ nullptr };
};

TORCH_MODULE(SegmentationModel);

// 3x3 conv -> BN -> ReLU -> dropout -> 1x1 conv
torch::nn::Sequential FCNHead(int64_t in_channels, int64_t num_classes);
