#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

/*
Wraps a ResNet and returns the activations of the requested layers
(same idea as torchvision.models._utils.IntermediateLayerGetter).

The children of the wrapped network are re-registered under their original
names up to the last requested layer; everything after it (e.g. "fc") is dropped.
*/
class IntermediateLayerGetterImpl : public torch::nn::Module
{
public:
	template <typename Net>
	IntermediateLayerGetterImpl(Net net, std::vector<std::string> return_layers)
		: _return_layers(std::move(return_layers))
	{
		size_t remaining = _return_layers.size();
		for (const auto& child : net->named_children())
		{
			if (remaining == 0)
				break;
			register_module(child.key(), child.value());
			if (is_return_layer(child.key()))
				--remaining;
		}

		if (remaining != 0)
			throw std::invalid_argument("IntermediateLayerGetter: return_layers are not present in the model");
	}

	// Layer name -> activation, in network order.
	torch::OrderedDict<std::string, torch::Tensor> forward(torch::Tensor x);

private:
	bool is_return_layer(const std::string& name) const
	{
		return std::find(_return_layers.begin(), _return_layers.end(), name) != _return_layers.end();
	}

	std::vector<std::string> _return_layers;
};

TORCH_MODULE(IntermediateLayerGetter);
