#include <models/intermediate_layer_getter.h>

torch::OrderedDict<std::string, torch::Tensor> IntermediateLayerGetterImpl::forward(torch::Tensor x)
{
	torch::OrderedDict<std::string, torch::Tensor> results;

	// torch::nn::Module has no virtual forward(), so dispatch on the layer
	// types a ResNet stem / body is made of.
	for (const auto& child : named_children())
	{
		const auto& module = child.value();

		if (auto* conv = module->as<torch::nn::Conv2d>())
			x = conv->forward(x);
		else if (auto* bn = module->as<torch::nn::BatchNorm2d>())
			x = bn->forward(x).relu_(); // the stem is conv1 -> bn1 -> relu -> maxpool
		else if (auto* pool = module->as<torch::nn::MaxPool2d>())
			x = pool->forward(x);
		else if (auto* layer = module->as<torch::nn::Sequential>())
			x = layer->forward(x);
		else
			throw std::runtime_error("IntermediateLayerGetter: unsupported layer '" + child.key() + "'");

		if (is_return_layer(child.key()))
			results.insert(child.key(), x);
	}

	return results;
}
