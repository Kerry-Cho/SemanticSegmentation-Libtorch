#pragma once

#include <string>
#include <unordered_map>

#include <torch/torch.h>

// Pixel-wise cross entropy over the "out" head, plus the auxiliary head (weight 0.5) when present.
// Pixels labelled 255 are ignored.
inline torch::Tensor criterion(const std::unordered_map<std::string, torch::Tensor>& outputs, const torch::Tensor& target)
{
	namespace F = torch::nn::functional;
	const auto options = F::CrossEntropyFuncOptions().ignore_index(255);

	torch::Tensor loss = F::cross_entropy(outputs.at("out"), target, options);
	if (auto aux = outputs.find("aux"); aux != outputs.end())
		loss = loss + 0.5 * F::cross_entropy(aux->second, target, options);

	return loss;
}
