#include <utils/state_dict.h>

#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

void loadStateDict(torch::nn::Module& module, const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::runtime_error("cannot open state dict: " + path);
	const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

	const torch::IValue value = torch::pickle_load(bytes);
	if (!value.isGenericDict())
		throw std::runtime_error(path + " is not a state dict (expected a dict of name -> tensor)");

	std::unordered_map<std::string, torch::Tensor> state;
	for (const auto& entry : value.toGenericDict())
	{
		if (entry.key().isString() && entry.value().isTensor())
			state.emplace(entry.key().toStringRef(), entry.value().toTensor());
	}

	torch::NoGradGuard no_grad;

	const auto assign = [&](const std::string& name, torch::Tensor& target)
	{
		const auto it = state.find(name);
		if (it == state.end())
			throw std::runtime_error(path + ": missing tensor '" + name + "'");
		if (it->second.sizes() != target.sizes())
		{
			std::ostringstream message;
			message << path << ": shape mismatch for '" << name << "', file has " << it->second.sizes()
				<< " but the model expects " << target.sizes();
			throw std::runtime_error(message.str());
		}
		target.copy_(it->second);
	};

	for (auto& parameter : module.named_parameters())
		assign(parameter.key(), parameter.value());
	for (auto& buffer : module.named_buffers())
		assign(buffer.key(), buffer.value());
}
