#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

#include <torch/torch.h>

#include "loss.h"
#include "models/segmentation/segmentation_model.h"
#include "utils/metric_logger.h"

// "poly" learning rate policy used by DeepLab: lr = base_lr * (1 - iter / total_iters) ^ power
class PolyLR
{
public:
	PolyLR(torch::optim::Optimizer& optimizer, int64_t total_iters, double power = 0.9)
		: _optimizer(optimizer), _total_iters(total_iters), _power(power)
	{
		for (auto& group : _optimizer.param_groups())
			_base_lrs.push_back(group.options().get_lr());
	}

	// Call once after every optimizer step.
	void step()
	{
		++_iter;
		const double factor = std::pow(1.0 - std::min<double>(_iter, _total_iters) / _total_iters, _power);

		auto& groups = _optimizer.param_groups();
		for (size_t i = 0; i < groups.size(); ++i)
			groups[i].options().set_lr(_base_lrs[i] * factor);
	}

	double lr() const { return _optimizer.param_groups().front().options().get_lr(); }

private:
	torch::optim::Optimizer& _optimizer;
	std::vector<double> _base_lrs;
	int64_t _total_iters;
	double _power;
	int64_t _iter = 0;
};

template <typename DataLoader>
void train_one_epoch(SegmentationModel& model, const torch::Device& device, DataLoader& data_loader,
	torch::optim::Optimizer& optimizer, PolyLR& lr_scheduler, int epoch, int64_t iters_per_epoch, int print_freq = 20)
{
	using clock = std::chrono::steady_clock;
	using seconds = std::chrono::duration<double>;

	model->train();
	MetricLogger meters;

	int64_t iteration = 0;
	auto end = clock::now();

	for (const auto& batch : data_loader)
	{
		const seconds data_time = clock::now() - end;

		const auto data = batch.data.to(device);
		const auto targets = batch.target.to(device);

		optimizer.zero_grad();
		const auto output = model->forward(data);
		auto loss = criterion(output, targets);
		loss.backward();
		optimizer.step();
		lr_scheduler.step();

		const seconds batch_time = clock::now() - end;
		end = clock::now();
		++iteration;

		meters.update("loss", loss.template item<float>());
		meters.update("time", static_cast<float>(batch_time.count()));
		meters.update("data", static_cast<float>(data_time.count()));

		if (iteration == 1 || iteration % print_freq == 0 || iteration == iters_per_epoch)
		{
			const auto eta = static_cast<int64_t>(meters["time"].global_avg() * (iters_per_epoch - iteration));
			std::cout << "epoch: " << epoch << "  iter: " << iteration << "/" << iters_per_epoch
				<< "  eta: " << eta / 3600 << "h " << std::setw(2) << std::setfill('0') << (eta / 60) % 60 << "m "
				<< std::setw(2) << eta % 60 << "s" << std::setfill(' ')
				<< "  lr: " << lr_scheduler.lr() << "  " << meters << std::endl;
		}
	}
}

template <typename DataLoader>
void evaluate(SegmentationModel& model, const torch::Device& device, DataLoader& data_loader, int64_t num_classes)
{
	model->eval();
	torch::NoGradGuard no_grad;

	ConfusionMatrix confmat(num_classes, device);

	for (const auto& batch : data_loader)
	{
		const auto data = batch.data.to(device);
		const auto targets = batch.target.to(device);

		const auto output = model->forward(data);
		confmat.update(targets.flatten(), output.at("out").argmax(1).flatten());
	}

	std::cout << "test  " << confmat << std::flush;
}
