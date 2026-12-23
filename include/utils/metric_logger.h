#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <ostream>
#include <string>

#include <torch/torch.h>

// Accumulates a num_classes x num_classes confusion matrix (rows: ground truth, columns: prediction).
class ConfusionMatrix
{
public:
	ConfusionMatrix(int64_t num_classes, torch::Device device);

	// Both tensors are flat int64 class indices. Targets outside [0, num_classes) are ignored.
	void update(const torch::Tensor& target, const torch::Tensor& prediction);
	void reset();

	struct Metrics
	{
		torch::Tensor global_accuracy; // scalar
		torch::Tensor class_accuracy;  // per class
		torch::Tensor iou;             // per class
	};
	Metrics compute() const;

private:
	int64_t _num_classes;
	torch::Tensor _mat;

	friend std::ostream& operator<<(std::ostream& os, const ConfusionMatrix& confusion);
};

// Tracks a series of values and provides smoothed values over a window as well as the global average.
class SmoothedValue
{
public:
	explicit SmoothedValue(size_t window_size = 20);

	void update(float value);
	float median() const;
	float avg() const;
	float global_avg() const;

private:
	size_t _window_size;
	std::deque<float> _window;
	double _total = 0;
	int64_t _count = 0;
};

class MetricLogger
{
public:
	explicit MetricLogger(std::string delimiter = "  ");

	void update(const std::string& name, float value);
	const SmoothedValue& operator[](const std::string& name) const;

private:
	std::string _delimiter;
	std::map<std::string, SmoothedValue> _meters;

	friend std::ostream& operator<<(std::ostream& os, const MetricLogger& logger);
};
