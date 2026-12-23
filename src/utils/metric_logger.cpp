#include <utils/metric_logger.h>

#include <algorithm>
#include <numeric>
#include <vector>

ConfusionMatrix::ConfusionMatrix(int64_t num_classes, torch::Device device)
	: _num_classes(num_classes),
	_mat(torch::zeros({ num_classes, num_classes }, torch::TensorOptions().dtype(torch::kInt64).device(device)))
{
}

void ConfusionMatrix::update(const torch::Tensor& target, const torch::Tensor& prediction)
{
	torch::NoGradGuard no_grad;

	const auto valid = (target >= 0) & (target < _num_classes);
	const auto inds = _num_classes * target.masked_select(valid) + prediction.masked_select(valid);

	_mat += torch::bincount(inds, {}, _num_classes * _num_classes).reshape({ _num_classes, _num_classes });
}

void ConfusionMatrix::reset()
{
	_mat.zero_();
}

ConfusionMatrix::Metrics ConfusionMatrix::compute() const
{
	const auto mat = _mat.to(torch::kFloat64);
	const auto diag = torch::diag(mat);

	// Classes that never occur produce 0 / 0 = NaN and are skipped by nanmean() when reporting.
	return {
		diag.sum() / mat.sum(),
		diag / mat.sum(1),
		diag / (mat.sum(1) + mat.sum(0) - diag),
	};
}

std::ostream& operator<<(std::ostream& os, const ConfusionMatrix& confusion)
{
	const auto metrics = confusion.compute();

	os << "global correct: " << metrics.global_accuracy.item<double>() * 100
		<< "  mean IoU: " << metrics.iou.nanmean().item<double>() * 100 << "\n";
	return os;
}

SmoothedValue::SmoothedValue(size_t window_size) : _window_size(window_size) {}

void SmoothedValue::update(float value)
{
	if (_window.size() == _window_size)
		_window.pop_front();
	_window.push_back(value);

	_count += 1;
	_total += value;
}

float SmoothedValue::median() const
{
	if (_window.empty())
		return 0;

	std::vector<float> sorted(_window.begin(), _window.end());
	const auto mid = sorted.begin() + sorted.size() / 2;
	std::nth_element(sorted.begin(), mid, sorted.end());
	return *mid;
}

float SmoothedValue::avg() const
{
	if (_window.empty())
		return 0;
	return std::accumulate(_window.begin(), _window.end(), 0.0f) / _window.size();
}

float SmoothedValue::global_avg() const
{
	return _count == 0 ? 0 : static_cast<float>(_total / _count);
}

MetricLogger::MetricLogger(std::string delimiter) : _delimiter(std::move(delimiter)) {}

void MetricLogger::update(const std::string& name, float value)
{
	_meters[name].update(value);
}

const SmoothedValue& MetricLogger::operator[](const std::string& name) const
{
	return _meters.at(name);
}

std::ostream& operator<<(std::ostream& os, const MetricLogger& logger)
{
	for (const auto& [name, meter] : logger._meters)
		os << name << ": " << meter.median() << " (" << meter.global_avg() << ")" << logger._delimiter;
	return os;
}
