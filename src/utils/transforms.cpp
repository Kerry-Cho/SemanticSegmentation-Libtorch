#include <utils/transforms.h>

#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace transforms {

torch::Tensor imageToTensor(const cv::Mat& bgr)
{
	if (bgr.empty() || bgr.type() != CV_8UC3)
		throw std::invalid_argument("imageToTensor expects a non-empty 8-bit BGR image");

	cv::Mat rgb;
	cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB); // always yields a continuous buffer

	// from_blob does not own the memory; permute + to(float) makes the copy.
	torch::Tensor tensor = torch::from_blob(rgb.data, { rgb.rows, rgb.cols, 3 }, torch::kByte)
		.permute({ 2, 0, 1 })
		.to(torch::kFloat32)
		.div_(255);

	static const torch::Tensor mean = torch::tensor({ 0.485f, 0.456f, 0.406f }).view({ 3, 1, 1 });
	static const torch::Tensor std = torch::tensor({ 0.229f, 0.224f, 0.225f }).view({ 3, 1, 1 });
	return tensor.sub_(mean).div_(std).contiguous();
}

} // namespace transforms
