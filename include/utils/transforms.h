#pragma once

#include <opencv2/core.hpp>
#include <torch/torch.h>

namespace transforms {

// Converts an 8-bit BGR image (OpenCV layout, H x W x 3) into the tensor the
// networks expect: float RGB, 3 x H x W, scaled to [0, 1] and normalized with
// the ImageNet mean / std used by the torchvision backbones.
torch::Tensor imageToTensor(const cv::Mat& bgr);

} // namespace transforms
