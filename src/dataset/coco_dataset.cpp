#include <dataset/coco_dataset.h>

#include <algorithm>
#include <random>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cocoapi/mask.h>
#include <utils/transforms.h>

namespace {

// Images whose selected objects cover less than this many pixels are skipped.
constexpr double kMinAnnotatedArea = 1000;

bool flipCoin()
{
	// get() may be called from several data loader workers at once.
	thread_local std::mt19937 rng{ std::random_device{}() };
	return std::bernoulli_distribution(0.5)(rng);
}

} // namespace

COCODataSet::COCODataSet(COCODataSetOptions options)
	: _options(std::move(options)), _coco(std::make_shared<const COCONote>(_options.annotation_file))
{
	if (_options.categories.empty())
		throw std::invalid_argument("COCODataSet: at least one category id is required");

	for (size_t i = 0; i < _options.categories.size(); ++i)
	{
		const int cat_id = _options.categories[i];
		if (!_coco->cats.count(cat_id))
			throw std::invalid_argument("COCODataSet: unknown category id " + std::to_string(cat_id));
		_cat_to_label.emplace(cat_id, static_cast<int>(i) + 1);
	}

	for (int64_t img_id : _coco->GetImgIds()) // already sorted by id
	{
		if (_options.remove_images_without_annotations)
		{
			double area = 0;
			for (const auto& ann : _coco->LoadAnns(_coco->GetAnnIds({ img_id }, _options.categories)))
				area += ann.area;
			if (area <= kMinAnnotatedArea)
				continue;
		}
		_ids.push_back(img_id);
	}
}

torch::data::Example<> COCODataSet::get(size_t index)
{
	const int64_t img_id = _ids.at(index);
	const Image& info = _coco->imgs.at(img_id);

	const auto path = _options.image_root / info.file_name;
	cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
	if (img.empty())
		throw std::runtime_error("cannot read image: " + path.string());

	// Build the label map at the original resolution: 0 is the background and
	// every pixel of a selected object gets the label of its category.
	// Where objects overlap the larger label wins.
	cv::Mat label = cv::Mat::zeros(img.rows, img.cols, CV_8UC1);
	for (const auto& ann : _coco->LoadAnns(_coco->GetAnnIds({ img_id }, _options.categories)))
	{
		const coco::Mask mask = coco::annToMask(ann, img.rows, img.cols);
		if (mask.data.empty())
			continue;
		if (static_cast<int>(mask.height) != img.rows || static_cast<int>(mask.width) != img.cols)
			throw std::runtime_error("annotation " + std::to_string(ann.id) + " does not match the size of " + path.string());

		const auto value = static_cast<uchar>(_cat_to_label.at(ann.category_id));
		for (int y = 0; y < label.rows; ++y)
		{
			uchar* row = label.ptr<uchar>(y);
			const coco::byte* mask_row = mask.data.data() + static_cast<size_t>(y) * mask.width;
			for (int x = 0; x < label.cols; ++x)
				if (mask_row[x])
					row[x] = std::max(row[x], value);
		}
	}

	// Labels must not be interpolated, so the mask is resized with nearest neighbour.
	const cv::Size size(_options.base_size, _options.base_size);
	cv::resize(img, img, size, 0, 0, cv::INTER_LINEAR);
	cv::resize(label, label, size, 0, 0, cv::INTER_NEAREST);

	if (_options.augment && flipCoin())
	{
		cv::flip(img, img, 1);
		cv::flip(label, label, 1);
	}

	torch::Tensor target = torch::from_blob(label.data, { label.rows, label.cols }, torch::kByte).to(torch::kLong);

	// to() above and imageToTensor() both copy, so the tensors outlive the cv::Mat buffers.
	return { transforms::imageToTensor(img), target };
}

torch::optional<size_t> COCODataSet::size() const
{
	return _ids.size();
}
