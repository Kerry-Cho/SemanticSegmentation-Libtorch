#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <vector>

#include <torch/torch.h>

#include "../cocoapi/coco_note.h"

struct COCODataSetOptions
{
	// Path of the annotation file, e.g. <root>/annotations/instances_val2017.json
	std::filesystem::path annotation_file;
	// Directory holding the images (annotation files only store file names).
	std::filesystem::path image_root;
	// COCO category ids to learn. They are mapped to labels 1..N in this order,
	// label 0 is the background. See the MS COCO 2017 category list for the ids
	// (e.g. 17 = cat, 18 = dog).
	std::vector<int> categories;
	// Drop images that have no (or only tiny) annotations of the selected categories.
	bool remove_images_without_annotations = true;
	// Images and masks are resized to base_size x base_size.
	int base_size = 480;
	// Random horizontal flip. Enable for training, disable for validation.
	bool augment = false;
};

/*
Semantic segmentation view of a COCO instances dataset.

Example
auto val_dataset = COCODataSet({ root / "annotations/instances_val2017.json", root / "val2017", { 17, 18 } })
	.map(torch::data::transforms::Stack<>());

get() returns a normalized float image (3 x H x W, RGB) and an int64 label map (H x W).
*/
class COCODataSet : public torch::data::datasets::Dataset<COCODataSet>
{
public:
	explicit COCODataSet(COCODataSetOptions options);

	torch::data::Example<> get(size_t index) override;
	torch::optional<size_t> size() const override;

	// Number of output classes including the background.
	int64_t num_classes() const { return static_cast<int64_t>(_options.categories.size()) + 1; }

private:
	COCODataSetOptions _options;
	// Shared so that copies of the dataset (e.g. per data loader worker) stay cheap.
	std::shared_ptr<const COCONote> _coco;
	std::vector<int64_t> _ids;
	std::map<int, int> _cat_to_label;
};
