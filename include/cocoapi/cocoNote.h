#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct Annotation
{
	int64_t id = 0;
	int64_t image_id = 0;
	int category_id = 0;
	// Polygon segmentation: one [x1, y1, x2, y2, ...] list per polygon.
	std::vector<std::vector<double>> segmentation;
	// RLE segmentation (iscrowd = 1): either uncompressed counts or a compressed string.
	std::vector<uint32_t> counts;
	std::string compressed_rle;
	std::pair<int, int> size{ 0, 0 }; // RLE canvas size as (height, width)
	double area = 0;
	std::vector<double> bbox; // x, y, width, height
	bool iscrowd = false;
};

struct Image
{
	int64_t id = 0;
	int width = 0;
	int height = 0;
	std::string file_name;
};

struct Category
{
	int id = 0;
	std::string name;
	std::string supercategory;
};

/*
Parser of MS COCO annotation files (instances_*.json).
The JSON document is only alive while parsing; afterwards everything is
served from the indexes below.
*/
class COCONote
{
public:
	COCONote() = default;
	explicit COCONote(const std::filesystem::path& annotation_file);

	void Parse(const std::filesystem::path& annotation_file);

	// Empty filters mean "do not filter". areaRng is [min, max].
	std::vector<int64_t> GetAnnIds(const std::vector<int64_t>& imgIds = {}, const std::vector<int>& catIds = {},
		const std::vector<double>& areaRng = {}, std::optional<bool> iscrowd = std::nullopt) const;
	std::vector<int> GetCatIds(const std::vector<std::string>& catNms = {}, const std::vector<std::string>& supNms = {},
		const std::vector<int>& catIds = {}) const;
	std::vector<int64_t> GetImgIds() const;

	std::vector<Annotation> LoadAnns(const std::vector<int64_t>& ids) const;
	std::vector<Image> LoadImgs(const std::vector<int64_t>& ids) const;

	std::map<int64_t, Annotation> anns;
	std::map<int64_t, Image> imgs;
	std::map<int, Category> cats;
	std::map<int64_t, std::vector<int64_t>> imgToAnns; // image id -> annotation ids
	std::map<int, std::vector<int64_t>> catToImgs;     // category id -> image ids
};
