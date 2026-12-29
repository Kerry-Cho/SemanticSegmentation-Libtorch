#include <cocoapi/coco_note.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <nlohmann/json.hpp>

using nlohmann::json;

namespace {

template <typename T>
bool contains(const std::vector<T>& values, const T& value)
{
	return std::find(values.begin(), values.end(), value) != values.end();
}

Annotation parseAnnotation(const json& j)
{
	Annotation ann;
	ann.id = j.at("id").get<int64_t>();
	ann.image_id = j.at("image_id").get<int64_t>();
	ann.category_id = j.at("category_id").get<int>();
	ann.area = j.value("area", 0.0);
	ann.iscrowd = j.value("iscrowd", 0) != 0;

	if (auto bbox = j.find("bbox"); bbox != j.end())
		ann.bbox = bbox->get<std::vector<double>>();

	auto seg = j.find("segmentation");
	if (seg == j.end() || seg->is_null())
		return ann;

	if (seg->is_array())
	{ // polygons
		ann.segmentation = seg->get<std::vector<std::vector<double>>>();
	}
	else if (seg->is_object())
	{ // RLE
		const auto size = seg->at("size").get<std::vector<int>>();
		if (size.size() != 2)
			throw std::runtime_error("annotation " + std::to_string(ann.id) + ": RLE size must be [height, width]");
		ann.size = { size[0], size[1] };

		const auto& counts = seg->at("counts");
		if (counts.is_array())
			ann.counts = counts.get<std::vector<uint32_t>>();
		else if (counts.is_string())
			ann.compressed_rle = counts.get<std::string>();
		else
			throw std::runtime_error("annotation " + std::to_string(ann.id) + ": unsupported RLE counts type");
	}
	else
	{
		throw std::runtime_error("annotation " + std::to_string(ann.id) + ": unsupported segmentation type");
	}

	return ann;
}

} // namespace

COCONote::COCONote(const std::filesystem::path& annotation_file)
{
	Parse(annotation_file);
}

void COCONote::Parse(const std::filesystem::path& annotation_file)
{
	std::ifstream ifs(annotation_file);
	if (!ifs)
		throw std::runtime_error("cannot open annotation file: " + annotation_file.string());

	std::cout << "loading annotations into memory... (" << annotation_file.string() << ")" << std::endl;
	const auto start = std::chrono::steady_clock::now();

	const json dataset = json::parse(ifs);

	anns.clear();
	imgs.clear();
	cats.clear();
	imgToAnns.clear();
	catToImgs.clear();

	if (auto it = dataset.find("images"); it != dataset.end())
	{
		for (const auto& j : *it)
		{
			Image img;
			img.id = j.at("id").get<int64_t>();
			img.width = j.at("width").get<int>();
			img.height = j.at("height").get<int>();
			img.file_name = j.at("file_name").get<std::string>();
			imgs.emplace(img.id, std::move(img));
		}
	}

	if (auto it = dataset.find("categories"); it != dataset.end())
	{
		for (const auto& j : *it)
		{
			Category cat;
			cat.id = j.at("id").get<int>();
			cat.name = j.at("name").get<std::string>();
			cat.supercategory = j.value("supercategory", std::string{});
			cats.emplace(cat.id, std::move(cat));
		}
	}

	if (auto it = dataset.find("annotations"); it != dataset.end())
	{
		for (const auto& j : *it)
		{
			Annotation ann = parseAnnotation(j);
			imgToAnns[ann.image_id].push_back(ann.id);
			catToImgs[ann.category_id].push_back(ann.image_id);
			anns.emplace(ann.id, std::move(ann));
		}
	}

	const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
	std::cout << "Done : " << elapsed.count() << "s (" << imgs.size() << " images, " << anns.size()
		<< " annotations)" << std::endl;
}

std::vector<int64_t> COCONote::GetAnnIds(const std::vector<int64_t>& imgIds, const std::vector<int>& catIds,
	const std::vector<double>& areaRng, std::optional<bool> iscrowd) const
{
	if (!areaRng.empty() && areaRng.size() != 2)
		throw std::invalid_argument("areaRng must be [min, max]");

	std::vector<int64_t> candidates;
	if (imgIds.empty())
	{
		candidates.reserve(anns.size());
		for (const auto& [id, ann] : anns)
			candidates.push_back(id);
	}
	else
	{
		for (int64_t imgId : imgIds)
		{
			if (auto it = imgToAnns.find(imgId); it != imgToAnns.end())
				candidates.insert(candidates.end(), it->second.begin(), it->second.end());
		}
	}

	std::vector<int64_t> result;
	for (int64_t id : candidates)
	{
		const Annotation& ann = anns.at(id);
		if (!catIds.empty() && !contains(catIds, ann.category_id))
			continue;
		if (!areaRng.empty() && (ann.area < areaRng[0] || ann.area > areaRng[1]))
			continue;
		if (iscrowd && ann.iscrowd != *iscrowd)
			continue;
		result.push_back(id);
	}
	return result;
}

std::vector<int> COCONote::GetCatIds(const std::vector<std::string>& catNms, const std::vector<std::string>& supNms,
	const std::vector<int>& catIds) const
{
	std::vector<int> result;
	for (const auto& [id, cat] : cats)
	{
		if (!catNms.empty() && !contains(catNms, cat.name))
			continue;
		if (!supNms.empty() && !contains(supNms, cat.supercategory))
			continue;
		if (!catIds.empty() && !contains(catIds, id))
			continue;
		result.push_back(id);
	}
	return result;
}

std::vector<int64_t> COCONote::GetImgIds() const
{
	std::vector<int64_t> result;
	result.reserve(imgs.size());
	for (const auto& [id, img] : imgs)
		result.push_back(id);
	return result;
}

std::vector<Annotation> COCONote::LoadAnns(const std::vector<int64_t>& ids) const
{
	std::vector<Annotation> result;
	result.reserve(ids.size());
	for (int64_t id : ids)
		result.push_back(anns.at(id));
	return result;
}

std::vector<Image> COCONote::LoadImgs(const std::vector<int64_t>& ids) const
{
	std::vector<Image> result;
	result.reserve(ids.size());
	for (int64_t id : ids)
		result.push_back(imgs.at(id));
	return result;
}
