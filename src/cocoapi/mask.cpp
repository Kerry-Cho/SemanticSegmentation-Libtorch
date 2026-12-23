#include <cocoapi/mask.h>

#include <numeric>
#include <stdexcept>
#include <string>

namespace coco {
namespace {

// Owns an array of C RLE structs from mask_api.
class RLEs
{
public:
	explicit RLEs(siz n) : _n(n) { rlesInit(&_R, n); }
	~RLEs() { rlesFree(&_R, _n); }
	RLEs(const RLEs&) = delete;
	RLEs& operator=(const RLEs&) = delete;

	RLE* get() { return _R; }
	RLE& operator[](siz i) { return _R[i]; }

private:
	RLE* _R = nullptr;
	siz _n = 0;
};

Mask decode(const RLE& rle, const Annotation& ann)
{
	// rleDecode trusts the counts, so make sure they exactly cover the canvas first.
	const siz total = std::accumulate(rle.cnts, rle.cnts + rle.m, siz{ 0 });
	if (total != rle.h * rle.w)
		throw std::runtime_error("annotation " + std::to_string(ann.id) + ": RLE counts do not match its size");

	// mask_api decodes in column-major (Fortran) order.
	std::vector<byte> column_major(rle.h * rle.w);
	rleDecode(&rle, column_major.data(), 1);

	Mask mask{ rle.h, rle.w, std::vector<byte>(rle.h * rle.w) };
	for (siz x = 0; x < rle.w; ++x)
		for (siz y = 0; y < rle.h; ++y)
			mask.data[y * rle.w + x] = column_major[x * rle.h + y];
	return mask;
}

} // namespace

Mask annToMask(const Annotation& ann, siz height, siz width)
{
	if (!ann.segmentation.empty())
	{ // polygons: one object can consist of several parts
		std::vector<const std::vector<double>*> polygons;
		for (const auto& polygon : ann.segmentation)
			if (polygon.size() >= 6) // at least 3 points
				polygons.push_back(&polygon);

		if (polygons.empty())
			return Mask{ height, width, std::vector<byte>(height * width, 0) };

		RLEs parts(polygons.size());
		for (siz i = 0; i < polygons.size(); ++i)
			rleFrPoly(&parts[i], polygons[i]->data(), polygons[i]->size() / 2, height, width);

		RLEs merged(1);
		rleMerge(parts.get(), merged.get(), polygons.size(), /*intersect=*/0);
		return decode(merged[0], ann);
	}

	if (!ann.counts.empty())
	{ // uncompressed RLE
		RLEs rle(1);
		std::vector<uint> counts(ann.counts.begin(), ann.counts.end());
		rleInit(rle.get(), ann.size.first, ann.size.second, counts.size(), counts.data());
		return decode(rle[0], ann);
	}

	if (!ann.compressed_rle.empty())
	{ // compressed RLE
		RLEs rle(1);
		std::string counts = ann.compressed_rle; // rleFrString wants a mutable buffer
		rleFrString(rle.get(), counts.data(), ann.size.first, ann.size.second);
		return decode(rle[0], ann);
	}

	return Mask{ height, width, std::vector<byte>(height * width, 0) };
}

} // namespace coco
