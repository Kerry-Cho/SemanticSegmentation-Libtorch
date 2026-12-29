#pragma once

#include <vector>

#include "coco_note.h"
#include "mask_api.h"

namespace coco {

// Binary mask in row-major (C) order: data[y * width + x] is 1 inside the object.
struct Mask
{
	siz height = 0;
	siz width = 0;
	std::vector<byte> data;
};

// Rasterizes an annotation (polygons, uncompressed RLE or compressed RLE)
// onto a height x width canvas. An annotation without segmentation yields an empty mask.
Mask annToMask(const Annotation& ann, siz height, siz width);

} // namespace coco
