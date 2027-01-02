/*
* FillBound.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The bound of the vertices that the fill of a hole adds to a piece.
// Library-internal header.
#pragma once

#include <halfmesh/HalfMesh.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace halfmesh {
namespace detail {

// The smallest positive one on the rim; 0, which locks, when there is none.
// `boundOf` gives the bound of a rim vertex, 0 for one without.
template <typename BoundOf>
float FillBound(const std::vector<HalfMesh::VIndex>& rim, const BoundOf& boundOf)
{
	float smallest = std::numeric_limits<float>::max();
	for (const HalfMesh::VIndex v : rim)
		if (const float bound = boundOf(v); bound > 0)
			smallest = std::min(smallest, bound);
	return smallest < std::numeric_limits<float>::max() ? smallest : 0.f;
}

} // namespace detail
} // namespace halfmesh
