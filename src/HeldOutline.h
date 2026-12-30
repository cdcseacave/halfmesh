/*
* HeldOutline.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The mesh of a run against a caller's reference as it came, and where an edge of
// that reference leaves it for good. Library-internal header.
#pragma once

#include <halfmesh/TriangleBVH.h>

#include <cstdint>
#include <vector>

namespace halfmesh {
namespace detail {

class HeldOutline
{
	public:
	typedef Mesh::Vertex Vertex;
	typedef Mesh::VIndex VIndex;
	typedef Mesh::FIndex FIndex;

	// `frozen`: per vertex, whether it is on the outline and never moves; empty:
	// none. Both have to outlive this.
	HeldOutline(const TriangleBVH& tree, const std::vector<uint8_t>& frozen);

	// the mesh to search
	const TriangleBVH& tree;

	// whether an edge is an open one that stays
	bool Has(VIndex a, VIndex b) const;

	// Whether no collapse can matter to a segment: each point of it is further
	// from the mesh than the tolerance, or within that of what of the outline
	// stays. False also where that is not shown.
	bool StaysClear(const Vertex& x0, const Vertex& x1, float toleranceSq) const;

	private:
	float DistanceToFrozen(FIndex f, const Vertex& x) const;

	const std::vector<uint8_t>& frozen;
	std::vector<uint64_t> edges; // EdgeKey(), sorted
};

} // namespace detail
} // namespace halfmesh
