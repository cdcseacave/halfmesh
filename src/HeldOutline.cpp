/*
* HeldOutline.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// See HeldOutline.h.

#include "HeldOutline.h"
#include "IndexUtils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace halfmesh {
namespace detail {

// a piece of a segment no longer than this share of the tolerance is told by its
// middle
static constexpr float kSmallestShare = 1.f / 1024;
static constexpr unsigned kMostCuts = 2048;
// one distance measured to a face and to a side of it: apart by no more than this
static constexpr float kSameDistance = 1.0001f;

HeldOutline::HeldOutline(const TriangleBVH& tree, const std::vector<uint8_t>& frozen) :
    tree(tree), frozen(frozen)
{
	if (frozen.empty())
		return;
	for (const Mesh::Face& face : tree.GetMesh().faces)
		for (int c = 0; c < 3; ++c)
			if (frozen[face[c]] && frozen[face[(c + 1) % 3]])
				edges.push_back(EdgeKey(face[c], face[(c + 1) % 3]));
	std::sort(edges.begin(), edges.end());
	// an open edge has one face
	size_t kept = 0;
	for (size_t i = 0, end; i < edges.size(); i = end) {
		for (end = i + 1; end < edges.size() && edges[end] == edges[i];)
			++end;
		if (end - i == 1)
			edges[kept++] = edges[i];
	}
	edges.resize(kept);
}

bool HeldOutline::Has(VIndex a, VIndex b) const
{
	return std::binary_search(edges.begin(), edges.end(), EdgeKey(a, b));
}

bool HeldOutline::StaysClear(const Vertex& x0, const Vertex& x1, float toleranceSq) const
{
	if (!(toleranceSq > 0))
		return false;
	const float tolerance = std::sqrt(toleranceSq), smallest = kSmallestShare * tolerance;
	std::vector<std::pair<Vertex, Vertex>> spans{{x0, x1}};
	unsigned cuts = 0;
	while (!spans.empty()) {
		const auto [from, to] = spans.back();
		spans.pop_back();
		const Vertex middle = (from + to) / Mesh::Type(2);
		const float half = (to - from).norm() / 2;
		// (a little over the reach, the distance itself being compared after)
		const TriangleBVH::NearestNeighbor nearest = tree.NearestPoint(middle, (tolerance + half) * kSameDistance);
		if (!nearest.IsValid() || nearest.dist > tolerance + half)
			continue;
		const float held = DistanceToFrozen(nearest.idxFace, middle);
		if (held + half <= tolerance)
			continue;
		if (nearest.dist <= tolerance && held > std::max(tolerance, nearest.dist * kSameDistance))
			return false;
		if (half <= smallest || middle == from || middle == to)
			continue;
		if (++cuts > kMostCuts)
			return false;
		spans.emplace_back(from, middle);
		spans.emplace_back(middle, to);
	}
	return true;
}

// how far a point is from the vertices and sides of a face that stay
float HeldOutline::DistanceToFrozen(FIndex f, const Vertex& x) const
{
	float least = std::numeric_limits<float>::max();
	if (frozen.empty())
		return least;
	const Mesh& mesh = tree.GetMesh();
	const Mesh::Face& face = mesh.faces[f];
	for (int c = 0; c < 3; ++c) {
		const VIndex a = face[c], b = face[(c + 1) % 3];
		if (!frozen[a])
			continue;
		const Vertex offset = x - mesh.vertices[a];
		least = std::min(least, offset.norm());
		if (!frozen[b] || !Has(a, b))
			continue;
		const Vertex along = mesh.vertices[b] - mesh.vertices[a];
		const float lengthSq = along.squaredNorm();
		if (lengthSq > 0)
			least = std::min(least, (offset - along * std::clamp(offset.dot(along) / lengthSq, 0.f, 1.f)).norm());
	}
	return least;
}

} // namespace detail
} // namespace halfmesh
