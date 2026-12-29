/*
* CallerReference.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// See CallerReference.h.

#include "CallerReference.h"
#include "IndexUtils.h"
#include "ParallelFor.h"

#include <halfmesh/Mesh.h>
#include <halfmesh/TriangleBVH.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

// a face without area, or with a vertex nowhere, is no surface
bool IsSurface(std::span<const Vertex> vertices, const Face& face)
{
	return face[0] != face[1] && face[1] != face[2] && face[2] != face[0] && vertices[face[0]].allFinite() && vertices[face[1]].allFinite() && vertices[face[2]].allFinite();
}

// a little over a distance, which is itself compared after
float Within(float distanceSq) { return std::sqrt(distanceSq) * 1.001f + std::numeric_limits<float>::min(); }

} // namespace

CallerReference::CallerReference(const SimplifyInput& input, BS::light_thread_pool& pool) :
    vertices(input.params.reference.vertices), input(input)
{
	const SimplifyReference& given = input.params.reference;
	faces.reserve(given.faces.size());
	std::copy_if(given.faces.begin(), given.faces.end(), std::back_inserter(faces), [this](const Face& face) { return IsSurface(vertices, face); });
	tolerance.resize(vertices.size());
	for (size_t r = 0; r < tolerance.size(); ++r)
		tolerance[r] = given.maxError[r] > 0 ? given.maxError[r] : -1.f;
	SpreadTolerance(tolerance, faces);
	Nearest nearest;
	FindNearest(pool, nearest);
	TakeSmallerBounds(nearest);
	ListHeld(nearest);
	if (input.locked.empty())
		return;
	frozen = input.OpenVertices();
	for (size_t v = 0; v < frozen.size(); ++v)
		frozen[v] = frozen[v] && input.locked[v];
}

void CallerReference::FindNearest(BS::light_thread_pool& pool, Nearest& nearest)
{
	const size_t numVertices = input.vertices.size(), numRef = vertices.size();
	nearest.holder.assign(numRef, NO_ID);
	nearest.gap.assign(numRef, 0.f);
	nearest.underGap.assign(numVertices, 0.f);
	under.assign(numVertices, NO_ID);
	toleranceAt.assign(numVertices, 0.f);
	Eigen::AlignedBox<Type, 3> box;
	for (const Face& face : input.faces)
		for (int c = 0; c < 3; ++c)
			box.extend(input.vertices[face[c]]);
	const float reach = Within(*std::max_element(tolerance.begin(), tolerance.end()));
	// the mesh, and of the reference what may be near it
	Mesh near;
	std::vector<uint32_t> nearId;
	std::optional<TriangleBVH> nearTree;
	ParallelForEach(pool, 2, [&](size_t i) {
		if (i == 0) {
			searched->mesh.vertices.assign(input.vertices.begin(), input.vertices.end());
			searched->mesh.faces.assign(input.faces.begin(), input.faces.end());
			searched->tree.emplace(searched->mesh);
			return;
		}
		const Eigen::AlignedBox<Type, 3> reached(box.min().array() - reach, box.max().array() + reach);
		for (size_t f = 0; f < faces.size(); ++f) {
			const Face& face = faces[f];
			Eigen::AlignedBox<Type, 3> around(vertices[face[0]]);
			around.extend(vertices[face[1]]).extend(vertices[face[2]]);
			if (!reached.intersects(around))
				continue;
			near.faces.push_back(face);
			nearId.push_back(static_cast<uint32_t>(f));
		}
		if (near.faces.empty())
			return;
		near.vertices.assign(vertices.begin(), vertices.end());
		nearTree.emplace(near, 4u, TriangleBVH::Split::Morton);
	});
	std::vector<uint8_t> used(numRef, 0);
	for (const Face& face : near.faces)
		used[face[0]] = used[face[1]] = used[face[2]] = 1;
	ParallelForPool(pool, numRef, [&](size_t r) {
		if (!used[r] || !(box.squaredExteriorDistance(vertices[r]) <= tolerance[r]))
			return;
		const TriangleBVH::NearestNeighbor found = searched->tree->NearestPoint(vertices[r], Within(tolerance[r]));
		if (!found.IsValid() || !(found.dist * found.dist <= tolerance[r]))
			return;
		nearest.holder[r] = found.idxFace;
		nearest.gap[r] = found.dist;
	});
	if (!nearTree)
		return;
	ParallelForPool(pool, numVertices, [&](size_t v) {
		const TriangleBVH::NearestNeighbor found = nearTree->NearestPoint(input.vertices[v], reach);
		if (!found.IsValid())
			return;
		const Face& face = near.faces[found.idxFace];
		const float there = std::min({tolerance[face[0]], tolerance[face[1]], tolerance[face[2]]});
		if (!(found.dist * found.dist <= there))
			return;
		under[v] = nearId[found.idxFace];
		nearest.underGap[v] = found.dist;
		toleranceAt[v] = there;
	});
}

// A vertex of the mesh with a smaller bound than the reference has under it holds
// the reference to it: under that vertex, and wherever a face at the vertex is the
// nearest. What is further away than that is then beyond the tolerance.
void CallerReference::TakeSmallerBounds(Nearest& nearest)
{
	constexpr float kNone = std::numeric_limits<float>::max();
	std::vector<float> most(input.vertices.size(), kNone);
	bool any = false;
	for (VIndex v = 0; v < most.size(); ++v) {
		const float bound = input.CallerBound(v);
		if (under[v] == NO_ID || !(bound > 0) || !(bound < toleranceAt[v]))
			continue;
		most[v] = bound;
		any = true;
	}
	if (!any)
		return;
	for (size_t r = 0; r < tolerance.size(); ++r) {
		if (nearest.holder[r] == NO_ID)
			continue;
		const Face& face = input.faces[nearest.holder[r]];
		tolerance[r] = std::min({tolerance[r], most[face[0]], most[face[1]], most[face[2]]});
	}
	for (size_t v = 0; v < most.size(); ++v)
		if (most[v] != kNone)
			for (int c = 0; c < 3; ++c) {
				float& there = tolerance[faces[under[v]][c]];
				there = std::min(there, most[v]);
			}
	for (size_t r = 0; r < tolerance.size(); ++r)
		if (nearest.holder[r] != NO_ID && !(nearest.gap[r] * nearest.gap[r] <= tolerance[r]))
			nearest.holder[r] = NO_ID;
	for (size_t v = 0; v < most.size(); ++v) {
		if (under[v] == NO_ID)
			continue;
		const Face& face = faces[under[v]];
		toleranceAt[v] = std::min({tolerance[face[0]], tolerance[face[1]], tolerance[face[2]]});
		if (nearest.underGap[v] * nearest.underGap[v] <= toleranceAt[v])
			continue;
		under[v] = NO_ID;
		toleranceAt[v] = 0;
	}
}

void CallerReference::ListHeld(const Nearest& nearest)
{
	on.assign(input.vertices.size(), NO_ID);
	ownedHead.assign(input.faces.size(), NO_ID);
	ownedNext.assign(vertices.size(), NO_ID);
	faceError.assign(input.faces.size(), 0.f);
	const auto Count = [this](float distance, float toleranceSq) {
		if (toleranceSq > 0)
			maxRatio = std::max(maxRatio, distance * distance / toleranceSq);
	};
	for (uint32_t r = 0; r < vertices.size(); ++r) {
		const FIndex f = nearest.holder[r];
		if (f == NO_ID)
			continue;
		const Face& face = input.faces[f];
		int corner = 0;
		while (corner < 3 && !(input.vertices[face[corner]] == vertices[r] && on[face[corner]] == NO_ID))
			++corner;
		if (corner < 3) {
			on[face[corner]] = r;
			continue;
		}
		ownedNext[r] = ownedHead[f];
		ownedHead[f] = r;
		faceError[f] = std::max(faceError[f], nearest.gap[r]);
		Count(nearest.gap[r], tolerance[r]);
	}
	for (size_t v = 0; v < under.size(); ++v)
		if (under[v] != NO_ID)
			Count(nearest.underGap[v], toleranceAt[v]);
	for (size_t f = 0; f < faceError.size(); ++f)
		for (int c = 0; c < 3; ++c)
			faceError[f] = std::max(faceError[f], nearest.underGap[input.faces[f][c]]);
}

// The faces of the reference at a vertex the mesh holds or under a vertex of the
// mesh, and three rings more. Returns the index in the part of each vertex, NO_ID
// when cut.
std::vector<uint32_t> CallerReference::CutNear(DecimatorPart& part) const
{
	const size_t numRef = vertices.size();
	std::vector<uint8_t> near(numRef, 0), taken(faces.size(), 0);
	for (const uint32_t r : on)
		if (r != NO_ID)
			near[r] = 1;
	for (const uint32_t head : ownedHead)
		for (uint32_t r = head; r != NO_ID; r = ownedNext[r])
			near[r] = 1;
	for (const uint32_t f : under)
		if (f != NO_ID)
			near[faces[f][0]] = near[faces[f][1]] = near[faces[f][2]] = 1;
	for (int ring = 0; ring < 4; ++ring) {
		std::vector<uint8_t> next(near);
		for (size_t f = 0; f < faces.size(); ++f) {
			const Face& face = faces[f];
			if (taken[f] || !(near[face[0]] || near[face[1]] || near[face[2]]))
				continue;
			taken[f] = 1;
			next[face[0]] = next[face[1]] = next[face[2]] = 1;
		}
		near.swap(next);
	}
	std::vector<uint32_t> local(numRef, NO_ID);
	for (size_t f = 0; f < faces.size(); ++f) {
		if (!taken[f])
			continue;
		Face face = faces[f];
		for (int c = 0; c < 3; ++c) {
			uint32_t& index = local[face[c]];
			if (index == NO_ID) {
				index = static_cast<uint32_t>(part.refId.size());
				part.refId.push_back(face[c]);
			}
			face[c] = index;
		}
		part.refFaces.push_back(face);
	}
	part.refVertices = Gather(part.refId, vertices);
	part.refTolerance = Gather(part.refId, tolerance);
	return local;
}

void CallerReference::SetPart(DecimatorPart& part) const
{
	const std::vector<uint32_t> local = CutNear(part);
	const auto Local = [&local](uint32_t r) { return r == NO_ID ? r : local[r]; };
	part.record = DecimatorPart::Record::Vertices;
	part.tolerance = toleranceAt;
	part.faceError = faceError;
	part.frozen = frozen;
	part.maxRatio = maxRatio;
	part.refIndex.resize(on.size());
	std::transform(on.begin(), on.end(), part.refIndex.begin(), Local);
	part.ownedHead.resize(ownedHead.size());
	std::transform(ownedHead.begin(), ownedHead.end(), part.ownedHead.begin(), Local);
	part.ownedNext.assign(part.refVertices.size(), NO_ID);
	for (size_t r = 0; r < local.size(); ++r)
		if (local[r] != NO_ID)
			part.ownedNext[local[r]] = Local(ownedNext[r]);
}

} // namespace detail
} // namespace halfmesh
