/*
* DistanceReference.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// See DistanceReference.h.

#include "DistanceReference.h"

#include "Decimator.h"

#include <cmath>
#include <limits>
#include <numeric>

namespace halfmesh {
namespace detail {

namespace {

typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::Face Face;

// a piece of a new edge is not cut below this share of the mean edge length of
// the reference
constexpr float kShortestShare = 1.f / 32;

// few queries for each face of the reference: the tree that is quick to build
void BuildTree(const Mesh& mesh, std::optional<TriangleBVH>& tree) { tree.emplace(mesh, 4u, TriangleBVH::Split::Morton); }

// see DistanceReference::shortest
void MeasureScale(const Mesh& mesh, const std::vector<float>& tolerances, float& shortest, float& reach, float& smallest)
{
	double edges = 0;
	for (const Face& face : mesh.faces)
		for (int c = 0; c < 3; ++c)
			edges += (mesh.vertices[face[c]] - mesh.vertices[face[(c + 1) % 3]]).norm();
	shortest = mesh.faces.empty() ? 0.f : static_cast<float>(edges / (3 * mesh.faces.size())) * kShortestShare;
	float largest = 0;
	smallest = std::numeric_limits<float>::max();
	for (const float tolerance : tolerances) {
		largest = std::max(largest, tolerance);
		if (tolerance > 0)
			smallest = std::min(smallest, tolerance);
	}
	reach = std::sqrt(largest) * 1.001f + std::numeric_limits<float>::min();
}

// SharedReference::across. Side c of a face runs from corner c to the next.
void FacesAcross(const Mesh& mesh, const FacesAtVertices& facesAt, std::vector<uint32_t>& across)
{
	across.assign(mesh.faces.size() * 3, math::NO_ID);
	for (size_t f = 0; f < mesh.faces.size(); ++f)
		for (int c = 0; c < 3; ++c) {
			if (across[3 * f + c] != math::NO_ID)
				continue;
			const uint32_t a = mesh.faces[f][c], b = mesh.faces[f][(c + 1) % 3];
			unsigned same = 0, opposite = 0;
			size_t other = 0;
			for (const uint32_t beside : facesAt[a]) {
				const Face& corners = mesh.faces[beside];
				for (int k = 0; k < 3; ++k) {
					same += corners[k] == a && corners[(k + 1) % 3] == b;
					if (corners[k] == b && corners[(k + 1) % 3] == a) {
						++opposite;
						other = 3 * size_t(beside) + k;
					}
				}
			}
			if (same == 1 && opposite == 1) {
				across[3 * f + c] = static_cast<uint32_t>(other / 3);
				across[other] = static_cast<uint32_t>(f);
			}
		}
}

} // namespace

void PrepareSharedReference(SharedReference& shared)
{
	BuildTree(shared.mesh, shared.tree);
	MeasureScale(shared.mesh, *shared.tolerance, shared.shortest, shared.reach, shared.smallest);
	if (shared.wholeFaces)
		FacesAcross(shared.mesh, *shared.facesAt, shared.across);
}

DistanceReference::DistanceReference(DecimatorPart& part) :
    mesh(part.shared ? part.shared->mesh : ownMesh), tolerance(part.shared ? *part.shared->tolerance : part.refTolerance), facesAt(part.shared ? *part.shared->facesAt : ownFacesAt), across(part.shared ? part.shared->across : ownAcross)
{
	if (part.shared) {
		tree = &*part.shared->tree;
		shortest = part.shared->shortest;
		reach = part.shared->reach;
		smallest = part.shared->smallest;
		return;
	}
	isInput = part.refVertices.empty();
	if (isInput) {
		ownMesh.vertices = part.vertices;
		ownMesh.faces = part.faces;
		part.refId = part.vertexId;
		part.refIndex.resize(part.vertices.size());
		std::iota(part.refIndex.begin(), part.refIndex.end(), 0u);
	} else {
		ownMesh.vertices = std::move(part.refVertices);
		ownMesh.faces = std::move(part.refFaces);
	}
	BuildTree(ownMesh, ownTree);
	tree = &*ownTree;
	MeasureScale(ownMesh, tolerance, shortest, reach, smallest);
	ownFacesAt = FacesAtVertices(ownMesh.vertices.size(), ownMesh.faces);
	if (part.options.wholeFaces)
		FacesAcross(ownMesh, ownFacesAt, ownAcross);
}

uint32_t DistanceReference::Opposite(uint32_t face, int c) const
{
	const uint32_t head = mesh.faces[face][c], tail = mesh.faces[face][(c + 1) % 3];
	for (const uint32_t beside : facesAt[head]) {
		const Face& other = mesh.faces[beside];
		if ((other[0] == tail && other[1] == head) || (other[1] == tail && other[2] == head) || (other[2] == tail && other[0] == head))
			return beside;
	}
	return math::NO_ID;
}

bool DistanceReference::OnOpenEdge(uint32_t r) const
{
	around.clear();
	for (const uint32_t beside : facesAt[r])
		for (int c = 0; c < 3; ++c)
			if (mesh.faces[beside][c] != r)
				around.push_back(mesh.faces[beside][c]);
	std::sort(around.begin(), around.end());
	for (size_t i = 0; i < around.size(); ++i)
		if ((i == 0 || around[i - 1] != around[i]) && (i + 1 == around.size() || around[i + 1] != around[i]))
			return true;
	return false;
}

bool DistanceReference::GoesOnUnder(const Vertex& q, uint32_t face) const
{
	const Face& corners = mesh.faces[face];
	const Vertex normal = Normal(face);
	for (int c = 0; c < 3; ++c) {
		const uint32_t from = corners[c], to = corners[(c + 1) % 3];
		if (!((mesh.vertices[to] - mesh.vertices[from]).cross(q - mesh.vertices[from]).dot(normal) > 0) && (OnOpenEdge(from) || OnOpenEdge(to)))
			return false;
	}
	return true;
}

} // namespace detail
} // namespace halfmesh
