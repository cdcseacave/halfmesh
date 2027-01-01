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

// see ReferenceSurface::shortest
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

// ReferenceSurface::across. Side c of a face runs from corner c to the next.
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

ReferenceEdges::ReferenceEdges(const Mesh& mesh, const std::vector<float>& tolerance, const FacesAtVertices& facesAt) :
    start(mesh.vertices.size() + 1, 0)
{
	const uint32_t numVertices = static_cast<uint32_t>(mesh.vertices.size());
	edges.reserve(mesh.faces.size() * 3 / 2 + mesh.faces.size() / 16);
	std::vector<uint32_t> found(numVertices, 0); // of the last edge to each vertex, its number and one
	for (uint32_t r = 0; r < numVertices; ++r) {
		const uint32_t first = Size();
		for (const uint32_t face : facesAt[r]) {
			const Face& corners = mesh.faces[face];
			const float toleranceSq = std::min({tolerance[corners[0]], tolerance[corners[1]], tolerance[corners[2]]});
			for (int c = 0; c < 3; ++c) {
				const uint32_t other = corners[c];
				if (other <= r)
					continue;
				if (found[other] <= first) {
					edges.push_back({{r, other}, {face, math::NO_ID}, {toleranceSq, std::numeric_limits<float>::infinity()}});
					found[other] = Size();
					++start[r + 1];
					++start[other + 1];
					continue;
				}
				Edge& edge = edges[found[other] - 1];
				if (edge.face[1] == math::NO_ID) {
					edge.face[1] = face;
					edge.faceToleranceSq[1] = toleranceSq;
					continue;
				}
				if (!(edge.face[1] & kMore)) {
					more.push_back({{edge.face[0], edge.faceToleranceSq[0]}, {edge.face[1], edge.faceToleranceSq[1]}});
					edge.face[1] = kMore | static_cast<uint32_t>(more.size() - 1);
				}
				more[edge.face[1] & ~kMore].push_back({face, toleranceSq});
			}
		}
	}
	std::partial_sum(start.begin(), start.end(), start.begin());
	spokes.resize(start[numVertices]);
	std::vector<uint32_t> next(start.begin(), start.end() - 1);
	for (uint32_t number = 0; number < edges.size(); ++number) {
		const auto [lower, upper] = edges[number].v;
		spokes[next[lower]++] = {number, upper};
		spokes[next[upper]++] = {number, lower};
	}
}

uint32_t ReferenceEdges::Find(uint32_t ra, uint32_t rb) const
{
	if (At(rb).size() < At(ra).size())
		std::swap(ra, rb);
	for (const Spoke& spoke : At(ra))
		if (spoke.other == rb)
			return spoke.edge;
	ASSERT(false);
	return math::NO_ID;
}

// (few queries for each face: the tree that is quick to build)
ReferenceSurface::ReferenceSurface(Mesh surface, const std::vector<float>& tolerance, const FacesAtVertices& facesAt, bool wholeFaces) :
    mesh(std::move(surface)), tolerance(tolerance), facesAt(facesAt), edges(mesh, tolerance, facesAt), tree(mesh, 4u, TriangleBVH::Split::Morton)
{
	MeasureScale(mesh, tolerance, shortest, reach, smallest);
	if (wholeFaces)
		FacesAcross(mesh, facesAt, across);
}

DistanceReference::DistanceReference(DecimatorPart& part) :
    isInput(part.reference == DecimatorPart::Reference::Input), surface(part.shared ? *part.shared : Own(part))
{
}

const ReferenceSurface& DistanceReference::Own(DecimatorPart& part)
{
	Mesh mesh;
	if (isInput) {
		mesh.vertices = part.vertices;
		mesh.faces = part.faces;
		part.refId = part.vertexId;
		part.refIndex.resize(part.vertices.size());
		std::iota(part.refIndex.begin(), part.refIndex.end(), 0u);
	} else {
		ASSERT(!part.refFaces.empty());
		mesh.vertices = std::move(part.refVertices);
		mesh.faces = std::move(part.refFaces);
	}
	ownFacesAt = FacesAtVertices(mesh.vertices.size(), mesh.faces);
	return own.emplace(std::move(mesh), part.refTolerance, ownFacesAt, part.options.wholeFaces);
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
