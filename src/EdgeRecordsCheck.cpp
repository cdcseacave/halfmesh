/*
* EdgeRecordsCheck.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Test builds only (see CMakeLists.txt): points sampled along every edge of the
// reference against the faces that have the edge on record.

#include "EdgeRecordsCheck.h"
#include "IndexUtils.h"

#include <halfmesh/Util/Geometry.h>

#include <algorithm>
#include <cmath>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

bool Within(std::span<const Vertex> vertices, const Face& face, const Vertex& point, float mostSq)
{
	return math::DistanceBetweenTriangleAndPointSquared<Type>(vertices[face[0]], vertices[face[1]], vertices[face[2]], point, nullptr) <= mostSq;
}

} // namespace

size_t EdgePointsAdrift(const EdgeRecords& records)
{
	constexpr int kPieces = 8;
	constexpr float kSlack = 1.001f;
	const size_t numRef = records.refVertices.size();
	const FacesAtVertices facesAt(records.vertices.size(), records.faces);
	// who holds each reference vertex: a face, or the faces at the vertex on it
	std::vector<FIndex> holder(numRef, NO_ID);
	std::vector<VIndex> sits(numRef, NO_ID);
	std::vector<std::pair<uint64_t, FIndex>> throughs; // by edge
	for (size_t f = 0; f < records.faces.size(); ++f) {
		if (!records.ownedHead.empty())
			for (uint32_t r = records.ownedHead[f]; r != NO_ID; r = records.ownedNext[r])
				holder[r] = static_cast<FIndex>(f);
		if (!records.throughHead.empty())
			for (uint32_t t = records.throughHead[f]; t != NO_ID; t = records.throughPool[t].next)
				throughs.emplace_back(EdgeKey(records.throughPool[t].ra, records.throughPool[t].rb), static_cast<FIndex>(f));
		for (int c = 0; c < 3; ++c)
			if (records.on[records.faces[f][c]] != NO_ID)
				sits[records.on[records.faces[f][c]]] = records.faces[f][c];
	}
	std::sort(throughs.begin(), throughs.end());
	std::vector<uint64_t> edges;
	for (const Face& face : records.refFaces)
		for (int c = 0; c < 3; ++c)
			edges.push_back(EdgeKey(face[c], face[(c + 1) % 3]));
	std::sort(edges.begin(), edges.end());
	edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

	const bool goesBeyond = !records.givenFaces.empty();
	size_t adrift = 0;
	std::vector<FIndex> cover;
	for (const uint64_t edge : edges) {
		const VIndex ends[2] = {static_cast<VIndex>(edge >> 32), static_cast<VIndex>(edge)};
		if (!(std::min(records.refTolerance[ends[0]], records.refTolerance[ends[1]]) > 0))
			continue;
		cover.clear();
		bool held = true;
		for (const VIndex end : ends) {
			held = held && (holder[end] != NO_ID || sits[end] != NO_ID);
			if (holder[end] != NO_ID)
				cover.push_back(holder[end]);
			if (sits[end] != NO_ID)
				cover.insert(cover.end(), facesAt.at.begin() + facesAt.start[sits[end]], facesAt.at.begin() + facesAt.start[sits[end] + 1]);
		}
		if (goesBeyond && !held)
			continue;
		for (auto at = std::lower_bound(throughs.begin(), throughs.end(), std::pair<uint64_t, FIndex>(edge, 0)); at != throughs.end() && at->first == edge; ++at)
			cover.push_back(at->second);
		const Vertex &a = records.refVertices[ends[0]], &b = records.refVertices[ends[1]];
		const float reachA = std::sqrt(records.refTolerance[ends[0]]), reachB = std::sqrt(records.refTolerance[ends[1]]);
		for (int i = 0; i <= kPieces; ++i) {
			const Vertex point = a + (b - a) * (Type(i) / kPieces);
			// (between the tolerances of its ends, as the distance to a face is between the two)
			const float reach = reachA + (reachB - reachA) * (float(i) / kPieces);
			const float mostSq = reach * reach * kSlack;
			const bool covered = std::any_of(cover.begin(), cover.end(), [&](FIndex f) { return Within(records.vertices, records.faces[f], point, mostSq); });
			if (covered)
				continue;
			adrift += !goesBeyond || std::any_of(records.givenFaces.begin(), records.givenFaces.end(), [&](const Face& face) { return Within(records.givenVertices, face, point, mostSq); });
		}
	}
	return adrift;
}

} // namespace detail
} // namespace halfmesh
