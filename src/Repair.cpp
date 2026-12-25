/*
* Repair.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// RepairArrays / Mesh::Repair: weld, drop degenerate and duplicate faces, split
// non-manifold vertices, drop unreferenced vertices. Array-native and order-stable:
// nothing is removed by swap-with-last, so what survives keeps its relative order
// and the output says where every element came from.

#include <halfmesh/Arrays.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Hash.h> // std::hash<std::tuple<...>>
#include <halfmesh/Util/Log.h>
#include <halfmesh/Util/Maths.h>
#include "FanSplit.h"
#include "ParallelFor.h"
#include "RepairShared.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <BS_thread_pool.hpp>

using namespace math;

namespace halfmesh {

namespace {

using Vertex = HalfMesh::Vertex;
using Face = HalfMesh::Face;
using VIndex = HalfMesh::VIndex;
using FIndex = HalfMesh::FIndex;
using Type = HalfMesh::Type;

// vertices are processed in blocks of this many, each block on one thread
constexpr size_t BLOCK = 4096;

// run fn(begin, end, block) over [0, n) cut into BLOCK-sized ranges
template <class Fn>
void ParallelBlocks(BS::light_thread_pool& pool, size_t n, Fn&& fn)
{
	const size_t numBlocks = (n + BLOCK - 1) / BLOCK;
	detail::ParallelForPool(pool, numBlocks, [&](size_t block) {
		fn(block * BLOCK, std::min(n, (block + 1) * BLOCK), block);
	});
}

// -0 and +0 are the same position: both key as +0
inline uint32_t PositionBits(float c)
{
	return c == 0.f ? 0u : std::bit_cast<uint32_t>(c);
}

enum FaceState : uint8_t {
	LIVE = 0,
	DEGENERATE = 1, // repeats a vertex index; never enters the corner table
	DUPLICATE = 2, // same three vertices as an earlier face
};

} // anonymous namespace

namespace detail {

VIndex ComputeWeldRepresentatives(std::span<const Vertex> vertices, Type epsilon, std::vector<VIndex>& representative)
{
	const VIndex n = static_cast<VIndex>(vertices.size());
	representative.resize(n);
	VIndex numWelded = 0;
	if (epsilon <= 0) {
		// open-addressing table of vertex indices keyed by the position's bits;
		// vertices enter in index order, so the first of a group represents it
		size_t capacity = 16;
		while (capacity < static_cast<size_t>(n) * 2)
			capacity <<= 1;
		const size_t mask = capacity - 1;
		std::vector<VIndex> table(capacity, NO_ID);
		for (VIndex i = 0; i < n; ++i) {
			const Vertex& v = vertices[i];
			const uint32_t x = PositionBits(v.x()), y = PositionBits(v.y()), z = PositionBits(v.z());
			uint64_t h = (static_cast<uint64_t>(x) << 32 | y) * 0x9E3779B97F4A7C15ull;
			h = (h ^ (h >> 29) ^ z) * 0xBF58476D1CE4E5B9ull;
			h ^= h >> 32;
			for (size_t slot = h & mask;; slot = (slot + 1) & mask) {
				const VIndex other = table[slot];
				if (other == NO_ID) {
					table[slot] = i;
					representative[i] = i;
					break;
				}
				const Vertex& w = vertices[other];
				if (PositionBits(w.x()) == x && PositionBits(w.y()) == y && PositionBits(w.z()) == z) {
					representative[i] = other;
					++numWelded;
					break;
				}
			}
		}
		return numWelded;
	}
	// epsilon > 0: snap to an epsilon-sized grid, but (1) compute the cell index in
	// DOUBLE -- v.x()*inv done in float loses a whole cell once |coord/eps| > 2^23
	// (ulp exceeds the grid step), so large-coordinate models bucket distant
	// vertices together -- and (2) probe the +/-1 neighbor cells with an exact
	// squared-distance test, making the tolerance a true radius: near pairs that
	// straddle a cell boundary still weld, and far pairs at large coordinates that
	// happen to share a coarse key do NOT.
	const double epsD = static_cast<double>(epsilon);
	const double epsSq = epsD * epsD;
	constexpr double maxCell = 4e18; // well inside int64_t / 2 so cx +/- 1 never overflows
	using Cell = std::tuple<int64_t, int64_t, int64_t>;
	std::unordered_map<Cell, std::vector<VIndex>> seen; // cell -> representatives
	seen.reserve(static_cast<std::size_t>(n) * 2);
	std::unordered_map<std::tuple<uint32_t, uint32_t, uint32_t>, VIndex> exactFallback;
	for (VIndex i = 0; i < n; ++i) {
		const Vertex& v = vertices[i];
		const double sx = static_cast<double>(v.x()) / epsD;
		const double sy = static_cast<double>(v.y()) / epsD;
		const double sz = static_cast<double>(v.z()) / epsD;
		if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz) || std::abs(sx) > maxCell || std::abs(sy) > maxCell || std::abs(sz) > maxCell) {
			// Past 2^53 in coord/eps, 1 float ULP >> eps so only exact duplicates can match.
			const std::tuple<uint32_t, uint32_t, uint32_t> key{PositionBits(v.x()), PositionBits(v.y()), PositionBits(v.z())};
			const auto [it, inserted] = exactFallback.emplace(key, i);
			representative[i] = it->second;
			numWelded += inserted ? 0 : 1;
			continue;
		}
		const int64_t cx = static_cast<int64_t>(std::llround(sx));
		const int64_t cy = static_cast<int64_t>(std::llround(sy));
		const int64_t cz = static_cast<int64_t>(std::llround(sz));
		VIndex match = NO_ID;
		// probe the 3x3x3 neighborhood in a fixed order (determinism); the first
		// existing representative within epsilon wins.
		for (int64_t dz = -1; dz <= 1 && match == NO_ID; ++dz)
			for (int64_t dy = -1; dy <= 1 && match == NO_ID; ++dy)
				for (int64_t dx = -1; dx <= 1 && match == NO_ID; ++dx) {
					const auto it = seen.find(Cell{cx + dx, cy + dy, cz + dz});
					if (it == seen.end())
						continue;
					for (VIndex u : it->second) {
						const Vertex& w = vertices[u];
						const double ddx = static_cast<double>(v.x()) - static_cast<double>(w.x());
						const double ddy = static_cast<double>(v.y()) - static_cast<double>(w.y());
						const double ddz = static_cast<double>(v.z()) - static_cast<double>(w.z());
						if (ddx * ddx + ddy * ddy + ddz * ddz <= epsSq) {
							match = u;
							break;
						}
					}
				}
		if (match == NO_ID) {
			representative[i] = i;
			seen[Cell{cx, cy, cz}].push_back(i);
		} else {
			representative[i] = match;
			++numWelded;
		}
	}
	return numWelded;
}

} // namespace detail

RepairResult RepairArrays(std::span<const Vertex> inVertices, std::span<const Face> inFaces, const RepairParams& params)
{
	RepairResult result;
	RepairStats& stats = result.stats;
	const size_t numVertices = inVertices.size(), numFaces = inFaces.size();
	// a corner is addressed as face * 3 + slot
	ASSERT(numFaces < NO_ID / 3 && numVertices < NO_ID);
	BS::light_thread_pool pool(params.threads);

	// 1. weld: representative[v] is the first vertex at v's position
	std::vector<VIndex> representative;
	if (params.weldVertices && numVertices > 0) {
		if (!std::isfinite(params.weldEpsilon))
			REPORT_WARNING("Repair: non-finite weldEpsilon; vertices not welded");
		else
			stats.welded = detail::ComputeWeldRepresentatives(inVertices, params.weldEpsilon, representative);
		if (stats.welded == 0)
			representative = std::vector<VIndex>();
	}

	// faces in welded indices; split corners are patched in place further down
	std::vector<Face> faces(inFaces.begin(), inFaces.end());
	std::vector<uint8_t> faceState(numFaces, LIVE);
	ParallelBlocks(pool, numFaces, [&](size_t begin, size_t end, size_t) {
		for (size_t f = begin; f < end; ++f) {
			Face& face = faces[f];
			ASSERT(face[0] < numVertices && face[1] < numVertices && face[2] < numVertices);
			if (!representative.empty())
				for (int k = 0; k < 3; ++k)
					face[k] = representative[face[k]];
			if (face[0] == face[1] || face[0] == face[2] || face[1] == face[2])
				faceState[f] = DEGENERATE;
		}
	});

	// 2. corner table: the corners of every vertex, in face order
	std::vector<uint32_t> cornerStart(numVertices + 1, 0);
	for (size_t f = 0; f < numFaces; ++f) {
		if (faceState[f] == DEGENERATE) {
			++stats.degenerateFaces;
			continue;
		}
		for (int k = 0; k < 3; ++k)
			++cornerStart[faces[f][k] + 1];
	}
	for (size_t v = 0; v < numVertices; ++v)
		cornerStart[v + 1] += cornerStart[v];
	std::vector<uint32_t> corners(cornerStart[numVertices]);
	{
		std::vector<uint32_t> cursor(cornerStart.begin(), cornerStart.end() - 1);
		for (size_t f = 0; f < numFaces; ++f) {
			if (faceState[f] == DEGENERATE)
				continue;
			for (int k = 0; k < 3; ++k)
				corners[cursor[faces[f][k]]++] = static_cast<uint32_t>(f * 3 + k);
		}
	}
	if (!params.dropDegenerateFaces)
		stats.degenerateFaces = 0;

	// 3. duplicate faces: every face is examined at its smallest vertex, where all
	// faces over the same three vertices meet, so each face is written by one thread
	if (params.dropDuplicateFaces) {
		std::vector<FIndex> duplicatesPerBlock((numVertices + BLOCK - 1) / BLOCK, 0);
		ParallelBlocks(pool, numVertices, [&](size_t begin, size_t end, size_t block) {
			struct Candidate
			{
				VIndex a, b;
				FIndex face;
			};
			std::vector<Candidate> candidates;
			FIndex numDuplicates = 0;
			for (size_t v = begin; v < end; ++v) {
				if (cornerStart[v + 1] - cornerStart[v] < 2)
					continue;
				candidates.clear();
				for (uint32_t c = cornerStart[v]; c < cornerStart[v + 1]; ++c) {
					const FIndex f = corners[c] / 3;
					const int k = static_cast<int>(corners[c] % 3);
					const VIndex a = faces[f][(k + 1) % 3], b = faces[f][(k + 2) % 3];
					if (v < a && v < b)
						candidates.push_back({std::min(a, b), std::max(a, b), f});
				}
				if (candidates.size() < 2)
					continue;
				std::sort(candidates.begin(), candidates.end(), [](const Candidate& l, const Candidate& r) {
					return l.a != r.a ? l.a < r.a : l.b != r.b ? l.b < r.b
					                                           : l.face < r.face;
				});
				for (size_t i = 1; i < candidates.size(); ++i)
					if (candidates[i].a == candidates[i - 1].a && candidates[i].b == candidates[i - 1].b) {
						faceState[candidates[i].face] = DUPLICATE;
						++numDuplicates;
					}
			}
			duplicatesPerBlock[block] = numDuplicates;
		});
		for (FIndex count : duplicatesPerBlock)
			stats.duplicateFaces += count;
	}

	// 4. whether any live face references each vertex, and which vertices need a
	// split: found in parallel on the faces as they are, split one after the other
	// in index order (see FanSplit.h for why the order matters)
	const size_t numBlocks = (numVertices + BLOCK - 1) / BLOCK;
	std::vector<std::vector<VIndex>> candidatesPerBlock(numBlocks);
	std::vector<uint8_t> referenced(numVertices, 0);
	const auto gatherRing = [&](size_t v, std::vector<detail::FanCorner>& ring, std::vector<uint32_t>& ringCorners) {
		ring.clear();
		ringCorners.clear();
		for (uint32_t c = cornerStart[v]; c < cornerStart[v + 1]; ++c) {
			const FIndex f = corners[c] / 3;
			if (faceState[f] != LIVE)
				continue;
			const int k = static_cast<int>(corners[c] % 3);
			ring.push_back({faces[f][(k + 1) % 3], faces[f][(k + 2) % 3]});
			ringCorners.push_back(corners[c]);
		}
	};
	ParallelBlocks(pool, numVertices, [&](size_t begin, size_t end, size_t block) {
		detail::FanSplitter splitter;
		std::vector<detail::FanCorner> ring;
		std::vector<uint32_t> ringCorners, fan;
		for (size_t v = begin; v < end; ++v) {
			gatherRing(v, ring, ringCorners);
			if (ring.empty())
				continue;
			referenced[v] = 1;
			if (!params.splitNonManifold || ring.size() == 1)
				continue;
			fan.resize(ring.size());
			bool irregular;
			if (splitter.Label(ring, fan.data(), &irregular) > 1 || irregular)
				candidatesPerBlock[block].push_back(static_cast<VIndex>(v));
		}
	});
	std::vector<VIndex> copySource;
	{
		detail::FanSplitter splitter;
		std::vector<detail::FanCorner> ring;
		std::vector<uint32_t> ringCorners, fan;
		for (const std::vector<VIndex>& block : candidatesPerBlock)
			for (const VIndex v : block) {
				gatherRing(v, ring, ringCorners);
				fan.resize(ring.size());
				const unsigned numFans = splitter.Label(ring, fan.data());
				if (numFans == 1)
					continue;
				const VIndex base = static_cast<VIndex>(numVertices + copySource.size());
				copySource.insert(copySource.end(), numFans - 1, v);
				for (size_t i = 0; i < ring.size(); ++i)
					if (fan[i] != 0)
						faces[ringCorners[i] / 3][ringCorners[i] % 3] = base + fan[i] - 1;
			}
	}
	const VIndex numCopies = static_cast<VIndex>(copySource.size());
	stats.split = numCopies;

	// 5. which input vertices stay; a degenerate face that is kept keeps its vertices
	if (!params.dropDegenerateFaces)
		for (size_t f = 0; f < numFaces; ++f)
			if (faceState[f] == DEGENERATE)
				for (int k = 0; k < 3; ++k)
					referenced[faces[f][k]] = 1;
	std::vector<VIndex> newIndex(numVertices);
	VIndex numKept = 0;
	for (size_t v = 0; v < numVertices; ++v) {
		const bool welded = !representative.empty() && representative[v] != v;
		const bool keep = !welded && (referenced[v] != 0 || !params.dropUnreferencedVertices);
		newIndex[v] = keep ? numKept++ : NO_ID;
		if (!welded && !keep)
			++stats.unreferenced;
	}

	const FIndex numDropped = stats.degenerateFaces + stats.duplicateFaces;
	if (stats.welded == 0 && numDropped == 0 && numCopies == 0 && numKept == numVertices) {
		result.unchanged = true;
		return result;
	}

	// 6. outputs
	result.vertices.resize(numKept + numCopies);
	result.vertexOrigins.resize(numKept + numCopies);
	ParallelBlocks(pool, numVertices, [&](size_t begin, size_t end, size_t) {
		for (size_t v = begin; v < end; ++v)
			if (newIndex[v] != NO_ID) {
				result.vertices[newIndex[v]] = inVertices[v];
				result.vertexOrigins[newIndex[v]] = static_cast<VIndex>(v);
			}
	});
	for (VIndex copy = 0; copy < numCopies; ++copy) {
		result.vertices[numKept + copy] = inVertices[copySource[copy]];
		result.vertexOrigins[numKept + copy] = copySource[copy];
	}
	result.faceOrigins.reserve(numFaces - numDropped);
	for (size_t f = 0; f < numFaces; ++f)
		if (faceState[f] == LIVE || (faceState[f] == DEGENERATE && !params.dropDegenerateFaces))
			result.faceOrigins.push_back(static_cast<FIndex>(f));
	result.faces.resize(result.faceOrigins.size());
	ParallelBlocks(pool, result.faces.size(), [&](size_t begin, size_t end, size_t) {
		for (size_t i = begin; i < end; ++i) {
			const Face& face = faces[result.faceOrigins[i]];
			for (int k = 0; k < 3; ++k)
				result.faces[i][k] = face[k] < numVertices ? newIndex[face[k]] : numKept + (face[k] - static_cast<VIndex>(numVertices));
		}
	});

	// 7. optional displacement of every split vertex and its copies toward the
	// mean of its own neighbors, all measured before anything moves
	if (params.displace > 0 && numCopies > 0) {
		std::vector<uint8_t> moves(result.vertices.size(), 0);
		for (VIndex copy = 0; copy < numCopies; ++copy) {
			moves[numKept + copy] = 1;
			moves[newIndex[copySource[copy]]] = 1;
		}
		std::vector<std::pair<VIndex, VIndex>> neighbors; // (moving vertex, neighbor)
		for (const Face& face : result.faces)
			for (int k = 0; k < 3; ++k)
				if (moves[face[k]]) {
					neighbors.emplace_back(face[k], face[(k + 1) % 3]);
					neighbors.emplace_back(face[k], face[(k + 2) % 3]);
				}
		std::sort(neighbors.begin(), neighbors.end());
		neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
		std::vector<std::pair<VIndex, Vertex>> moved;
		for (size_t begin = 0; begin < neighbors.size();) {
			size_t end = begin;
			Eigen::Vector3d sum = Eigen::Vector3d::Zero();
			for (; end < neighbors.size() && neighbors[end].first == neighbors[begin].first; ++end)
				sum += result.vertices[neighbors[end].second].cast<double>();
			const VIndex v = neighbors[begin].first;
			const Vertex mean = (sum / static_cast<double>(end - begin)).cast<Type>();
			moved.emplace_back(v, result.vertices[v] + (mean - result.vertices[v]) * params.displace);
			begin = end;
		}
		for (const auto& [v, position] : moved)
			result.vertices[v] = position;
	}
	return result;
}

unsigned Mesh::Repair(const RepairParams& params, RepairStats* stats)
{
	return RepairImpl(params, stats, nullptr);
}

unsigned Mesh::RepairImpl(const RepairParams& params, RepairStats* stats, std::vector<VIndex>* vertexSources)
{
	if (vertexSources)
		vertexSources->clear();
	if (stats)
		*stats = RepairStats();
	SyncFaces();
	if (vertices.empty())
		return 0;
	TIMER_START("Repair");
	const TexLayout tex = ClassifyTexLayout();
	RepairResult result = RepairArrays(vertices, faces, params);
	if (stats)
		*stats = result.stats;
	if (result.unchanged)
		return 0;
	const auto gather = [](auto& values, const std::vector<uint32_t>& origins, size_t stride = 1) {
		std::remove_reference_t<decltype(values)> gathered;
		gathered.reserve(origins.size() * stride);
		for (uint32_t origin : origins)
			for (size_t i = 0; i < stride; ++i)
				gathered.push_back(values[origin * stride + i]);
		values.swap(gathered);
	};
	if (!vertexColors.empty())
		gather(vertexColors, result.vertexOrigins);
	if (!vertexNormals.empty())
		gather(vertexNormals, result.vertexOrigins);
	if (!vertexOrigins.empty())
		gather(vertexOrigins, result.vertexOrigins);
	if (!faceOrigins.empty())
		gather(faceOrigins, result.faceOrigins);
	if (!faceNormals.empty())
		gather(faceNormals, result.faceOrigins);
	if (tex.uvs == TexKeying::Face)
		gather(faceTexcoords, result.faceOrigins, 3);
	else if (tex.uvs == TexKeying::Vertex)
		gather(faceTexcoords, result.vertexOrigins);
	if (tex.blobs == TexKeying::Face)
		gather(faceTexblobs, result.faceOrigins);
	else if (tex.blobs == TexKeying::Vertex)
		gather(faceTexblobs, result.vertexOrigins);
	// moved vertices make both the face cache and the authored normals stale
	if (params.displace > 0 && result.stats.split > 0) {
		faceNormals.clear();
		InvalidateVertexNormals();
	}
	vertices = std::move(result.vertices);
	faces = std::move(result.faces);
	if (vertexSources)
		*vertexSources = std::move(result.vertexOrigins);
	vertexFaces = std::vector<VertexFaces>();
	halfMesh.Clear();
	REPORT_STATUS_NOW("Repaired: {} welded, {} degenerate and {} duplicate faces dropped, {} vertices split, {} unreferenced dropped ({})",
	                  result.stats.welded, result.stats.degenerateFaces, result.stats.duplicateFaces, result.stats.split, result.stats.unreferenced, TIMER_STR());
	return result.stats.split;
}

} // namespace halfmesh
