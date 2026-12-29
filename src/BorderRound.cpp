/*
* BorderRound.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The second round of a run in parts, in passes. The first takes the faces around
// the part borders: in one piece, or in chunks that follow the borders and run in
// parallel. Each pass that ran in chunks which share vertices is followed by one
// around those. Region, chunks and their order depend on the stage alone, so the
// result is the same for any thread count.

#include "BorderRound.h"
#include "IndexUtils.h"
#include "Morton.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

// rings of faces around a part border that the first pass may change
constexpr unsigned kBorderRings = 3;
// rings of faces around a vertex the chunks shared that a pass after may change:
// the faces of an edge at that vertex
constexpr unsigned kJointRings = 2;
// a chunk has this share of the faces of a part, and no fewer faces than this
constexpr unsigned kChunkShare = 12;
constexpr unsigned kMinChunkFaces = 1024;
// but after the first pass under the distance bound no fewer than this: a face
// there costs what many cost under the quadric bound
constexpr size_t kDistanceJointFaces = 256;
// Under the distance bound a connected region of twice as many faces is cut in
// pieces of about this many, for the other threads not to wait for it. In no more
// than this many passes after the first: what is left at the cuts is little.
constexpr size_t kMostIslandFaces = 2048;
constexpr unsigned kMostIslandCuts = 4;

// a face of the region with the name of what must stay in one chunk with it
typedef std::pair<uint64_t, FIndex> NamedFace;

class BorderRound
{
	public:
	BorderRound(const SimplifyInput& input, unsigned partFaces, StageRunner& runner, Stage& stage, SimplifyArraysResult& result) :
	    input(input), partFaces(partFaces), runner(runner), stage(stage), result(result) {}

	// how many faces the passes took
	size_t Run()
	{
		for (unsigned index = 0; HasSeeds() && RunPass(index); ++index)
			;
		return numRegionFaces;
	}

	private:
	bool HasSeeds() const { return std::find(stage.seed.begin(), stage.seed.end(), uint8_t(1)) != stage.seed.end(); }

	// true when another pass has to follow
	bool RunPass(unsigned index)
	{
		Pass pass;
		CutChunks(pass, FindRegion(pass, index == 0 ? kBorderRings : kJointRings), index);
#ifdef HALFMESH_TEST_HOOKS
		(index == 0 ? result.numChunks : result.numJointChunks) += static_cast<unsigned>(pass.chunks.size());
		result.numJointPasses += index > 0;
#endif
		runner.Run(pass);
		return pass.followed;
	}

	// The faces within a few rings of the seeds, and the outline of the region:
	// its vertices with a face outside.
	std::vector<FIndex> FindRegion(Pass& pass, unsigned numRings)
	{
		const size_t numFaces = stage.faces.size();
		pass.inRegion.assign(numFaces, 0);
		std::vector<uint8_t> reached(stage.seed);
		std::vector<FIndex> ring;
		for (unsigned r = 0; r < numRings; ++r) {
			ring.clear();
			for (size_t f = 0; f < numFaces; ++f) {
				const Face& face = stage.faces[f];
				if (!pass.inRegion[f] && (reached[face[0]] || reached[face[1]] || reached[face[2]]))
					ring.push_back(static_cast<FIndex>(f));
			}
			for (const FIndex f : ring) {
				pass.inRegion[f] = 1;
				for (int c = 0; c < 3; ++c)
					reached[stage.faces[f][c]] = 1;
			}
		}
		pass.outline = stage.frozen;
		pass.outline.resize(stage.vertices.size(), 0);
		std::vector<FIndex> region;
		for (size_t f = 0; f < numFaces; ++f) {
			if (pass.inRegion[f])
				region.push_back(static_cast<FIndex>(f));
			else
				for (int c = 0; c < 3; ++c)
					pass.outline[stage.faces[f][c]] = 1;
		}
		numRegionFaces += region.size();
		return region;
	}

	// Cut a region large enough in chunks, runs of whole bands or islands, and
	// freeze the vertices two chunks share.
	void CutChunks(Pass& pass, std::vector<FIndex> region, unsigned index)
	{
		const size_t chunkFaces = index > 0 && input.distance ? kDistanceJointFaces : std::max(partFaces / kChunkShare, kMinChunkFaces);
		pass.chunks.resize(1);
		if (region.size() < 2 * chunkFaces) {
			pass.chunks[0].part.faceId = std::move(region);
			return;
		}
		std::vector<NamedFace> named = index > 0 ? NameIslands(region, pass.outline) : NameBands(std::move(region));
		std::sort(named.begin(), named.end());
		const bool cut = index == 0 || (input.distance && index <= kMostIslandCuts && CutIslands(named));
		for (size_t i = 0; i < named.size(); ++i) {
			if (pass.chunks.back().part.faceId.size() >= chunkFaces && named[i].first != named[i - 1].first)
				pass.chunks.emplace_back();
			pass.chunks.back().part.faceId.push_back(named[i].second);
		}
		pass.followed = cut && pass.chunks.size() > 1;
		pass.joint.assign(stage.vertices.size(), 0);
		std::vector<uint32_t> chunkOf(stage.vertices.size(), NO_ID);
		for (size_t k = 0; k < pass.chunks.size(); ++k) {
			std::vector<uint32_t>& faces = pass.chunks[k].part.faceId;
			std::sort(faces.begin(), faces.end());
			for (const FIndex f : faces)
				for (int c = 0; c < 3; ++c) {
					const VIndex v = stage.faces[f][c];
					if (chunkOf[v] == NO_ID)
						chunkOf[v] = static_cast<uint32_t>(k);
					else if (chunkOf[v] != k && !pass.outline[v])
						pass.joint[v] = pass.outline[v] = 1;
				}
		}
	}

	// A cut along a border would freeze what this round is for, so the chunks of
	// the first pass follow the borders: the band along the border of two parts
	// is named by the pair. A seed takes the two lowest of its faces, and the
	// name spreads ring by ring from there.
	std::vector<NamedFace> NameBands(std::vector<FIndex> region) const
	{
		constexpr uint64_t unnamed = std::numeric_limits<uint64_t>::max();
		std::vector<uint64_t> name(stage.vertices.size(), unnamed);
		{
			std::vector<uint32_t> low(name.size(), NO_ID), high(name.size(), NO_ID);
			for (size_t f = 0; f < stage.faces.size(); ++f)
				for (int c = 0; c < 3; ++c) {
					const VIndex v = stage.faces[f][c];
					const uint32_t p = stage.faceGroup[f];
					if (!stage.seed[v] || p == low[v] || p == high[v])
						continue;
					if (p < low[v]) {
						high[v] = low[v];
						low[v] = p;
					} else if (p < high[v]) {
						high[v] = p;
					}
				}
			for (size_t v = 0; v < name.size(); ++v)
				if (high[v] != NO_ID)
					name[v] = EdgeKey(low[v], high[v]);
		}
		std::vector<NamedFace> named;
		named.reserve(region.size());
		for (size_t before = 0;; before = named.size()) {
			size_t left = 0;
			for (const FIndex f : region) {
				const Face& face = stage.faces[f];
				const uint64_t lowest = std::min({name[face[0]], name[face[1]], name[face[2]]});
				if (lowest != unnamed)
					named.emplace_back(lowest, f);
				else
					region[left++] = f;
			}
			region.resize(left);
			if (named.size() == before)
				break;
			for (size_t i = before; i < named.size(); ++i)
				for (int c = 0; c < 3; ++c) {
					uint64_t& at = name[stage.faces[named[i].second][c]];
					at = std::min(at, named[i].first);
				}
		}
		for (const FIndex f : region)
			named.emplace_back(unnamed, f);
		return named;
	}

	// Around the vertices that chunks shared the region is islands, which have no
	// free vertex in common; each is named by its first face.
	std::vector<NamedFace> NameIslands(const std::vector<FIndex>& region, const std::vector<uint8_t>& outline) const
	{
		std::vector<FIndex> island(stage.faces.size()), faceAt(stage.vertices.size(), NO_ID);
		std::iota(island.begin(), island.end(), FIndex(0));
		const auto Find = [&island](FIndex f) {
			while (island[f] != f)
				f = island[f] = island[island[f]];
			return f;
		};
		for (const FIndex f : region)
			for (int c = 0; c < 3; ++c) {
				const VIndex v = stage.faces[f][c];
				if (outline[v])
					continue;
				if (faceAt[v] == NO_ID) {
					faceAt[v] = f;
					continue;
				}
				const FIndex a = Find(f), b = Find(faceAt[v]);
				island[std::max(a, b)] = std::min(a, b);
			}
		std::vector<NamedFace> named;
		named.reserve(region.size());
		for (const FIndex f : region)
			named.emplace_back(Find(f), f);
		return named;
	}

	// Cuts the islands that are large in compact pieces, each with a name of its
	// own. `named` is sorted and stays so; false when none is that large.
	bool CutIslands(std::vector<NamedFace>& named) const
	{
		bool cut = false;
		std::vector<NamedFace> along; // one island, by the place of each face
		for (size_t begin = 0, end; begin < named.size(); begin = end) {
			for (end = begin + 1; end < named.size() && named[end].first == named[begin].first;)
				++end;
			const uint64_t island = named[begin].first << 32;
			const size_t numFaces = end - begin, numPieces = numFaces < 2 * kMostIslandFaces ? 1 : (numFaces + kMostIslandFaces - 1) / kMostIslandFaces;
			if (numPieces > 1) {
				cut = true;
				along.assign(named.begin() + begin, named.begin() + end);
				SortAlongCurve(along);
			}
			for (size_t i = 0; i < numFaces; ++i)
				named[begin + i] = {island | (i * numPieces / numFaces), numPieces > 1 ? along[i].second : named[begin + i].second};
		}
		return cut;
	}

	// faces along a Z curve through their centroids
	void SortAlongCurve(std::vector<NamedFace>& faces) const
	{
		constexpr unsigned kBits = 10; // per axis
		const auto Centroid = [this](FIndex f) {
			const Face& face = stage.faces[f];
			return Vertex((stage.vertices[face[0]] + stage.vertices[face[1]] + stage.vertices[face[2]]) / Type(3));
		};
		Eigen::AlignedBox<Type, 3> box;
		for (const NamedFace& face : faces)
			box.extend(Centroid(face.second));
		const Type scale = Type((1u << kBits) - 1) / std::max(box.sizes().maxCoeff(), std::numeric_limits<Type>::min());
		for (NamedFace& face : faces) {
			const Vertex at = (Centroid(face.second) - box.min()) * scale;
			face.first = 0;
			for (int axis = 0; axis < 3; ++axis)
				face.first |= SpreadBits(at[axis] >= 1 ? static_cast<uint32_t>(at[axis]) : 0u) << axis;
		}
		std::sort(faces.begin(), faces.end());
	}

	const SimplifyInput& input;
	const unsigned partFaces;
	StageRunner& runner;
	Stage& stage;
	SimplifyArraysResult& result;
	size_t numRegionFaces{0};
};

} // namespace

size_t DecimateBorders(const SimplifyInput& input, unsigned partFaces, StageRunner& runner, Stage& stage, SimplifyArraysResult& result)
{
	return BorderRound(input, partFaces, runner, stage, result).Run();
}

} // namespace detail
} // namespace halfmesh
