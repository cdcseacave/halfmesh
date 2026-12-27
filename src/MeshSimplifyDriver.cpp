/*
* MeshSimplifyDriver.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Bounded decimation over arrays: one Decimator kernel on the whole mesh, or,
// for a bound-only run on a large mesh, one kernel per spatial part in parallel
// followed by a second round across the part borders.

#include <halfmesh/Arrays.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/TriangleBVH.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Geometry.h>
#include <halfmesh/Util/Log.h>
#include <halfmesh/Util/Maths.h>
#include "Decimator.h"
#include "FanSplit.h"
#include "ParallelFor.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <unordered_map>

#include <BS_thread_pool.hpp>

namespace halfmesh {
namespace {

using detail::DecimatorPart;
using detail::ParallelForEach;
using detail::ParallelForPool;
using math::NO_ID;
typedef HalfMesh::Type Type;
typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::Face Face;
typedef HalfMesh::VIndex VIndex;
typedef HalfMesh::FIndex FIndex;
typedef DecimatorPart::Quadric Quadric;

// faces per part of a partitioned run: small enough that one part's working
// set stays in the cache, which is where most of the speed comes from
constexpr unsigned kDefaultPartFaces = 48 * 1024;
// under the distance bound a part also holds its reference and the search
// structure over it, and its collapses differ more in what they cost: smaller
// parts fit the cache again and even out the threads
constexpr unsigned kDistancePartFaces = 24 * 1024;
// a mesh below this many parts is decimated whole
constexpr unsigned kMinParts = 3;
// cells per axis of the grid the partition is cut from, as a bit count
constexpr unsigned kCellBits = 7;
// rings of faces around a first-round border that the second round may change
constexpr unsigned kBorderRings = 3;
// the second round runs in chunks of this share of a part, and of no fewer
// faces than this
constexpr unsigned kChunkShare = 12;
constexpr unsigned kMinChunkFaces = 1024;
// rings of faces around a vertex the chunks shared that the last pass may
// change: the faces of an edge at that vertex
constexpr unsigned kJointRings = 2;
// under the distance bound the islands of the last pass run in chunks of no
// fewer faces than this: a face there costs what many cost under the quadric
constexpr size_t kDistanceJointFaces = 256;
// The share of each squared tolerance the first phase of a distance-bounded
// part is decimated to under the quadric bound, a power of two for a bound to
// scale there and back unchanged, and how often that phase is run before the
// part is decimated in one. A collapse of that phase beyond `kFirstFree` of
// its bound is where the surface strays: it is held to `kFirstStep` of the
// phase's tolerances a step, which the collapses within go without.
constexpr float kFirstShare = 0.125f;
constexpr float kFirstFree = 0.5f;
constexpr float kFirstStep = std::numbers::sqrt2_v<float>;
constexpr unsigned kMostAttempts = 5;
// Under the distance bound, where the first round left no more than one face
// in this many, a face stands for much of the input and a pass costs by its
// reference: the passes after the first are then run against the working
// input whole, in place of a reference gathered for each chunk, and the
// vertices the chunks shared get a pass in chunks of their own before the
// last. For an input of no more vertices than this, and in a pass of no more
// chunks than leaves this many entries between them: a chunk keeps a few per
// vertex of its reference.
constexpr size_t kSharedShare = 8;
constexpr size_t kSharedVertices = size_t(1) << 19;
constexpr size_t kSharedEntries = size_t(16) << 20;
constexpr VIndex kBorder = NO_ID - 1;

double Seconds(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

// The index a chunk gives each vertex it takes from the stage: open addressing.
class IndexMap
{
	public:
	explicit IndexMap(size_t expected)
	{
		size_t size = 64;
		while (size < 2 * expected)
			size *= 2;
		keys.assign(size, NO_ID);
		values.resize(size);
	}
	// The index of `key`, which is `fresh` when the key is new. The reference
	// holds until the next call.
	VIndex& Emplace(VIndex key, VIndex fresh, bool* added = nullptr)
	{
		if (2 * (count + 1) > keys.size())
			Grow();
		const size_t place = Place(key);
		const bool isNew = keys[place] == NO_ID;
		if (isNew) {
			keys[place] = key;
			values[place] = fresh;
			++count;
		}
		if (added)
			*added = isNew;
		return values[place];
	}

	private:
	size_t Place(VIndex key) const
	{
		const size_t mask = keys.size() - 1;
		size_t place = (key * 0x9E3779B1u) & mask;
		while (keys[place] != NO_ID && keys[place] != key)
			place = (place + 1) & mask;
		return place;
	}
	void Grow()
	{
		IndexMap larger(keys.size());
		for (size_t i = 0; i < keys.size(); ++i)
			if (keys[i] != NO_ID)
				larger.Emplace(keys[i], values[i]);
		*this = std::move(larger);
	}
	std::vector<VIndex> keys, values;
	size_t count{0};
};

// The vertices or the faces of the input that a chunk has in its reference, a
// bit each: a face on a flat place stands for so much of the input that a map
// with an entry each leaves the cache. The bits are in blocks that are there
// once something in them is: a chunk is not to pay for the input elsewhere.
class IndexSet
{
	public:
	explicit IndexSet(size_t universe) :
	    blockOf((universe + kBlockIds - 1) / kBlockIds, NO_ID) {}
	// whether it is new
	bool Add(uint32_t id)
	{
		uint32_t& block = blockOf[id / kBlockIds];
		if (block == NO_ID) {
			block = static_cast<uint32_t>(blocks.size());
			blocks.emplace_back();
		}
		uint64_t& word = blocks[block].words[id % kBlockIds / 64];
		const uint64_t bit = uint64_t(1) << (id % 64);
		const bool isNew = !(word & bit);
		word |= bit;
		return isNew;
	}
	// in ascending order
	template <class Fn>
	void ForEach(Fn&& fn) const
	{
		for (size_t b = 0; b < blockOf.size(); ++b) {
			if (blockOf[b] == NO_ID)
				continue;
			const Block& block = blocks[blockOf[b]];
			for (uint32_t w = 0; w < kBlockWords; ++w)
				for (uint64_t word = block.words[w]; word != 0; word &= word - 1)
					fn(static_cast<uint32_t>(b * kBlockIds + w * 64 + std::countr_zero(word)));
		}
	}
	// Once all are in: how many there are, and a place for each, Rank(), which
	// follows the blocks as they came and not the ids.
	size_t Count()
	{
		uint32_t count = 0;
		for (Block& block : blocks)
			for (uint32_t w = 0; w < kBlockWords; ++w) {
				block.before[w] = count;
				count += std::popcount(block.words[w]);
			}
		return count;
	}
	uint32_t Rank(uint32_t id) const
	{
		ASSERT(blockOf[id / kBlockIds] != NO_ID);
		const Block& block = blocks[blockOf[id / kBlockIds]];
		const uint32_t w = id % kBlockIds / 64;
		const uint64_t bit = uint64_t(1) << (id % 64);
		ASSERT(block.words[w] & bit);
		return block.before[w] + std::popcount(block.words[w] & (bit - 1));
	}

	private:
	static constexpr uint32_t kBlockIds = 4096, kBlockWords = kBlockIds / 64;
	struct Block
	{
		std::array<uint64_t, kBlockWords> words{};
		std::array<uint32_t, kBlockWords> before{};
	};
	std::vector<uint32_t> blockOf;
	std::vector<Block> blocks;
};

// Spread the low kCellBits bits of x so that two zero bits follow each.
uint32_t SpreadBits(uint32_t x)
{
	uint32_t code = 0;
	for (unsigned bit = 0; bit < kCellBits; ++bit)
		code |= ((x >> bit) & 1u) << (3 * bit);
	return code;
}

// Give each fan of faces around a vertex its own copy of the vertex, the per-
// vertex rows included. A piece cut from a manifold mesh can pinch only at the
// vertices of its outline. With `cut` the copies are frozen and named in
// `copyOf`, so they neither move apart nor come to share a neighbor.
// `outlineOnly`: only the frozen vertices are looked at, which is all of the
// above for a cut piece and costs a pass over its faces; the copies come out
// as the repair of the whole piece numbers them.
void SplitPinchedVertices(DecimatorPart& part, bool cut, bool outlineOnly = false)
{
	const size_t numBefore = part.vertices.size();
	// the vertex each one is a copy of, itself for one that was there
	std::vector<VIndex> origins;
	if (outlineOnly) {
		// the corners at each frozen vertex, in face order
		std::vector<std::pair<VIndex, uint32_t>> at;
		for (size_t f = 0; f < part.faces.size(); ++f)
			for (int k = 0; k < 3; ++k)
				if (part.frozen[part.faces[f][k]])
					at.emplace_back(part.faces[f][k], static_cast<uint32_t>(f * 3 + k));
		std::sort(at.begin(), at.end());
		detail::FanSplitter splitter;
		std::vector<detail::FanCorner> ring;
		std::vector<uint32_t> fan;
		std::vector<VIndex> copySource;
		for (size_t begin = 0; begin < at.size();) {
			size_t end = begin + 1;
			while (end < at.size() && at[end].first == at[begin].first)
				++end;
			if (end - begin > 1) {
				// (on the faces as the splits before left them, see FanSplit.h)
				ring.clear();
				for (size_t i = begin; i < end; ++i) {
					const Face& face = part.faces[at[i].second / 3];
					const int k = static_cast<int>(at[i].second % 3);
					ring.push_back({face[(k + 1) % 3], face[(k + 2) % 3]});
				}
				fan.resize(ring.size());
				const unsigned numFans = splitter.Label(ring, fan.data());
				if (numFans > 1) {
					const VIndex base = static_cast<VIndex>(numBefore + copySource.size());
					copySource.insert(copySource.end(), numFans - 1, at[begin].first);
					for (size_t i = begin; i < end; ++i)
						if (fan[i - begin] != 0)
							part.faces[at[i].second / 3][at[i].second % 3] = base + fan[i - begin] - 1;
				}
			}
			begin = end;
		}
		if (copySource.empty())
			return;
		origins.resize(numBefore);
		std::iota(origins.begin(), origins.end(), VIndex(0));
		origins.insert(origins.end(), copySource.begin(), copySource.end());
	} else {
		RepairParams params;
		params.weldVertices = params.dropDegenerateFaces = params.dropDuplicateFaces = params.dropUnreferencedVertices = false;
		params.threads = 1;
		RepairResult split = RepairArrays(part.vertices, part.faces, params);
		if (split.unchanged)
			return;
		ASSERT(split.faces.size() == part.faces.size());
		part.faces = std::move(split.faces);
		origins = std::move(split.vertexOrigins);
	}
	const auto gather = [&origins](auto& values) {
		if (values.empty())
			return;
		std::remove_reference_t<decltype(values)> out(origins.size());
		for (size_t v = 0; v < out.size(); ++v)
			out[v] = values[origins[v]];
		values = std::move(out);
	};
	gather(part.vertices);
	gather(part.bound);
	gather(part.quadrics);
	gather(part.lines);
	gather(part.seed);
	gather(part.vertexId);
	gather(part.moved);
	gather(part.frozen);
	gather(part.chainHead);
	gather(part.tolerance);
	gather(part.spent);
	gather(part.refIndex);
	if (part.refVertices.empty()) {
		// the part is its own reference: these are per vertex of the part
		gather(part.refTolerance);
		gather(part.refSpent);
	}
	if (!cut)
		return;
	const size_t numLocal = part.vertices.size();
	std::vector<uint32_t> count(numBefore, 0);
	for (const VIndex origin : origins)
		++count[origin];
	// (a copy of a copy keeps the name the first split gave)
	const std::vector<VIndex> named = std::move(part.copyOf);
	part.frozen.resize(numLocal, 0);
	part.copyOf.assign(numLocal, NO_ID);
	for (size_t v = 0; v < numLocal; ++v) {
		const VIndex origin = origins[v];
		if (!named.empty() && named[origin] != NO_ID)
			part.copyOf[v] = named[origin];
		else if (count[origin] > 1)
			part.copyOf[v] = origin;
		if (part.copyOf[v] != NO_ID)
			part.frozen[v] = 1;
	}
}

// A part under the distance bound that is its own reference and starts with
// nothing on record, in two phases. First under the quadric bound, to a share
// of each tolerance: that costs a fraction of the measured test and leaves the
// surface within the tolerance nearly everywhere. The kernel then measures the
// result whole against the input, and goes on under the distance bound from
// what it measured. Where the measurement finds a place out of tolerance, the
// first phase is run again with the input vertices around it frozen. False,
// with the part as it came, when the structure refuses the part or the phases
// do not come to an end; else `runs` is how often the first phase was run.
// `refused`: the structure would not take the part as it came.
bool DecimateInPhases(DecimatorPart& part, uint8_t& runs, bool& refused)
{
	const size_t numLocal = part.vertices.size();
	std::vector<uint8_t> held;
	for (unsigned attempt = 0; attempt < kMostAttempts; ++attempt) {
		// (the caller's ids are not unique where a pinched vertex was split:
		// a survivor is followed by its index in the part)
		DecimatorPart first = part;
		first.distance = false;
		first.refTolerance.clear();
		first.maxStep = kFirstStep;
		first.stepAbove = kFirstFree;
		first.leaveWithin = 1 / kFirstShare;
		first.tolerance.resize(numLocal);
		for (size_t i = 0; i < numLocal; ++i)
			first.tolerance[i] = std::max(part.refTolerance[i], 0.f) * kFirstShare;
		std::iota(first.vertexId.begin(), first.vertexId.end(), 0u);
		if (!held.empty()) {
			first.frozen.resize(numLocal, 0);
			for (size_t i = 0; i < numLocal; ++i)
				first.frozen[i] = first.frozen[i] || held[i];
		}
		if (!detail::Decimate(first)) {
			refused = true;
			return false;
		}
		const size_t numLeft = first.vertices.size();
		DecimatorPart second;
		second.maxNormalChange = part.maxNormalChange;
		second.minAngle = part.minAngle;
		second.regularize = part.regularize;
		second.targetFaces = part.targetFaces;
		second.distance = true;
		second.unmeasured = true;
		second.wholeFaces = part.wholeFaces;
		second.refVertices = part.vertices;
		second.refFaces = part.faces;
		second.refId = part.vertexId;
		second.refTolerance = part.refTolerance;
		second.vertexId.resize(numLeft);
		second.refIndex.resize(numLeft);
		second.frozen.resize(part.frozen.empty() ? 0 : numLeft);
		second.copyOf.resize(part.copyOf.empty() ? 0 : numLeft);
		for (size_t i = 0; i < numLeft; ++i) {
			const uint32_t local = first.vertexId[i];
			second.vertexId[i] = part.vertexId[local];
			second.refIndex[i] = first.moved[i] ? NO_ID : local;
			if (!part.frozen.empty())
				second.frozen[i] = part.frozen[local];
			if (!part.copyOf.empty())
				second.copyOf[i] = part.copyOf[local];
		}
		second.vertices = std::move(first.vertices);
		second.faces = std::move(first.faces);
		second.bound = std::move(first.bound);
		second.moved = std::move(first.moved);
		second.faceId = std::move(first.faceId);
		// (what an open edge replaced was listed with the share of its bound
		// the first phase worked to)
		second.chainHead = std::move(first.chainHead);
		second.chainPool = std::move(first.chainPool);
		for (DecimatorPart::ChainPoint& point : second.chainPool)
			point.bound /= kFirstShare;
		if (detail::Decimate(second)) {
			part = std::move(second);
			runs = static_cast<uint8_t>(attempt + 1);
			return true;
		}
		if (second.offending.empty())
			return false;
		held.resize(numLocal, 0);
		for (const uint32_t r : second.offending)
			held[r] = 1;
	}
	return false;
}

// Decimate a part, splitting its pinched vertices when the half-edge structure
// refuses it as it is. A part that still cannot be built is left as it came.
// `cut`: the part is a piece of a larger mesh that it goes back into by the
// ids of its vertices, where the copies of a split vertex are one again.
bool DecimatePart(DecimatorPart& part, bool cut, bool phases = false, uint8_t* phaseRuns = nullptr)
{
	uint8_t runs = 0;
	ASSERT(!phases || (part.distance && !part.shared && part.refVertices.empty() && part.refSpent.empty() && part.seed.empty() && part.ownedHead.empty()));
	// (most pieces of a large mesh pinch somewhere along their outline)
	if (cut && !part.frozen.empty())
		SplitPinchedVertices(part, cut, true);
	for (int attempt = 0; attempt < 2; ++attempt) {
		if (attempt == 1)
			SplitPinchedVertices(part, cut);
		bool refused = false;
		if (phases && DecimateInPhases(part, runs, refused)) {
			if (phaseRuns)
				*phaseRuns = runs;
			return true;
		}
		// (what the structure refused of the first phase it refuses here too)
		if (!refused && detail::Decimate(part))
			return true;
	}
	part.moved.resize(part.vertices.size(), 0);
	return false;
}

// The plane quadric of each marked vertex over the whole mesh, from its
// incident faces, and in `lines` what the kernel keeps beside it: the plane of
// each open edge and the regularizer. `slot` gives the index of a marked
// vertex in the output.
std::vector<Quadric> QuadricsOfMarked(std::span<const Vertex> vertices, std::span<const Face> faces, const std::vector<VIndex>& part, const std::vector<VIndex>& slot, size_t numMarked, float regularize, std::vector<Quadric>& lines)
{
	typedef Eigen::Matrix<real, 3, 1> Vector;
	std::vector<Quadric> quadrics(numMarked, Quadric(0, 0, 0, 0));
	lines.assign(numMarked, Quadric(0, 0, 0, 0));
	std::vector<Vector> normals(regularize > 0 ? numMarked : 0, Vector::Zero());
	std::vector<uint32_t> degrees(normals.size(), 0);
	struct HalfEdge
	{
		VIndex low, high;
		FIndex face;
		uint8_t corner;
	};
	std::vector<HalfEdge> halfEdges;
	for (size_t f = 0; f < faces.size(); ++f) {
		const Face& face = faces[f];
		const bool marked[3] = {part[face[0]] == kBorder, part[face[1]] == kBorder, part[face[2]] == kBorder};
		if (!marked[0] && !marked[1] && !marked[2])
			continue;
		Vector rawNormal;
		const Quadric q = detail::PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], rawNormal);
		for (int c = 0; c < 3; ++c) {
			if (marked[c])
				quadrics[slot[face[c]]] += q;
			if (marked[c] && !normals.empty()) {
				normals[slot[face[c]]] += rawNormal;
				++degrees[slot[face[c]]];
			}
			if (marked[c] || marked[(c + 1) % 3]) {
				const VIndex a = face[c], b = face[(c + 1) % 3];
				halfEdges.push_back({std::min(a, b), std::max(a, b), static_cast<FIndex>(f), static_cast<uint8_t>(c)});
			}
		}
	}
	std::sort(halfEdges.begin(), halfEdges.end(), [](const HalfEdge& a, const HalfEdge& b) {
		return a.low != b.low ? a.low < b.low : a.high != b.high ? a.high < b.high
		                                                         : a.face < b.face;
	});
	for (size_t i = 0; i < halfEdges.size();) {
		size_t end = i + 1;
		while (end < halfEdges.size() && halfEdges[end].low == halfEdges[i].low && halfEdges[end].high == halfEdges[i].high)
			++end;
		if (end - i == 1) {
			// an open edge of the whole mesh
			const Face& face = faces[halfEdges[i].face];
			const VIndex v0 = face[halfEdges[i].corner], v1 = face[(halfEdges[i].corner + 1) % 3];
			Vector normal;
			detail::PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], normal);
			const Quadric open = detail::OpenEdgeQuadric(vertices[v0], vertices[v1], normal);
			if (part[v0] == kBorder)
				lines[slot[v0]] += open;
			if (part[v1] == kBorder)
				lines[slot[v1]] += open;
		}
		i = end;
	}
	for (size_t f = 0; f < faces.size() && !normals.empty(); ++f)
		for (int c = 0; c < 3; ++c) {
			const VIndex v = faces[f][c];
			if (part[v] != kBorder || degrees[slot[v]] == 0)
				continue;
			const real length = normals[slot[v]].norm();
			if (length > 0)
				lines[slot[v]] += detail::LineQuadric(vertices[v], normals[slot[v]] / length, real(regularize) * degrees[slot[v]]);
			degrees[slot[v]] = 0; // once per vertex
		}
	return quadrics;
}

// A mesh between two rounds, with the kernel's per-vertex rows.
struct Stage
{
	std::vector<Vertex> vertices;
	std::vector<Face> faces;
	std::vector<float> bound; // as the kernel reads it: not above 0 when locked
	// empty after a single-part run, and under the distance bound, where the
	// kernel builds them from the faces as they are
	std::vector<Quadric> quadrics;
	std::vector<Quadric> lines; // what orders and places beside them
	std::vector<VIndex> origin; // vertex of the working input, NO_ID once moved
	std::vector<FIndex> faceOrigin;
	std::vector<uint8_t> seed; // held only by a part border in the round before
	// the input vertices an open edge has replaced, by the vertex the edge leaves
	std::unordered_map<VIndex, std::vector<DecimatorPart::ChainPoint>> chains;
	// quadric bound: per vertex the error spent, a distance, and when a previous
	// pass spent some, what the kernel tests against and carries
	std::vector<float> error, tolerance, spent;
	// distance bound: per face the largest deviation measured on it and the
	// working-input vertices it stands for, a list linked through `ownedNext`
	std::vector<float> faceError;
	std::vector<VIndex> ownedHead;
	// distance bound: per face the edges of the working input that pass over it
	// between the faces that hold their ends, a list linked through `throughPool`
	std::vector<uint32_t> throughHead;
	std::vector<DecimatorPart::Through> throughPool;
};

} // namespace

SimplifyArraysResult SimplifyArrays(std::span<const Vertex> inVertices, std::span<const Face> inFaces, const SimplifyParams& params)
{
	SimplifyArraysResult result;
	const bool hasBound = !params.vertexMaxError.empty();
	const bool hasLocks = !params.locked.empty() || params.lockBoundary || !params.lockBoundaryMask.empty();
	ASSERT(params.target > 0);
	ASSERT(!hasBound || params.vertexMaxError.size() == inVertices.size());
	ASSERT(params.locked.empty() || params.locked.size() == inVertices.size());
	ASSERT(params.lockBoundaryMask.empty() || params.lockBoundaryMask.size() == inVertices.size());
	ASSERT(params.vertexError.empty() || (hasBound && params.vertexError.size() == inVertices.size()));
	ASSERT(params.bound == ErrorBound::Quadric || hasBound);
	ASSERT(params.referenceFaces.empty() || (params.bound == ErrorBound::Distance && params.vertexError.empty() && params.referenceMaxError.size() == params.referenceVertices.size()));
	if (inFaces.empty() || (!hasBound && params.target == 1.f)) {
		result.unchanged = true;
		return result;
	}
	const auto start = std::chrono::steady_clock::now();

	// 1. the working input: the caller's arrays, or their repair
	RepairParams repairParams;
	repairParams.weldVertices = false;
	repairParams.threads = params.threads;
	RepairResult repaired = RepairArrays(inVertices, inFaces, repairParams);
	if (!repaired.unchanged && !params.repair) {
		result.refused = true;
		return result;
	}
	if (!repaired.unchanged)
		REPORT_STATUS("Simplify: input repaired first ({} degenerate and {} duplicate faces dropped, {} vertices split, {} unreferenced dropped)",
		              repaired.stats.degenerateFaces, repaired.stats.duplicateFaces, repaired.stats.split, repaired.stats.unreferenced);
	const std::span<const Vertex> vertices = repaired.unchanged ? inVertices : std::span<const Vertex>(repaired.vertices);
	const std::span<const Face> faces = repaired.unchanged ? inFaces : std::span<const Face>(repaired.faces);
	const size_t numVertices = vertices.size(), numFaces = faces.size();
	const auto Source = [&repaired](VIndex v) { return repaired.unchanged ? v : repaired.vertexOrigins[v]; };
	const auto FaceSource = [&repaired](FIndex f) { return repaired.unchanged ? f : repaired.faceOrigins[f]; };

	// 2. locks. A vertex is on an open edge exactly when the neighbors after and
	// before it in its faces do not cancel: around a closed fan every neighbor
	// is once the next and once the previous one.
	std::vector<uint8_t> locked;
	if (hasLocks) {
		locked.assign(numVertices, 0);
		if (!params.locked.empty())
			for (size_t v = 0; v < numVertices; ++v)
				locked[v] = params.locked[Source(static_cast<VIndex>(v))] != 0;
		if (params.lockBoundary || !params.lockBoundaryMask.empty()) {
			std::vector<VIndex> balance(numVertices, 0);
			for (const Face& face : faces)
				for (int c = 0; c < 3; ++c)
					balance[face[c]] += face[(c + 1) % 3] - face[(c + 2) % 3];
			for (size_t v = 0; v < numVertices; ++v)
				if (balance[v] != 0 && (params.lockBoundary || params.lockBoundaryMask[Source(static_cast<VIndex>(v))] != 0))
					locked[v] = 1;
		}
	}
	const auto CallerBound = [&](VIndex v) { return hasBound ? params.vertexMaxError[Source(v)] : std::numeric_limits<float>::max(); };
	// as the kernel reads it: zero for a vertex its own bound locks, and below
	// zero for one a mask locks, which then ends at the smallest bound among
	// its own and what merged onto it
	const auto KernelBound = [&](VIndex v) {
		const float bound = CallerBound(v);
		return !(bound > 0) ? 0.f : !locked.empty() && locked[v] ? -bound
		                                                         : bound;
	};

	// what the error spent before leaves of each bound: distances add up, so the
	// roots are subtracted. `spent` is a distance, `tolerance` squared again.
	const bool distance = hasBound && params.bound == ErrorBound::Distance;
	const bool hasSpent = !params.vertexError.empty();
	std::vector<float> spent, tolerance;
	if (hasSpent) {
		spent.resize(numVertices);
		for (size_t v = 0; v < numVertices; ++v) {
			// one that is no squared distance (negative, NaN) leaves nothing
			const float error = params.vertexError[Source(static_cast<VIndex>(v))];
			spent[v] = error >= 0 ? std::sqrt(error) : std::numeric_limits<float>::infinity();
		}
	}
	if (hasSpent || distance) {
		// a vertex locked by its bound has no tolerance of its own (below zero here)
		tolerance.resize(numVertices);
		for (size_t v = 0; v < numVertices; ++v) {
			const float bound = CallerBound(static_cast<VIndex>(v));
			const float left = bound > 0 ? std::sqrt(bound) - (hasSpent ? spent[v] : 0.f) : -1.f;
			tolerance[v] = bound > 0 ? (left > 0 ? left * left : 0.f) : -1.f;
		}
	}
	// The distance is measured in units of the bound around a point, and that
	// is the bound of the nearest vertex that has one. So a vertex locked by
	// its bound (below zero here) takes the smallest tolerance next to it, over
	// two rings and beyond those the smallest of the mesh, and every vertex then
	// the smallest of its own and its neighbors'.
	const auto SpreadTolerance = [](std::vector<float>& tolerance, std::span<const Face> ofFaces) {
		float smallest = std::numeric_limits<float>::max();
		for (const float value : tolerance)
			if (value >= 0)
				smallest = std::min(smallest, value);
		if (smallest == std::numeric_limits<float>::max())
			smallest = 0;
		std::vector<float> next;
		for (int ring = 0; ring < 2; ++ring) {
			next = tolerance;
			for (const Face& face : ofFaces)
				for (int c = 0; c < 3; ++c) {
					if (tolerance[face[c]] >= 0)
						continue;
					for (int o = 1; o < 3; ++o) {
						const float other = tolerance[face[(c + o) % 3]];
						if (other >= 0 && (next[face[c]] < 0 || other < next[face[c]]))
							next[face[c]] = other;
					}
				}
			tolerance.swap(next);
		}
		for (float& value : tolerance)
			if (value < 0)
				value = smallest;
		next = tolerance;
		for (const Face& face : ofFaces) {
			const float low = std::min({tolerance[face[0]], tolerance[face[1]], tolerance[face[2]]});
			for (int c = 0; c < 3; ++c)
				next[face[c]] = std::min(next[face[c]], low);
		}
		tolerance.swap(next);
	};
	if (distance)
		SpreadTolerance(tolerance, faces);
	// options and the per-vertex rows of the bound, for a part whose vertices
	// are those of the working input that `vertexId` names
	const auto SetOptions = [&](DecimatorPart& part) {
		part.maxNormalChange = params.maxNormalChange;
		part.minAngle = params.minAngle;
		part.maxStep = params.maxStep > 0 ? params.maxStep : 0.f;
		part.regularize = params.regularize > 0 ? params.regularize : 0.f;
		part.distance = distance;
		part.wholeFaces = distance && params.wholeFaces;
	};
#ifdef HALFMESH_TEST_HOOKS
	// test builds only: SimplifyArraysResult::numEdgePointsAdrift for a mesh
	// against a reference, each vertex of it with the reference vertex it
	// sits on and each face with the lists the kernel leaves. `heldOnly`: the
	// reference goes on beyond the mesh, and neither an edge with an end
	// nothing holds nor a point the mesh as `given` was not within the
	// tolerance of is the mesh's to answer for.
	const auto EdgePointsAdrift = [](std::span<const Vertex> refVertices, std::span<const Face> refFaces, std::span<const float> refTolerance, bool heldOnly, std::span<const Vertex> givenVertices, std::span<const Face> givenFaces, const std::vector<Vertex>& meshVertices, const std::vector<Face>& meshFaces, const std::vector<VIndex>& on, const std::vector<VIndex>& ownedHead, const std::vector<VIndex>& ownedNext, const std::vector<uint32_t>& throughHead, const std::vector<DecimatorPart::Through>& throughPool) {
		const auto Key = [](VIndex a, VIndex b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); };
		// who holds each input vertex: a face, or the faces at the vertex on it
		std::vector<FIndex> holder(refVertices.size(), NO_ID);
		std::vector<VIndex> sits(refVertices.size(), NO_ID);
		std::vector<std::pair<VIndex, FIndex>> around;
		std::vector<std::pair<uint64_t, FIndex>> records;
		for (size_t f = 0; f < meshFaces.size(); ++f) {
			if (!ownedHead.empty())
				for (VIndex r = ownedHead[f]; r != NO_ID; r = ownedNext[r])
					holder[r] = static_cast<FIndex>(f);
			if (!throughHead.empty())
				for (uint32_t t = throughHead[f]; t != NO_ID; t = throughPool[t].next)
					records.emplace_back(Key(throughPool[t].ra, throughPool[t].rb), static_cast<FIndex>(f));
			for (int c = 0; c < 3; ++c) {
				around.emplace_back(meshFaces[f][c], static_cast<FIndex>(f));
				if (on[meshFaces[f][c]] != NO_ID)
					sits[on[meshFaces[f][c]]] = meshFaces[f][c];
			}
		}
		std::sort(around.begin(), around.end());
		std::sort(records.begin(), records.end());
		std::vector<uint64_t> edges;
		for (const Face& face : refFaces)
			for (int c = 0; c < 3; ++c)
				edges.push_back(Key(face[c], face[(c + 1) % 3]));
		std::sort(edges.begin(), edges.end());
		edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
		constexpr int kPieces = 8;
		constexpr float kSlack = 1.001f;
		size_t adrift = 0;
		std::vector<FIndex> cover;
		for (const uint64_t edge : edges) {
			const VIndex ends[2] = {static_cast<VIndex>(edge >> 32), static_cast<VIndex>(edge & 0xffffffffu)};
			const float within = std::min(refTolerance[ends[0]], refTolerance[ends[1]]);
			if (!(within > 0))
				continue;
			if (heldOnly && ((holder[ends[0]] == NO_ID && sits[ends[0]] == NO_ID) || (holder[ends[1]] == NO_ID && sits[ends[1]] == NO_ID)))
				continue;
			cover.clear();
			for (const VIndex end : ends) {
				if (holder[end] != NO_ID)
					cover.push_back(holder[end]);
				if (sits[end] != NO_ID)
					for (auto at = std::lower_bound(around.begin(), around.end(), std::pair<VIndex, FIndex>(sits[end], 0)); at != around.end() && at->first == sits[end]; ++at)
						cover.push_back(at->second);
			}
			for (auto at = std::lower_bound(records.begin(), records.end(), std::pair<uint64_t, FIndex>(edge, 0)); at != records.end() && at->first == edge; ++at)
				cover.push_back(at->second);
			for (int i = 0; i <= kPieces; ++i) {
				const Vertex q = refVertices[ends[0]] + (refVertices[ends[1]] - refVertices[ends[0]]) * (Type(i) / kPieces);
				// (between the tolerances of its ends, as the distance to a face is between the two)
				const float reach = std::sqrt(refTolerance[ends[0]]) + (std::sqrt(refTolerance[ends[1]]) - std::sqrt(refTolerance[ends[0]])) * (float(i) / kPieces);
				const float most = reach * reach * kSlack;
				bool held = false;
				for (size_t k = 0; k < cover.size() && !held; ++k) {
					const Face& face = meshFaces[cover[k]];
					held = math::DistanceBetweenTriangleAndPointSquared<Type>(meshVertices[face[0]], meshVertices[face[1]], meshVertices[face[2]], q, nullptr) <= most;
				}
				if (!held && heldOnly) {
					held = true;
					for (size_t k = 0; k < givenFaces.size() && held; ++k)
						held = math::DistanceBetweenTriangleAndPointSquared<Type>(givenVertices[givenFaces[k][0]], givenVertices[givenFaces[k][1]], givenVertices[givenFaces[k][2]], q, nullptr) > most;
				}
				adrift += !held;
			}
		}
		return adrift;
	};
#endif
	const auto SetTolerances = [&](DecimatorPart& part) {
		const size_t numLocal = part.vertexId.size();
		if (distance) {
			part.refTolerance.resize(numLocal);
			part.refSpent.resize(hasSpent ? numLocal : 0);
			for (size_t i = 0; i < numLocal; ++i) {
				part.refTolerance[i] = tolerance[part.vertexId[i]];
				if (hasSpent)
					part.refSpent[i] = spent[part.vertexId[i]];
			}
		} else if (hasSpent) {
			part.tolerance.resize(numLocal);
			part.spent.resize(numLocal);
			for (size_t i = 0; i < numLocal; ++i) {
				part.tolerance[i] = std::max(tolerance[part.vertexId[i]], 0.f);
				part.spent[i] = spent[part.vertexId[i]];
			}
		}
	};
	// A reference given: the whole mesh is one part that is measured against
	// it. The reference is cut down to what lies around the mesh, and each of
	// its vertices goes to the vertex of the mesh that sits on it, or to the
	// nearest face when that is within its tolerance; any other is held by
	// nothing here, like one beyond the outline of a piece.
	const bool external = distance && !params.referenceFaces.empty();
	// a part that is its own reference and starts with nothing spent begins
	// under the quadric bound, DecimateInPhases()
	bool phases = distance && !external && !hasSpent;
#ifdef HALFMESH_TEST_HOOKS
	phases = phases && !params.onePhaseForTest;
#endif
	const auto SetReference = [&](DecimatorPart& part) {
		const std::span<const Vertex> refVertices = params.referenceVertices;
		const std::span<const Face> refFaces = params.referenceFaces;
		const size_t numRef = refVertices.size();
		std::vector<float> refTolerance(numRef);
		for (size_t r = 0; r < numRef; ++r)
			refTolerance[r] = params.referenceMaxError[r] > 0 ? params.referenceMaxError[r] : -1.f;
		SpreadTolerance(refTolerance, refFaces);
		std::vector<FIndex> holder(numRef, NO_ID);
		std::vector<float> gap(numRef, 0.f);
		{
			Mesh probe;
			probe.vertices.assign(vertices.begin(), vertices.end());
			probe.faces.assign(faces.begin(), faces.end());
			const TriangleBVH bvh(probe);
			const Eigen::AlignedBox<Type, 3> box = bvh.GetAABBox();
			BS::light_thread_pool pool(params.threads);
			ParallelForPool(pool, numRef, [&](size_t r) {
				if (!(box.squaredExteriorDistance(refVertices[r]) <= refTolerance[r]))
					return;
				const TriangleBVH::NearestNeighbor nearest = bvh.NearestPoint(refVertices[r], std::sqrt(refTolerance[r]) * 1.001f + std::numeric_limits<float>::min());
				if (!nearest.IsValid() || !(nearest.dist * nearest.dist <= refTolerance[r]))
					return;
				holder[r] = nearest.idxFace;
				gap[r] = nearest.dist;
			});
		}
		// the reference faces at a vertex the mesh holds, and three rings more
		std::vector<uint8_t> near(numRef), taken(refFaces.size(), 0);
		for (size_t r = 0; r < numRef; ++r)
			near[r] = holder[r] != NO_ID;
		for (int ring = 0; ring < 4; ++ring) {
			std::vector<uint8_t> next(near);
			for (size_t f = 0; f < refFaces.size(); ++f) {
				const Face& face = refFaces[f];
				if (taken[f] || !(near[face[0]] || near[face[1]] || near[face[2]]))
					continue;
				// a face without area, or with a vertex nowhere, is no surface
				if (face[0] == face[1] || face[1] == face[2] || face[2] == face[0] || !(refVertices[face[0]].allFinite() && refVertices[face[1]].allFinite() && refVertices[face[2]].allFinite()))
					continue;
				taken[f] = 1;
				next[face[0]] = next[face[1]] = next[face[2]] = 1;
			}
			near.swap(next);
		}
		std::vector<VIndex> local(numRef, NO_ID);
		for (size_t f = 0; f < refFaces.size(); ++f) {
			if (!taken[f])
				continue;
			Face face = refFaces[f];
			for (int c = 0; c < 3; ++c) {
				VIndex& index = local[face[c]];
				if (index == NO_ID) {
					index = static_cast<VIndex>(part.refVertices.size());
					part.refVertices.push_back(refVertices[face[c]]);
					part.refTolerance.push_back(refTolerance[face[c]]);
					part.refId.push_back(face[c]);
				}
				face[c] = index;
			}
			part.refFaces.push_back(face);
		}
		part.ownedNext.assign(part.refVertices.size(), NO_ID);
		part.ownedHead.assign(numFaces, NO_ID);
		part.faceError.assign(numFaces, 0.f);
		part.faceErrorBothWays = false;
		part.unrecorded = true;
		part.refIndex.assign(numVertices, NO_ID);
		for (size_t r = 0; r < numRef; ++r) {
			if (holder[r] == NO_ID || local[r] == NO_ID)
				continue;
			const Face& face = faces[holder[r]];
			int on = -1;
			for (int c = 0; c < 3 && on < 0; ++c)
				if (vertices[face[c]] == refVertices[r] && part.refIndex[face[c]] == NO_ID)
					on = c;
			if (on >= 0) {
				part.refIndex[face[on]] = local[r];
				continue;
			}
			part.ownedNext[local[r]] = part.ownedHead[holder[r]];
			part.ownedHead[holder[r]] = local[r];
			part.faceError[holder[r]] = std::max(part.faceError[holder[r]], gap[r]);
		}
		// A locked vertex on an open edge is the outline of a piece cut from a
		// larger mesh: the reference goes on beyond it.
		if (!locked.empty()) {
			std::vector<VIndex> balance(numVertices, 0);
			for (const Face& face : faces)
				for (int c = 0; c < 3; ++c)
					balance[face[c]] += face[(c + 1) % 3] - face[(c + 2) % 3];
			part.frozen.resize(numVertices);
			for (size_t v = 0; v < numVertices; ++v)
				part.frozen[v] = locked[v] && balance[v] != 0;
		}
	};
	float maxRatio = 0;

	const size_t targetFaces = params.target == 1.f  ? size_t(1)
	                           : params.target > 1.f ? static_cast<size_t>(std::llround(params.target))
	                                                 : RoundCast<size_t>(numFaces * params.target);
	const unsigned partFaces = params.partFaces ? params.partFaces : distance ? kDistancePartFaces
	                                                                          : kDefaultPartFaces;
	const bool partitioned = !external && params.target == 1.f && numFaces >= size_t(partFaces) * kMinParts;
	Stage stage;
	double secondsPartition = 0, secondsRound1 = 0, secondsRound2 = 0;
	size_t numParts = 1, numRegionFaces = 0;
	if (numFaces <= targetFaces) {
		// nothing to decimate: the working input is the result
		if (repaired.unchanged) {
			result.unchanged = true;
			return result;
		}
		stage.vertices = std::move(repaired.vertices);
		stage.faces = std::move(repaired.faces);
		stage.bound.resize(numVertices);
		stage.origin.resize(numVertices);
		for (size_t v = 0; v < numVertices; ++v) {
			stage.bound[v] = KernelBound(static_cast<VIndex>(v));
			stage.origin[v] = static_cast<VIndex>(v);
		}
		stage.faceOrigin.resize(numFaces);
		std::iota(stage.faceOrigin.begin(), stage.faceOrigin.end(), FIndex(0));
	} else if (!partitioned) {
		DecimatorPart part;
		part.vertices.assign(vertices.begin(), vertices.end());
		part.faces.assign(faces.begin(), faces.end());
		part.bound.resize(numVertices);
		for (size_t v = 0; v < numVertices; ++v)
			part.bound[v] = KernelBound(static_cast<VIndex>(v));
		part.vertexId.resize(numVertices);
		std::iota(part.vertexId.begin(), part.vertexId.end(), 0u);
		part.faceId.resize(numFaces);
		std::iota(part.faceId.begin(), part.faceId.end(), 0u);
		part.targetFaces = targetFaces;
		SetOptions(part);
		if (external)
			SetReference(part);
		else
			SetTolerances(part);
		uint8_t phaseRuns = 0;
#ifdef HALFMESH_TEST_HOOKS
		// (the kernel takes the part's reference: a copy for the check after it)
		std::vector<Vertex> checkVertices;
		std::vector<Face> checkFaces;
		std::vector<float> checkTolerance;
		if (external && params.checkEdgeRecordsForTest) {
			checkVertices = part.refVertices;
			checkFaces = part.refFaces;
			checkTolerance = part.refTolerance;
		}
#endif
		if (!DecimatePart(part, false, phases, &phaseRuns))
			REPORT_WARNING("Simplify: the half-edge structure refused the mesh; nothing decimated");
#ifdef HALFMESH_TEST_HOOKS
		if (external && params.checkEdgeRecordsForTest) {
			result.numEdgePointsAdrift = EdgePointsAdrift(checkVertices, checkFaces, checkTolerance, true, vertices, faces, part.vertices, part.faces, part.refIndex, part.ownedHead, part.ownedNext, part.throughHead, part.throughPool);
		} else if (distance && params.checkEdgeRecordsForTest) {
			std::vector<VIndex> on(part.vertexId);
			for (size_t v = 0; v < on.size(); ++v)
				if (part.moved[v])
					on[v] = NO_ID;
			result.numEdgePointsAdrift = EdgePointsAdrift(vertices, faces, tolerance, false, {}, {}, part.vertices, part.faces, on, part.ownedHead, part.ownedNext, part.throughHead, part.throughPool);
		}
#endif
#ifdef HALFMESH_TEST_HOOKS
		result.numPhasedParts = phaseRuns > 0;
		result.numPhaseRuns = phaseRuns;
#endif
		maxRatio = part.maxRatio;
#ifdef HALFMESH_TEST_HOOKS
		result.numShortcuts = part.numShortcuts;
		result.numThroughEdges = part.numThrough;
		result.numOutlineExits = part.numExits;
		result.numTurnedFaces = part.numTurned;
		result.numWholeFaces = part.numWhole;
		result.numFollowedFaces = part.numFacesFollowed;
		result.numCutFaces = part.numFacesCut;
#endif
		stage.error = std::move(part.error);
		stage.faceError = std::move(part.faceError);
		stage.vertices = std::move(part.vertices);
		stage.faces = std::move(part.faces);
		stage.bound = std::move(part.bound);
		stage.origin = std::move(part.vertexId);
		for (size_t v = 0; v < stage.origin.size(); ++v)
			if (part.moved[v])
				stage.origin[v] = NO_ID;
		stage.faceOrigin = std::move(part.faceId);
		secondsRound1 = Seconds(start);
	} else {
		BS::light_thread_pool pool(params.threads);
		// 3. partition: faces go to the cell of their centroid, cells are ordered
		// along a Z curve and cut into runs of about partFaces faces. It depends
		// on the input alone, so the result is the same for any thread count.
		Eigen::AlignedBox<Type, 3> box;
		for (const Vertex& v : vertices)
			box.extend(v);
		const Vertex extent = box.max() - box.min();
		const Type cells = static_cast<Type>(1u << kCellBits);
		const Vertex scale(extent.x() > 0 ? cells / extent.x() : 0, extent.y() > 0 ? cells / extent.y() : 0, extent.z() > 0 ? cells / extent.z() : 0);
		std::vector<VIndex> facePart(numFaces); // the cell first, then the part
		ParallelForPool(pool, numFaces, [&](size_t f) {
			const Face& face = faces[f];
			const Vertex centroid = (vertices[face[0]] + vertices[face[1]] + vertices[face[2]]) / Type(3);
			const Vertex at = (centroid - box.min()).cwiseProduct(scale);
			uint32_t code = 0;
			for (int axis = 0; axis < 3; ++axis) {
				// a comparison that is false for NaN, which then lands in cell 0
				const uint32_t cell = at[axis] >= 1 ? static_cast<uint32_t>(std::min(at[axis], cells - 1)) : 0u;
				code |= SpreadBits(cell) << axis;
			}
			facePart[f] = code;
		});
		std::vector<VIndex> cellPart(size_t(1) << (3 * kCellBits), 0);
		for (size_t f = 0; f < numFaces; ++f)
			++cellPart[facePart[f]];
		std::vector<FIndex> partStart{0};
		{
			FIndex inPart = 0, total = 0;
			for (VIndex& cell : cellPart) {
				const FIndex count = cell;
				cell = static_cast<VIndex>(partStart.size() - 1);
				inPart += count;
				total += count;
				if (inPart >= partFaces) {
					partStart.push_back(total);
					inPart = 0;
				}
			}
			if (partStart.back() != numFaces)
				partStart.push_back(static_cast<FIndex>(numFaces));
		}
		numParts = partStart.size() - 1;
		std::vector<FIndex> order(numFaces); // faces by part, in input order within
		{
			std::vector<FIndex> next(partStart.begin(), partStart.end() - 1);
			for (size_t f = 0; f < numFaces; ++f) {
				facePart[f] = cellPart[facePart[f]];
				order[next[facePart[f]]++] = static_cast<FIndex>(f);
			}
		}
		cellPart = std::vector<VIndex>();
		// a vertex belongs to the part of its faces, or to the border between parts
		std::vector<VIndex> vertexPart(numVertices, NO_ID);
		for (size_t f = 0; f < numFaces; ++f)
			for (int c = 0; c < 3; ++c) {
				VIndex& part = vertexPart[faces[f][c]];
				if (part == NO_ID)
					part = facePart[f];
				else if (part != facePart[f])
					part = kBorder;
			}
		facePart = std::vector<VIndex>();
		// its index inside its part, or among the border vertices
		std::vector<VIndex> vertexSlot(numVertices, 0);
		std::vector<VIndex> partVertices(numParts, 0);
		std::vector<VIndex> borderVertices;
		for (size_t v = 0; v < numVertices; ++v) {
			if (vertexPart[v] == kBorder) {
				vertexSlot[v] = static_cast<VIndex>(borderVertices.size());
				borderVertices.push_back(static_cast<VIndex>(v));
			} else if (vertexPart[v] != NO_ID) {
				vertexSlot[v] = partVertices[vertexPart[v]]++;
			}
		}
		const size_t numBorder = borderVertices.size();
		secondsPartition = Seconds(start);

		// 4. round 1: every part on its own, its border vertices frozen
		std::vector<DecimatorPart> parts(numParts);
		std::vector<uint8_t> partFailed(numParts, 0), phaseRuns(numParts, 0);
		ParallelForEach(pool, numParts, [&](size_t p) {
			DecimatorPart& part = parts[p];
			const size_t numInterior = partVertices[p];
			const size_t count = partStart[p + 1] - partStart[p];
			part.faces.resize(count);
			part.faceId.assign(order.begin() + partStart[p], order.begin() + partStart[p + 1]);
			part.vertexId.resize(numInterior);
			std::unordered_map<VIndex, VIndex> borderLocal;
			for (size_t i = 0; i < count; ++i) {
				const Face& face = faces[part.faceId[i]];
				for (int c = 0; c < 3; ++c) {
					const VIndex v = face[c];
					VIndex local;
					if (vertexPart[v] == kBorder) {
						const auto [it, added] = borderLocal.try_emplace(v, static_cast<VIndex>(part.vertexId.size()));
						if (added)
							part.vertexId.push_back(v);
						local = it->second;
					} else {
						local = vertexSlot[v];
						part.vertexId[local] = v;
					}
					part.faces[i][c] = local;
				}
			}
			const size_t numLocal = part.vertexId.size();
			part.vertices.resize(numLocal);
			part.bound.resize(numLocal);
			part.frozen.resize(numLocal);
			for (size_t i = 0; i < numLocal; ++i) {
				part.vertices[i] = vertices[part.vertexId[i]];
				part.bound[i] = KernelBound(part.vertexId[i]);
				part.frozen[i] = i >= numInterior;
			}
			SetOptions(part);
			SetTolerances(part);
			partFailed[p] = !DecimatePart(part, true, phases, &phaseRuns[p]);
		});
#ifdef HALFMESH_TEST_HOOKS
		for (const uint8_t runs : phaseRuns) {
			result.numPhasedParts += runs > 0;
			result.numPhaseRuns += runs;
		}
#endif
		order = std::vector<FIndex>();
		if (std::count(partFailed.begin(), partFailed.end(), uint8_t(1)) > 0)
			REPORT_WARNING("Simplify: the half-edge structure refused {} of {} parts; they are not decimated",
			               std::count(partFailed.begin(), partFailed.end(), uint8_t(1)), numParts);
		secondsRound1 = Seconds(start) - secondsPartition;

		// 5. stitch: border vertices first, then each part's survivors
		const auto round2Start = std::chrono::steady_clock::now();
		std::vector<Quadric> borderLines, borderQuadrics;
		if (!distance)
			borderQuadrics = QuadricsOfMarked(vertices, faces, vertexPart, vertexSlot, numBorder, params.regularize, borderLines);
		std::vector<size_t> vertexBase(numParts + 1, numBorder), faceBase(numParts + 1, 0);
		for (size_t p = 0; p < numParts; ++p) {
			size_t survivors = 0;
			for (const VIndex id : parts[p].vertexId)
				survivors += vertexPart[id] != kBorder;
			vertexBase[p + 1] = vertexBase[p] + survivors;
			faceBase[p + 1] = faceBase[p] + parts[p].faces.size();
		}
		stage.vertices.resize(vertexBase[numParts]);
		stage.bound.resize(vertexBase[numParts]);
		stage.quadrics.resize(distance ? 0 : vertexBase[numParts]);
		stage.lines.resize(distance ? 0 : vertexBase[numParts]);
		stage.origin.resize(vertexBase[numParts]);
		stage.seed.assign(vertexBase[numParts], 0);
		stage.faces.resize(faceBase[numParts]);
		stage.faceOrigin.resize(faceBase[numParts]);
		// The vertices of the working input each face holds, as lists through one
		// link per vertex. A part writes those of its own vertices.
		std::vector<VIndex> ownedNext;
		if (distance) {
			stage.faceError.assign(faceBase[numParts], 0.f);
			stage.ownedHead.assign(faceBase[numParts], NO_ID);
			stage.throughHead.assign(faceBase[numParts], NO_ID);
			ownedNext.assign(numVertices, NO_ID);
		} else {
			stage.error.assign(vertexBase[numParts], 0.f);
			stage.tolerance.resize(hasSpent ? vertexBase[numParts] : 0);
			stage.spent.resize(hasSpent ? vertexBase[numParts] : 0);
		}
		for (const DecimatorPart& part : parts) {
			maxRatio = std::max(maxRatio, part.maxRatio);
#ifdef HALFMESH_TEST_HOOKS
			result.numShortcuts += part.numShortcuts;
			result.numThroughEdges += part.numThrough;
			result.numTurnedFaces += part.numTurned;
			result.numWholeFaces += part.numWhole;
			result.numFollowedFaces += part.numFacesFollowed;
			result.numCutFaces += part.numFacesCut;
#endif
		}
		size_t numSeeds = 0;
		for (size_t b = 0; b < numBorder; ++b) {
			const VIndex v = borderVertices[b];
			stage.vertices[b] = vertices[v];
			stage.bound[b] = KernelBound(v);
			if (!distance) {
				stage.quadrics[b] = borderQuadrics[b];
				stage.lines[b] = borderLines[b];
			}
			stage.origin[b] = v;
			if (!distance && hasSpent) {
				stage.error[b] = stage.spent[b] = spent[v];
				stage.tolerance[b] = std::max(tolerance[v], 0.f);
			}
			stage.seed[b] = stage.bound[b] > 0;
			numSeeds += stage.seed[b];
		}
		borderQuadrics = std::vector<Quadric>();
		typedef std::vector<std::pair<VIndex, std::vector<DecimatorPart::ChainPoint>>> PartChains;
		std::vector<PartChains> partChains(numParts);
		// (face of the stage, and the two ends in the working input)
		std::vector<std::vector<std::array<uint32_t, 3>>> partThrough(numParts);
		ParallelForPool(pool, numParts, [&](size_t p) {
			DecimatorPart& part = parts[p];
			std::vector<VIndex> stageIndex(part.vertexId.size());
			size_t next = vertexBase[p];
			for (size_t i = 0; i < stageIndex.size(); ++i) {
				const VIndex id = part.vertexId[i];
				if (vertexPart[id] == kBorder) {
					stageIndex[i] = vertexSlot[id];
					continue;
				}
				stageIndex[i] = static_cast<VIndex>(next);
				stage.vertices[next] = part.vertices[i];
				// a part the structure refused has no quadrics: its vertices stay
				stage.bound[next] = partFailed[p] ? 0.f : part.bound[i];
				if (!distance) {
					stage.quadrics[next] = partFailed[p] ? Quadric() : part.quadrics[i];
					stage.lines[next] = partFailed[p] ? Quadric() : part.lines[i];
				}
				stage.origin[next] = part.moved[i] ? NO_ID : id;
				if (!distance && !part.error.empty())
					stage.error[next] = part.error[i];
				if (!stage.spent.empty()) {
					stage.tolerance[next] = part.tolerance[i];
					stage.spent[next] = part.spent[i];
				}
				++next;
			}
			for (size_t i = 0; i < part.faces.size(); ++i) {
				const Face& face = part.faces[i];
				stage.faces[faceBase[p] + i] = Face(stageIndex[face[0]], stageIndex[face[1]], stageIndex[face[2]]);
				stage.faceOrigin[faceBase[p] + i] = part.faceId[i];
				if (!distance || part.ownedHead.empty())
					continue;
				stage.faceError[faceBase[p] + i] = part.faceError[i];
				for (uint32_t r = part.ownedHead[i]; r != NO_ID; r = part.ownedNext[r]) {
					const VIndex id = part.refId[r];
					ownedNext[id] = stage.ownedHead[faceBase[p] + i];
					stage.ownedHead[faceBase[p] + i] = id;
				}
				for (uint32_t t = part.throughHead.empty() ? uint32_t(NO_ID) : part.throughHead[i]; t != NO_ID; t = part.throughPool[t].next)
					partThrough[p].push_back({static_cast<uint32_t>(faceBase[p] + i), part.refId[part.throughPool[t].ra], part.refId[part.throughPool[t].rb]});
			}
			for (size_t i = 0; i < part.chainHead.size(); ++i) {
				if (part.chainHead[i] == NO_ID)
					continue;
				partChains[p].emplace_back(stageIndex[i], std::vector<DecimatorPart::ChainPoint>());
				for (uint32_t node = part.chainHead[i]; node != NO_ID; node = part.chainPool[node].next)
					partChains[p].back().second.push_back(part.chainPool[node]);
			}
			part = DecimatorPart();
		});
		// an open edge has its face in one part, so no two parts name the same vertex
		for (PartChains& chains : partChains)
			for (auto& [vertex, chain] : chains)
				stage.chains.emplace(vertex, std::move(chain));
		partChains = std::vector<PartChains>();
		for (const std::vector<std::array<uint32_t, 3>>& throughs : partThrough)
			for (const std::array<uint32_t, 3>& through : throughs) {
				stage.throughPool.push_back({through[1], through[2], stage.throughHead[through[0]]});
				stage.throughHead[through[0]] = static_cast<uint32_t>(stage.throughPool.size() - 1);
			}
		partThrough = std::vector<std::vector<std::array<uint32_t, 3>>>();
		parts = std::vector<DecimatorPart>();
		vertexPart = std::vector<VIndex>();
		vertexSlot = std::vector<VIndex>();

		// 6. round 2: the faces within a few rings of a first-round border,
		// continued from the quadrics and bounds round 1 left. The outline of
		// the region is frozen; the border vertices lie inside it. Once round 1
		// leaves no more than one part's worth of faces the borders are a large
		// share of them, and the region is all that a border reaches. A large
		// region runs in chunks, and a last pass then takes the few rings
		// around the vertices the chunks had to share; where the passes share
		// a reference (kSharedShare), one in between takes those rings in
		// chunks of their own first and leaves the last one little.
		// Under the distance bound: the faces of the working input at each
		// vertex, which the reference of a chunk is gathered through.
		std::vector<FIndex> atStart, atFaces;
		if (distance && numSeeds > 0) {
			atStart.assign(numVertices + 1, 0);
			for (const Face& face : faces)
				for (int c = 0; c < 3; ++c)
					++atStart[face[c] + 1];
			for (size_t v = 0; v < numVertices; ++v)
				atStart[v + 1] += atStart[v];
			atFaces.resize(atStart[numVertices]);
			std::vector<FIndex> next(atStart.begin(), atStart.end() - 1);
			for (size_t f = 0; f < numFaces; ++f)
				for (int c = 0; c < 3; ++c)
					atFaces[next[faces[f][c]]++] = static_cast<FIndex>(f);
		}
		// The working input as the one reference of the chunks of the later
		// passes: built next to the chunks of the first, which gather theirs.
		std::optional<detail::SharedReference> shared;
		// what each face of the stage last ran in: its part, then its chunk
		std::vector<uint32_t> faceGroup(stage.faces.size());
		for (size_t p = 0; p < numParts; ++p)
			std::fill(faceGroup.begin() + faceBase[p], faceGroup.begin() + faceBase[p + 1], static_cast<uint32_t>(p));
		// distance bound: who holds each vertex of the working input as a pass begins
		std::vector<uint32_t> holderOf;
		// One pass over the region the seeds reach. True when it ran in chunks
		// that shared vertices: those are then the seeds of the next pass,
		// which the last one never leaves.
		const auto DecimateRegion = [&](bool first, bool last) {
			const size_t numStageVertices = stage.vertices.size(), numStageFaces = stage.faces.size();
			std::vector<uint8_t> reached(stage.seed);
			std::vector<uint8_t> inRegion(numStageFaces, 0);
			std::vector<FIndex> ring;
			const unsigned numRings = !first ? kJointRings : numStageFaces <= partFaces ? std::numeric_limits<unsigned>::max()
			                                                                            : kBorderRings;
			for (unsigned r = 0; r < numRings; ++r) {
				ring.clear();
				for (size_t f = 0; f < numStageFaces; ++f) {
					const Face& face = stage.faces[f];
					if (!inRegion[f] && (reached[face[0]] || reached[face[1]] || reached[face[2]]))
						ring.push_back(static_cast<FIndex>(f));
				}
				if (ring.empty())
					break;
				for (const FIndex f : ring) {
					inRegion[f] = 1;
					for (int c = 0; c < 3; ++c)
						reached[stage.faces[f][c]] = 1;
				}
			}
			// a region vertex with a face outside the region is on its outline
			std::vector<uint8_t>& outline = reached;
			std::fill(outline.begin(), outline.end(), uint8_t(0));
			for (size_t f = 0; f < numStageFaces; ++f)
				if (!inRegion[f])
					for (int c = 0; c < 3; ++c)
						outline[stage.faces[f][c]] = 1;
			// The region is decimated in chunks, in parallel, with the vertices two
			// chunks share frozen. A cut along a border would freeze what this
			// round is for, so the chunks of every pass but the last follow the
			// borders: the band along the border of two parts, or of two chunks
			// of the pass before, is named by the pair, and a chunk is a run of
			// whole bands. A seed takes the two lowest of its faces, and the name
			// spreads ring by ring from there. The last pass has islands around
			// the shared vertices, and a chunk is a run of islands that share no
			// free vertex. It all depends on the stage alone, so on no thread
			// count.
			std::vector<std::vector<FIndex>> chunks(1);
			for (size_t f = 0; f < numStageFaces; ++f)
				if (inRegion[f])
					chunks[0].push_back(static_cast<FIndex>(f));
			const size_t numPassFaces = chunks[0].size();
			numRegionFaces += numPassFaces;
			const size_t chunkFaces = !first && distance ? kDistanceJointFaces : std::max(partFaces / kChunkShare, kMinChunkFaces);
			std::vector<uint8_t> joint;
			if (numPassFaces >= 2 * chunkFaces) {
				const uint64_t unnamed = std::numeric_limits<uint64_t>::max();
				std::vector<uint64_t> faceName(numStageFaces, unnamed);
				if (!last) {
					std::vector<uint32_t> low(numStageVertices, NO_ID), high(numStageVertices, NO_ID);
					for (size_t f = 0; f < numStageFaces; ++f)
						for (int c = 0; c < 3; ++c) {
							const VIndex v = stage.faces[f][c];
							const uint32_t p = faceGroup[f];
							if (!stage.seed[v] || p == low[v] || p == high[v])
								continue;
							if (p < low[v]) {
								high[v] = low[v];
								low[v] = p;
							} else if (p < high[v]) {
								high[v] = p;
							}
						}
					std::vector<uint64_t> name(numStageVertices, unnamed);
					for (size_t v = 0; v < numStageVertices; ++v)
						if (high[v] != NO_ID)
							name[v] = (uint64_t(low[v]) << 32) | high[v];
					std::vector<std::pair<uint64_t, FIndex>> named;
					std::vector<FIndex> unnamedFaces(chunks[0]);
					while (!unnamedFaces.empty()) {
						named.clear();
						size_t left = 0;
						for (const FIndex f : unnamedFaces) {
							const Face& face = stage.faces[f];
							const uint64_t lowest = std::min({name[face[0]], name[face[1]], name[face[2]]});
							if (lowest != unnamed)
								named.emplace_back(lowest, f);
							else
								unnamedFaces[left++] = f;
						}
						if (named.empty())
							break;
						unnamedFaces.resize(left);
						for (const auto& [lowest, f] : named) {
							faceName[f] = lowest;
							for (int c = 0; c < 3; ++c)
								name[stage.faces[f][c]] = std::min(name[stage.faces[f][c]], lowest);
						}
					}
				} else {
					// an island is named by its first face
					std::vector<FIndex> island(numStageFaces), faceAt(numStageVertices, NO_ID);
					std::iota(island.begin(), island.end(), FIndex(0));
					const auto Find = [&](FIndex f) {
						while (island[f] != f)
							f = island[f] = island[island[f]];
						return f;
					};
					for (const FIndex f : chunks[0])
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
					for (const FIndex f : chunks[0])
						faceName[f] = Find(f);
				}
				std::vector<std::pair<uint64_t, FIndex>> ordered(numPassFaces);
				for (size_t i = 0; i < numPassFaces; ++i)
					ordered[i] = {faceName[chunks[0][i]], chunks[0][i]};
				std::sort(ordered.begin(), ordered.end());
				chunks.assign(1, {});
				for (size_t i = 0; i < numPassFaces; ++i) {
					if (chunks.back().size() >= chunkFaces && ordered[i].first != ordered[i - 1].first)
						chunks.emplace_back();
					chunks.back().push_back(ordered[i].second);
				}
				for (std::vector<FIndex>& chunk : chunks)
					std::sort(chunk.begin(), chunk.end());
				// a vertex of two chunks is on the outline of both, and a seed of
				// the next pass unless it is on the outline of the region too
				joint.assign(numStageVertices, 0);
				std::vector<uint32_t> chunkOf(numStageVertices, NO_ID);
				for (size_t k = 0; k < chunks.size(); ++k)
					for (const FIndex f : chunks[k])
						for (int c = 0; c < 3; ++c) {
							const VIndex v = stage.faces[f][c];
							if (chunkOf[v] == NO_ID)
								chunkOf[v] = static_cast<uint32_t>(k);
							else if (chunkOf[v] != k && !outline[v])
								joint[v] = outline[v] = 1;
						}
			}
			const bool chunked = !last && chunks.size() > 1;
#ifdef HALFMESH_TEST_HOOKS
			(first ? result.numChunks : result.numJointChunks) += static_cast<unsigned>(chunks.size());
#endif
			const size_t numChunks = chunks.size();
			const bool shares = shared && numChunks * numVertices <= kSharedEntries;
			bool prepares = distance && first && chunked && numVertices <= kSharedVertices && numStageFaces * kSharedShare <= numFaces;
#ifdef HALFMESH_TEST_HOOKS
			prepares = prepares && !params.gatherReferenceForTest;
			result.numSharedPasses += shares;
#endif
			// What a chunk is told of the mesh beyond its outline: who holds each
			// vertex of the working input as the pass begins, a face or the
			// vertex that sits on it, and the sides of the faces between two
			// frozen vertices, by which a chunk finds the face across its outline.
			struct Side
			{
				uint64_t key;
				FIndex face;
			};
			std::vector<Side> sides;
			std::vector<uint32_t> faceChunk;
			if (distance) {
				// (a chunk looks across the sides of its own faces only)
				std::vector<uint8_t> ofPass(numStageVertices, 0);
				for (const std::vector<FIndex>& chunk : chunks)
					for (const FIndex f : chunk)
						for (int c = 0; c < 3; ++c)
							ofPass[stage.faces[f][c]] = outline[stage.faces[f][c]];
				holderOf.assign(numVertices, NO_ID);
				for (size_t f = 0; f < numStageFaces; ++f) {
					const Face& face = stage.faces[f];
					for (int c = 0; c < 3; ++c) {
						if (stage.origin[face[c]] != NO_ID)
							holderOf[stage.origin[face[c]]] = DecimatorPart::kOnVertex | face[c];
						const VIndex a = face[c], b = face[(c + 1) % 3];
						if (ofPass[a] && ofPass[b])
							sides.push_back({(uint64_t(std::min(a, b)) << 32) | std::max(a, b), static_cast<FIndex>(f)});
					}
				}
				// (a vertex of the working input is in the list of one face, and
				// in none when a vertex sits on it)
				ParallelForPool(pool, numStageFaces, [&](size_t f) {
					for (VIndex r = stage.ownedHead[f]; r != NO_ID; r = ownedNext[r])
						holderOf[r] = static_cast<uint32_t>(f);
				});
				std::sort(sides.begin(), sides.end(), [](const Side& x, const Side& y) { return x.key != y.key ? x.key < y.key : x.face < y.face; });
				faceChunk.assign(numStageFaces, NO_ID);
				for (size_t k = 0; k < numChunks; ++k)
					for (const FIndex f : chunks[k])
						faceChunk[f] = static_cast<uint32_t>(k);
			}
			const auto TakeOutline = [&](DecimatorPart& part, size_t k) {
				part.handsOver = true;
				part.callerFaces = &stage.faces;
				part.callerVertices = &stage.vertices;
				part.callerFaceChunk = &faceChunk;
				part.callerFaceError = &stage.faceError;
				part.callerThroughHead = &stage.throughHead;
				part.callerThroughPool = &stage.throughPool;
				std::vector<DecimatorPart::OutlineEdge>& edges = part.outlineEdges;
				for (const FIndex f : chunks[k]) {
					const Face& face = stage.faces[f];
					for (int c = 0; c < 3; ++c) {
						const VIndex a = std::min(face[c], face[(c + 1) % 3]), b = std::max(face[c], face[(c + 1) % 3]);
						if (!outline[a] || !outline[b])
							continue;
						const uint64_t key = (uint64_t(a) << 32) | b;
						const auto first = std::lower_bound(sides.begin(), sides.end(), key, [](const Side& side, uint64_t at) { return side.key < at; });
						// (an edge of two faces: one more would be a pinch)
						if (sides.end() - first < 2 || first[1].key != key || (sides.end() - first > 2 && first[2].key == key))
							continue;
						const Side& other = first[0].face == f ? first[1] : first[0];
						if (faceChunk[other.face] != k)
							edges.push_back({a, b, f, other.face});
					}
				}
			};
			std::vector<DecimatorPart> regionParts(numChunks);
			std::vector<uint8_t> regionOk(numChunks, 0);
			// the edges on record at the faces of a chunk, in the indices of its reference
			const auto TakeThrough = [&stage](DecimatorPart& part, const auto& local) {
				part.throughHead.assign(part.faceId.size(), NO_ID);
				for (size_t i = 0; i < part.faceId.size(); ++i)
					for (uint32_t t = stage.throughHead[part.faceId[i]]; t != NO_ID; t = stage.throughPool[t].next) {
						part.throughPool.push_back({local(stage.throughPool[t].ra), local(stage.throughPool[t].rb), part.throughHead[i]});
						part.throughHead[i] = static_cast<uint32_t>(part.throughPool.size() - 1);
					}
			};
#ifdef HALFMESH_TEST_HOOKS
			if (distance)
				for (const std::vector<FIndex>& chunk : chunks)
					for (const FIndex f : chunk)
						for (uint32_t t = stage.throughHead[f]; t != NO_ID; t = stage.throughPool[t].next)
							++result.numThroughCarried;
#endif
			// the largest first: one long chunk started last would run alone
			std::vector<size_t> bySize(numChunks);
			std::iota(bySize.begin(), bySize.end(), size_t(0));
			std::stable_sort(bySize.begin(), bySize.end(), [&chunks](size_t a, size_t b) { return chunks[a].size() > chunks[b].size(); });
			// (the shared reference is the first job: what waits for a thread
			// behind it is the smallest chunk)
			ParallelForEach(pool, numChunks + (prepares ? 1 : 0), [&](size_t turn) {
				if (prepares && turn == 0) {
					shared.emplace();
					shared->mesh.vertices.assign(vertices.begin(), vertices.end());
					shared->mesh.faces.assign(faces.begin(), faces.end());
					shared->tolerance = &tolerance;
					shared->spent = &spent;
					shared->start = &atStart;
					shared->at = &atFaces;
					shared->ownedNext = &ownedNext;
					shared->holder = &holderOf;
					shared->wholeFaces = distance && params.wholeFaces;
					detail::PrepareSharedReference(*shared);
					return;
				}
				const size_t k = bySize[turn - (prepares ? 1 : 0)];
				DecimatorPart& part = regionParts[k];
				{
					IndexMap local(chunks[k].size());
					for (const FIndex f : chunks[k]) {
						Face face = stage.faces[f];
						for (int c = 0; c < 3; ++c) {
							bool added;
							const VIndex index = local.Emplace(face[c], static_cast<VIndex>(part.vertexId.size()), &added);
							if (added)
								part.vertexId.push_back(face[c]);
							face[c] = index;
						}
						part.faces.push_back(face);
						part.faceId.push_back(f);
					}
				}
				const size_t numLocal = part.vertexId.size();
				part.vertices.resize(numLocal);
				part.bound.resize(numLocal);
				part.quadrics.resize(distance ? 0 : numLocal);
				part.lines.resize(stage.lines.empty() ? 0 : numLocal);
				part.seed.resize(numLocal);
				part.moved.resize(numLocal);
				part.frozen.resize(numLocal);
				if (!stage.chains.empty())
					part.chainHead.assign(numLocal, NO_ID);
				for (size_t i = 0; i < numLocal; ++i) {
					const VIndex v = part.vertexId[i];
					part.vertices[i] = stage.vertices[v];
					part.bound[i] = stage.bound[v];
					if (!distance)
						part.quadrics[i] = stage.quadrics[v];
					if (!part.lines.empty())
						part.lines[i] = stage.lines[v];
					part.seed[i] = stage.seed[v];
					part.moved[i] = stage.origin[v] == NO_ID;
					part.frozen[i] = outline[v];
					const auto chain = stage.chains.find(v);
					if (chain == stage.chains.end())
						continue;
					for (size_t n = chain->second.size(); n-- > 0;) {
						part.chainPool.push_back(chain->second[n]);
						part.chainPool.back().next = part.chainHead[i];
						part.chainHead[i] = static_cast<uint32_t>(part.chainPool.size() - 1);
					}
				}
				SetOptions(part);
				if (shares) {
					// in the indices of the working input, as the stage has them
					part.shared = &*shared;
					part.refIndex.resize(numLocal);
					for (size_t i = 0; i < numLocal; ++i)
						part.refIndex[i] = stage.origin[part.vertexId[i]];
					part.ownedHead.resize(part.faceId.size());
					part.faceError.resize(part.faceId.size());
					for (size_t i = 0; i < part.faceId.size(); ++i) {
						part.ownedHead[i] = stage.ownedHead[part.faceId[i]];
						part.faceError[i] = stage.faceError[part.faceId[i]];
					}
					TakeThrough(part, [](VIndex id) { return id; });
					TakeOutline(part, k);
				} else if (distance) {
					// The reference of the chunk: the faces of the working input at
					// the vertices its faces stand for or still sit on, and at the
					// face each descends from, which lies near it also when it holds
					// no vertex; then two more rings, since a face is measured against
					// what lies next to it too. In the order of the working input.
					IndexSet refSet(numVertices);
					std::vector<VIndex> frontier;
					const auto Mark = [&](VIndex v) {
						if (refSet.Add(v))
							frontier.push_back(v);
					};
					for (size_t i = 0; i < numLocal; ++i)
						if (stage.origin[part.vertexId[i]] != NO_ID)
							Mark(stage.origin[part.vertexId[i]]);
					for (const FIndex f : part.faceId) {
						for (int c = 0; c < 3; ++c)
							Mark(faces[stage.faceOrigin[f]][c]);
						for (VIndex r = stage.ownedHead[f]; r != NO_ID; r = ownedNext[r])
							Mark(r);
					}
					// a face is listed by the first of its vertices to get here
					IndexSet listed(numFaces);
					std::vector<FIndex> taken;
					for (size_t ring = 0; ring < 3; ++ring) {
						// (the ends of the edges that pass over its faces: the
						// vertices alone, with a face each to come by)
						if (ring == 2)
							for (const FIndex f : part.faceId)
								for (uint32_t t = stage.throughHead[f]; t != NO_ID; t = stage.throughPool[t].next) {
									Mark(stage.throughPool[t].ra);
									Mark(stage.throughPool[t].rb);
								}
						taken.clear();
						for (const VIndex v : frontier)
							for (FIndex at = atStart[v]; at < atStart[v + 1]; ++at)
								if (listed.Add(atFaces[at]))
									taken.push_back(atFaces[at]);
						frontier.clear();
						for (const FIndex f : taken)
							for (int c = 0; c < 3; ++c)
								Mark(faces[f][c]);
					}
					// the vertices in the order the faces name them
					std::vector<VIndex> refGlobal, refOrder(refSet.Count(), NO_ID);
					refGlobal.reserve(refOrder.size());
					part.refFaces.reserve(listed.Count());
					const auto RefLocal = [&](VIndex v) { return refOrder[refSet.Rank(v)]; };
					listed.ForEach([&](FIndex f) {
						Face face = faces[f];
						for (int c = 0; c < 3; ++c) {
							VIndex& index = refOrder[refSet.Rank(face[c])];
							if (index == NO_ID) {
								index = static_cast<VIndex>(refGlobal.size());
								refGlobal.push_back(face[c]);
							}
							face[c] = index;
						}
						part.refFaces.push_back(face);
					});
					const size_t numRef = refGlobal.size();
					part.refId = refGlobal;
					part.refVertices.resize(numRef);
					part.refTolerance.resize(numRef);
					part.refSpent.resize(hasSpent ? numRef : 0);
					part.ownedNext.assign(numRef, NO_ID);
					for (size_t r = 0; r < numRef; ++r) {
						const VIndex v = refGlobal[r];
						part.refVertices[r] = vertices[v];
						part.refTolerance[r] = tolerance[v];
						if (hasSpent)
							part.refSpent[r] = spent[v];
					}
					part.refIndex.resize(numLocal);
					for (size_t i = 0; i < numLocal; ++i) {
						const VIndex origin = stage.origin[part.vertexId[i]];
						part.refIndex[i] = origin != NO_ID ? RefLocal(origin) : NO_ID;
					}
					part.ownedHead.resize(part.faceId.size());
					part.faceError.resize(part.faceId.size());
					for (size_t i = 0; i < part.faceId.size(); ++i) {
						// the list of the face, in the indices of this reference
						uint32_t head = NO_ID;
						for (VIndex r = stage.ownedHead[part.faceId[i]]; r != NO_ID; r = ownedNext[r]) {
							const uint32_t sample = RefLocal(r);
							part.ownedNext[sample] = head;
							head = sample;
						}
						part.ownedHead[i] = head;
						part.faceError[i] = stage.faceError[part.faceId[i]];
					}
					TakeThrough(part, [&RefLocal](VIndex id) { return RefLocal(id); });
					TakeOutline(part, k);
					part.refHolder.resize(numRef);
					for (size_t r = 0; r < numRef; ++r)
						part.refHolder[r] = holderOf[refGlobal[r]];
				} else if (hasSpent) {
					part.tolerance.resize(numLocal);
					part.spent.resize(numLocal);
					// a survivor of round 1 holds what it merged; the rows are those of the stage
					for (size_t i = 0; i < numLocal; ++i) {
						part.tolerance[i] = stage.tolerance[part.vertexId[i]];
						part.spent[i] = stage.spent[part.vertexId[i]];
					}
				}
				regionOk[k] = DecimatePart(part, true);
			});
			// What the chunks leave, in their order; a chunk the structure refused
			// stays as it was. A pass that ran in chunks is followed by another,
			// which continues from what each vertex and face holds now.
			std::vector<Face> regionFaces;
			std::vector<uint32_t> regionGroup;
			std::vector<FIndex> regionOrigin;
			std::vector<float> regionError;
			std::vector<VIndex> regionOwned;
			std::vector<uint32_t> regionThrough;
			// (a pass that no other follows leaves its lists unread)
			bool lists = chunked;
#ifdef HALFMESH_TEST_HOOKS
			lists = lists || params.checkEdgeRecordsForTest;
#endif
			std::vector<DecimatorPart::ChainPoint> chain;
			size_t numRefused = 0;
			for (size_t k = 0; k < numChunks; ++k) {
				DecimatorPart& part = regionParts[k];
				if (!regionOk[k]) {
					++numRefused;
					for (const FIndex f : chunks[k]) {
						regionFaces.push_back(stage.faces[f]);
						regionGroup.push_back(static_cast<uint32_t>(k));
						regionOrigin.push_back(stage.faceOrigin[f]);
						if (distance) {
							regionError.push_back(stage.faceError[f]);
							regionOwned.push_back(stage.ownedHead[f]);
							regionThrough.push_back(stage.throughHead[f]);
						}
					}
					continue;
				}
				maxRatio = std::max(maxRatio, part.maxRatio);
#ifdef HALFMESH_TEST_HOOKS
				result.numShortcuts += part.numShortcuts;
				result.numThroughEdges += part.numThrough;
				result.numTurnedFaces += part.numTurned;
				result.numWholeFaces += part.numWhole;
				result.numFollowedFaces += part.numFacesFollowed;
				result.numCutFaces += part.numFacesCut;
#endif
				// the survivors go back into the slots their ids name; an outline
				// vertex did not change, and may be there twice
				for (size_t i = 0; i < part.vertexId.size(); ++i) {
					const VIndex v = part.vertexId[i];
					// an outline vertex has faces on both sides: the larger error holds
					if (!part.error.empty())
						stage.error[v] = outline[v] ? std::max(stage.error[v], part.error[i]) : part.error[i];
					if (chunked && !part.chainHead.empty()) {
						// The open edge that leaves a vertex has its face in one
						// chunk, and its list only grows: the longer one is the
						// one that chunk left.
						chain.clear();
						for (uint32_t node = part.chainHead[i]; node != NO_ID; node = part.chainPool[node].next)
							chain.push_back(part.chainPool[node]);
						const auto held = stage.chains.find(v);
						if (chain.size() > (held == stage.chains.end() ? 0 : held->second.size()))
							stage.chains[v] = chain;
					}
					if (outline[v])
						continue;
					stage.vertices[v] = part.vertices[i];
					stage.bound[v] = part.bound[i];
					if (part.moved[i])
						stage.origin[v] = NO_ID;
					if (!chunked)
						continue;
					if (!distance)
						stage.quadrics[v] = part.quadrics[i];
					if (!stage.lines.empty())
						stage.lines[v] = part.lines[i];
					if (!stage.spent.empty()) {
						stage.tolerance[v] = part.tolerance[i];
						stage.spent[v] = part.spent[i];
					}
				}
				for (size_t i = 0; i < part.faces.size(); ++i) {
					const Face& face = part.faces[i];
					regionFaces.push_back(Face(part.vertexId[face[0]], part.vertexId[face[1]], part.vertexId[face[2]]));
					regionGroup.push_back(static_cast<uint32_t>(k));
					regionOrigin.push_back(stage.faceOrigin[part.faceId[i]]);
					if (!distance)
						continue;
					regionError.push_back(part.faceError[i]);
					// the list of the face, in the indices of the working input again
					VIndex head = shares && lists ? part.ownedHead[i] : VIndex(NO_ID);
					for (uint32_t r = lists && !shares ? part.ownedHead[i] : uint32_t(NO_ID); r != NO_ID; r = part.ownedNext[r]) {
						const VIndex id = part.refId[r];
						ownedNext[id] = head;
						head = id;
					}
					regionOwned.push_back(head);
					uint32_t through = NO_ID;
					for (uint32_t t = lists ? part.throughHead[i] : uint32_t(NO_ID); t != NO_ID; t = part.throughPool[t].next) {
						const DecimatorPart::Through& one = part.throughPool[t];
						stage.throughPool.push_back({shares ? one.ra : part.refId[one.ra], shares ? one.rb : part.refId[one.rb], through});
						through = static_cast<uint32_t>(stage.throughPool.size() - 1);
					}
					regionThrough.push_back(through);
				}
			}
			regionParts = std::vector<DecimatorPart>();
			if (numRefused > 0)
				REPORT_WARNING("Simplify: the half-edge structure refused {} of {} pieces of the region around the part borders; they are not decimated", numRefused, numChunks);
			{
				// faces: those outside the region, then the region's survivors
				size_t kept = 0;
				for (size_t f = 0; f < numStageFaces; ++f) {
					if (inRegion[f])
						continue;
					stage.faces[kept] = stage.faces[f];
					faceGroup[kept] = faceGroup[f];
					stage.faceOrigin[kept] = stage.faceOrigin[f];
					if (distance) {
						stage.faceError[kept] = stage.faceError[f];
						stage.ownedHead[kept] = stage.ownedHead[f];
						stage.throughHead[kept] = stage.throughHead[f];
					}
					++kept;
				}
				stage.faces.resize(kept + regionFaces.size());
				faceGroup.resize(kept + regionFaces.size());
				stage.faceOrigin.resize(kept + regionFaces.size());
				if (distance) {
					stage.faceError.resize(kept + regionFaces.size());
					stage.ownedHead.resize(kept + regionFaces.size());
					stage.throughHead.resize(kept + regionFaces.size());
				}
				for (size_t i = 0; i < regionFaces.size(); ++i) {
					stage.faces[kept + i] = regionFaces[i];
					faceGroup[kept + i] = regionGroup[i];
					stage.faceOrigin[kept + i] = regionOrigin[i];
					if (distance) {
						stage.faceError[kept + i] = regionError[i];
						stage.ownedHead[kept + i] = regionOwned[i];
						stage.throughHead[kept + i] = regionThrough[i];
					}
				}
			}
			if (!chunked)
				return false;
			bool any = false;
			for (size_t v = 0; v < numStageVertices; ++v) {
				stage.seed[v] = joint[v] && stage.bound[v] > 0;
				any = any || stage.seed[v];
			}
			return any;
		};
		if (numSeeds > 0 && DecimateRegion(true, false) && (!shared || DecimateRegion(false, false)))
			DecimateRegion(false, true);
#ifdef HALFMESH_TEST_HOOKS
		if (distance && params.checkEdgeRecordsForTest)
			result.numEdgePointsAdrift = EdgePointsAdrift(vertices, faces, tolerance, false, {}, {}, stage.vertices, stage.faces, stage.origin, stage.ownedHead, ownedNext, stage.throughHead, stage.throughPool);
#endif
		stage.chains.clear(); // nothing reads them after the last round
		shared.reset();
		atStart = std::vector<FIndex>();
		atFaces = std::vector<FIndex>();
		ownedNext = std::vector<VIndex>();
		stage.quadrics = std::vector<Quadric>();
		stage.lines = std::vector<Quadric>();
		secondsRound2 = Seconds(round2Start);
	}

	// 7. output: the vertices the faces still use, in stage order
	std::vector<VIndex> index(stage.vertices.size(), NO_ID);
	for (const Face& face : stage.faces)
		for (int c = 0; c < 3; ++c)
			index[face[c]] = 0;
	VIndex numOut = 0;
	for (VIndex& slot : index)
		if (slot != NO_ID)
			slot = numOut++;
	result.vertices.resize(numOut);
	result.vertexOrigins.resize(numOut);
	if (hasBound)
		result.vertexMaxError.resize(numOut);
	for (size_t v = 0; v < index.size(); ++v) {
		if (index[v] == NO_ID)
			continue;
		const VIndex out = index[v], origin = stage.origin[v];
		result.vertices[out] = stage.vertices[v];
		result.vertexOrigins[out] = origin == NO_ID ? NO_ID : Source(origin);
		// a vertex a mask locked holds its bound below zero; one that holds none
		// is where it was and takes back what the caller gave it
		if (hasBound) {
			const float held = stage.bound[v];
			result.vertexMaxError[out] = held < 0 ? -held : held > 0 || origin == NO_ID ? held
			                                                                            : CallerBound(origin);
		}
	}
	result.faces = std::move(stage.faces);
	for (Face& face : result.faces)
		face = Face(index[face[0]], index[face[1]], index[face[2]]);
	if (hasBound) {
		// the error spent, as a distance: what the vertex carried in when it has
		// not moved, then what this run measured at it or on its faces
		std::vector<float>& error = result.vertexError;
		error.assign(numOut, 0.f);
		for (size_t v = 0; v < index.size(); ++v) {
			if (index[v] == NO_ID)
				continue;
			if (hasSpent && stage.origin[v] != NO_ID)
				error[index[v]] = spent[stage.origin[v]];
			if (!distance && !stage.error.empty())
				error[index[v]] = std::max(error[index[v]], stage.error[v]);
		}
		if (distance && !stage.faceError.empty())
			for (size_t f = 0; f < result.faces.size(); ++f)
				for (int c = 0; c < 3; ++c)
					error[result.faces[f][c]] = std::max(error[result.faces[f][c]], stage.faceError[f]);
		for (float& value : error)
			value *= value;
		result.maxError = std::sqrt(maxRatio);
	}
	result.faceOrigins = std::move(stage.faceOrigin);
	if (!repaired.unchanged)
		for (FIndex& origin : result.faceOrigins)
			origin = FaceSource(origin);
	if (numParts > 1)
		REPORT_STATUS("Mesh decimated: {} -> {} faces in {} parts ({:.2f}s: partition {:.2f}, parts {:.2f}, borders {:.2f} over {} faces)",
		              inFaces.size(), result.faces.size(), numParts, Seconds(start), secondsPartition, secondsRound1, secondsRound2, numRegionFaces);
	else
		REPORT_STATUS("Mesh decimated: {} -> {} faces ({:.2f}s)", inFaces.size(), result.faces.size(), Seconds(start));
	return result;
}

} // namespace halfmesh
