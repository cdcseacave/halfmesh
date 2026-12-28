/*
* BorderRound.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The second round of a run in parts, in one or two passes. The first takes the
// faces around the part borders: in one piece, or in chunks that follow the
// borders and run in parallel. Only when it ran in chunks a last pass takes the
// faces around the vertices those chunks shared. Region, chunks and their order
// depend on the stage alone, so the result is the same for any thread count.

#include "BorderRound.h"
#include "DecimatePart.h"
#include "IndexUtils.h"
#include "ParallelFor.h"

#include <halfmesh/Util/Log.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

// rings of faces around a part border that the first pass may change
constexpr unsigned kBorderRings = 3;
// rings of faces around a vertex the chunks shared that the last pass may
// change: the faces of an edge at that vertex
constexpr unsigned kJointRings = 2;
// a chunk has this share of the faces of a part, and no fewer faces than this
constexpr unsigned kChunkShare = 12;
constexpr unsigned kMinChunkFaces = 1024;
// but in the last pass under the distance bound no fewer than this: a face
// there costs what many cost under the quadric bound
constexpr size_t kDistanceJointFaces = 256;
// Under the distance bound, where the first round left no more than one face in
// this many, a face stands for much of the input and a pass costs by its
// reference: the last pass is then run against the working input whole, in
// place of a reference gathered for each chunk. For an input of no more vertices
// than this, and in a pass of no more chunks than leaves this many entries
// between them: a chunk keeps a few per vertex of its reference.
constexpr size_t kSharedShare = 8;
constexpr size_t kSharedVertices = size_t(1) << 19;
constexpr size_t kSharedEntries = size_t(16) << 20;

// a part whose ids are those of the stage
struct Chunk
{
	DecimatorPart part;
	PartRun run;
};

// a face of the region with the name of what must stay in one chunk with it
typedef std::pair<uint64_t, FIndex> NamedFace;

struct Pass
{
	bool last{false};
	bool followed{false}; // by the last pass
	bool shares{false}; // the chunks run against the one shared reference
	std::vector<uint8_t> inRegion; // per face of the stage
	// Per vertex of the stage. `outline`: frozen, with faces in two chunks or
	// outside the region; `joint`: in two chunks and inside the region.
	std::vector<uint8_t> outline, joint;
	std::vector<Chunk> chunks;
	// distance bound: the chunk of each face of the stage, and the sides of its
	// faces that may lie between two chunks, sorted
	std::vector<uint32_t> faceChunk;
	std::vector<Side> sides;
};

class BorderRound
{
	public:
	BorderRound(const SimplifyInput& input, unsigned partFaces, BS::light_thread_pool& pool, Stage& stage, SimplifyArraysResult& result) :
	    input(input), partFaces(partFaces), pool(pool), stage(stage), result(result) {}

	// how many faces the passes took
	size_t Run()
	{
		if (std::find(stage.seed.begin(), stage.seed.end(), uint8_t(1)) == stage.seed.end())
			return 0;
		if (input.distance)
			facesAt = FacesAtVertices(input.vertices.size(), input.faces);
		if (RunPass(false))
			RunPass(true);
		return numRegionFaces;
	}

	private:
	// True when another pass has to follow, around the vertices that are the
	// seeds of the stage then.
	bool RunPass(bool last)
	{
		Pass pass;
		pass.last = last;
		CutChunks(pass, FindRegion(pass));
		const size_t numChunks = pass.chunks.size(), numVertices = input.vertices.size();
		pass.followed = !last && numChunks > 1;
		pass.shares = shared && numChunks * numVertices <= kSharedEntries;
		const bool prepares = input.distance && pass.followed && numVertices <= kSharedVertices && stage.faces.size() * kSharedShare <= input.faces.size();
		if (input.distance)
			LookAcross(pass);
#ifdef HALFMESH_TEST_HOOKS
		(last ? result.numJointChunks : result.numChunks) += static_cast<unsigned>(numChunks);
		result.numSharedPasses += pass.shares;
		if (input.distance)
			for (const Chunk& chunk : pass.chunks)
				for (const FIndex f : chunk.part.faceId)
					for (uint32_t t = stage.throughHead[f]; t != NO_ID; t = stage.throughPool[t].next)
						++result.numThroughCarried;
#endif
		// The largest first: one long chunk started last would run alone. The
		// shared reference before all: what waits for a thread behind it is the
		// smallest chunk. It is the job without one.
		std::vector<Chunk*> jobs;
		for (Chunk& chunk : pass.chunks)
			jobs.push_back(&chunk);
		std::stable_sort(jobs.begin(), jobs.end(), [](const Chunk* a, const Chunk* b) { return a->part.faceId.size() > b->part.faceId.size(); });
		if (prepares)
			jobs.insert(jobs.begin(), nullptr);
		ParallelForEach(pool, jobs.size(), [&](size_t i) {
			if (!jobs[i])
				return PrepareShared();
			BuildChunk(pass, jobs[i]->part);
			jobs[i]->run = DecimatePart(jobs[i]->part, false);
		});
		PutBack(pass);
		if (!pass.followed)
			return false;
		for (size_t v = 0; v < stage.seed.size(); ++v)
			stage.seed[v] = pass.joint[v] && stage.bound[v] > 0;
		return std::find(stage.seed.begin(), stage.seed.end(), uint8_t(1)) != stage.seed.end();
	}

	// The faces within a few rings of the seeds, and the outline of the region:
	// its vertices with a face outside.
	std::vector<FIndex> FindRegion(Pass& pass)
	{
		const size_t numFaces = stage.faces.size();
		pass.inRegion.assign(numFaces, 0);
		std::vector<uint8_t> reached(stage.seed);
		std::vector<FIndex> ring;
		const unsigned numRings = pass.last ? kJointRings : kBorderRings;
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
		pass.outline = std::move(reached);
		std::fill(pass.outline.begin(), pass.outline.end(), uint8_t(0));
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
	void CutChunks(Pass& pass, std::vector<FIndex> region)
	{
		const size_t chunkFaces = pass.last && input.distance ? kDistanceJointFaces : std::max(partFaces / kChunkShare, kMinChunkFaces);
		pass.chunks.resize(1);
		if (region.size() < 2 * chunkFaces) {
			pass.chunks[0].part.faceId = std::move(region);
			return;
		}
		std::vector<NamedFace> named = pass.last ? NameIslands(region, pass.outline) : NameBands(std::move(region));
		std::sort(named.begin(), named.end());
		for (size_t i = 0; i < named.size(); ++i) {
			if (pass.chunks.back().part.faceId.size() >= chunkFaces && named[i].first != named[i - 1].first)
				pass.chunks.emplace_back();
			pass.chunks.back().part.faceId.push_back(named[i].second);
		}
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

	// The last pass has islands around the shared vertices, which have no free
	// vertex in common; each is named by its first face.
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

	// What the chunks are told of the mesh beyond their outlines, as the pass
	// begins: who holds each vertex of the working input, a face or the vertex
	// that sits on it, and the sides by which a chunk finds the face across its
	// outline.
	void LookAcross(Pass& pass)
	{
		pass.faceChunk.assign(stage.faces.size(), NO_ID);
		// (a chunk looks across the sides of its own faces only)
		std::vector<uint8_t> frozen(stage.vertices.size(), 0);
		for (size_t k = 0; k < pass.chunks.size(); ++k)
			for (const FIndex f : pass.chunks[k].part.faceId) {
				pass.faceChunk[f] = static_cast<uint32_t>(k);
				for (int c = 0; c < 3; ++c)
					frozen[stage.faces[f][c]] = pass.outline[stage.faces[f][c]];
			}
		holderOf.assign(input.vertices.size(), NO_ID);
		for (size_t f = 0; f < stage.faces.size(); ++f) {
			const Face& face = stage.faces[f];
			for (uint32_t c = 0; c < 3; ++c) {
				const VIndex a = face[c], b = face[(c + 1) % 3];
				if (stage.origin[a] != NO_ID)
					holderOf[stage.origin[a]] = DecimatorPart::kOnVertex | a;
				if (frozen[a] && frozen[b])
					pass.sides.push_back({EdgeKey(a, b), static_cast<FIndex>(f), c});
			}
		}
		// (a vertex of the working input is in the list of one face, and in none
		// when a vertex sits on it)
		ParallelForPool(pool, stage.faces.size(), [this](size_t f) {
			for (VIndex r = stage.ownedHead[f]; r != NO_ID; r = stage.ownedNext[r])
				holderOf[r] = static_cast<uint32_t>(f);
		});
		std::sort(pass.sides.begin(), pass.sides.end());
	}

	// The working input as the one reference of the chunks of the last pass,
	// built next to the chunks of the first, which gather theirs.
	void PrepareShared()
	{
		shared.emplace();
		shared->mesh.vertices.assign(input.vertices.begin(), input.vertices.end());
		shared->mesh.faces.assign(input.faces.begin(), input.faces.end());
		shared->tolerance = &input.tolerance;
		shared->start = &facesAt.start;
		shared->at = &facesAt.at;
		shared->ownedNext = &stage.ownedNext;
		shared->holder = &holderOf;
		shared->wholeFaces = input.params.wholeFaces;
		PrepareSharedReference(*shared);
	}

	// The part of a chunk, from the ids of its faces.
	void BuildChunk(const Pass& pass, DecimatorPart& part) const
	{
		std::vector<uint32_t>& ids = part.vertexId;
		part.faces.resize(part.faceId.size());
		{
			IndexMap local(part.faceId.size());
			for (size_t i = 0; i < part.faces.size(); ++i)
				for (int c = 0; c < 3; ++c) {
					const VIndex v = stage.faces[part.faceId[i]][c];
					const auto [index, added] = local.Emplace(v, static_cast<VIndex>(ids.size()));
					if (added)
						ids.push_back(v);
					part.faces[i][c] = index;
				}
		}
		input.SetOptions(part);
		part.vertices = Gather(ids, stage.vertices);
		part.bound = Gather(ids, stage.bound);
		part.quadrics = Gather(ids, stage.quadrics);
		part.lines = Gather(ids, stage.lines);
		part.tolerance = Gather(ids, stage.tolerance);
		part.spent = Gather(ids, stage.spent);
		part.seed = Gather(ids, stage.seed);
		part.frozen = Gather(ids, pass.outline);
		part.moved.resize(ids.size());
		for (size_t i = 0; i < ids.size(); ++i)
			part.moved[i] = stage.origin[ids[i]] == NO_ID;
		TakeChains(part);
		if (!input.distance)
			return;
		part.faceError = Gather(part.faceId, stage.faceError);
		if (pass.shares) {
			// in the indices of the working input, as the stage has them
			part.shared = &*shared;
			part.refIndex = Gather(ids, stage.origin);
			part.ownedHead = Gather(part.faceId, stage.ownedHead);
			TakeThrough(part, [](VIndex v) { return v; });
		} else {
			GatherReference(part);
		}
		TakeOutline(pass, part);
	}

	void TakeChains(DecimatorPart& part) const
	{
		if (stage.chains.empty())
			return;
		part.chainHead.assign(part.vertexId.size(), NO_ID);
		for (size_t i = 0; i < part.vertexId.size(); ++i) {
			const auto chain = stage.chains.find(part.vertexId[i]);
			if (chain == stage.chains.end())
				continue;
			for (size_t n = chain->second.size(); n-- > 0;) {
				part.chainPool.push_back(chain->second[n]);
				part.chainPool.back().next = part.chainHead[i];
				part.chainHead[i] = static_cast<uint32_t>(part.chainPool.size() - 1);
			}
		}
	}

	// The edges on record at the faces of a chunk; `RefIndex` gives the index a
	// vertex of the working input has in its reference.
	template <class Fn>
	void TakeThrough(DecimatorPart& part, const Fn& RefIndex) const
	{
		part.throughHead.assign(part.faceId.size(), NO_ID);
		for (size_t i = 0; i < part.faceId.size(); ++i)
			for (uint32_t t = stage.throughHead[part.faceId[i]]; t != NO_ID; t = stage.throughPool[t].next) {
				part.throughPool.push_back({RefIndex(stage.throughPool[t].ra), RefIndex(stage.throughPool[t].rb), part.throughHead[i]});
				part.throughHead[i] = static_cast<uint32_t>(part.throughPool.size() - 1);
			}
	}

	// The reference of a chunk: the faces of the working input at the vertices
	// its faces stand for or still sit on, and at the face each descends from,
	// which lies near it also when it holds no vertex; then two more rings, since
	// a face is measured against what lies next to it too. In the order of the
	// working input.
	void GatherReference(DecimatorPart& part) const
	{
		IndexSet vertexSet(input.vertices.size()), faceSet(input.faces.size());
		std::vector<VIndex> frontier;
		const auto Mark = [&](VIndex v) {
			if (vertexSet.Add(v))
				frontier.push_back(v);
		};
		for (const VIndex v : part.vertexId)
			if (stage.origin[v] != NO_ID)
				Mark(stage.origin[v]);
		for (const FIndex f : part.faceId) {
			for (int c = 0; c < 3; ++c)
				Mark(input.faces[stage.faceOrigin[f]][c]);
			for (VIndex r = stage.ownedHead[f]; r != NO_ID; r = stage.ownedNext[r])
				Mark(r);
		}
		// a face comes with the first of its vertices to get here
		std::vector<FIndex> ring;
		for (int i = 0; i < 3; ++i) {
			// (the ends of the edges that pass over its faces: the vertices alone,
			// with a face each to come by)
			if (i == 2)
				for (const FIndex f : part.faceId)
					for (uint32_t t = stage.throughHead[f]; t != NO_ID; t = stage.throughPool[t].next) {
						Mark(stage.throughPool[t].ra);
						Mark(stage.throughPool[t].rb);
					}
			ring.clear();
			for (const VIndex v : frontier)
				for (uint32_t at = facesAt.start[v]; at < facesAt.start[v + 1]; ++at)
					if (faceSet.Add(facesAt.at[at]))
						ring.push_back(facesAt.at[at]);
			frontier.clear();
			for (const FIndex f : ring)
				for (int c = 0; c < 3; ++c)
					Mark(input.faces[f][c]);
		}
		// the vertices in the order the faces name them
		vertexSet.SetRanks();
		std::vector<uint32_t> refIndex(vertexSet.Size(), NO_ID); // by rank
		const auto RefIndex = [&](VIndex v) -> uint32_t& { return refIndex[vertexSet.Rank(v)]; };
		part.refId.reserve(vertexSet.Size());
		part.refFaces.reserve(faceSet.Size());
		faceSet.ForEach([&](FIndex f) {
			Face face = input.faces[f];
			for (int c = 0; c < 3; ++c) {
				uint32_t& index = RefIndex(face[c]);
				if (index == NO_ID) {
					index = static_cast<uint32_t>(part.refId.size());
					part.refId.push_back(face[c]);
				}
				face[c] = index;
			}
			part.refFaces.push_back(face);
		});
		part.refVertices = Gather(part.refId, input.vertices);
		part.refTolerance = Gather(part.refId, input.tolerance);
		part.refHolder = Gather(part.refId, holderOf);
		part.refIndex = Gather(part.vertexId, stage.origin);
		for (uint32_t& index : part.refIndex)
			if (index != NO_ID)
				index = RefIndex(index);
		part.ownedHead.assign(part.faceId.size(), NO_ID);
		part.ownedNext.assign(part.refId.size(), NO_ID);
		for (size_t i = 0; i < part.faceId.size(); ++i)
			for (VIndex r = stage.ownedHead[part.faceId[i]]; r != NO_ID; r = stage.ownedNext[r]) {
				const uint32_t held = RefIndex(r);
				part.ownedNext[held] = part.ownedHead[i];
				part.ownedHead[i] = held;
			}
		TakeThrough(part, RefIndex);
	}

	// The mesh beyond the outline of a chunk, and the edges it goes on across.
	void TakeOutline(const Pass& pass, DecimatorPart& part) const
	{
		part.handsOver = true;
		part.callerFaces = &stage.faces;
		part.callerVertices = &stage.vertices;
		part.callerFaceChunk = &pass.faceChunk;
		part.callerFaceError = &stage.faceError;
		part.callerThroughHead = &stage.throughHead;
		part.callerThroughPool = &stage.throughPool;
		for (const FIndex f : part.faceId)
			for (int c = 0; c < 3; ++c) {
				const VIndex a = stage.faces[f][c], b = stage.faces[f][(c + 1) % 3];
				if (!pass.outline[a] || !pass.outline[b])
					continue;
				const auto [first, end] = std::equal_range(pass.sides.begin(), pass.sides.end(), Side{EdgeKey(a, b), 0, 0}, [](const Side& x, const Side& y) { return x.key < y.key; });
				if (end - first != 2)
					continue; // an open edge, or a pinch
				const FIndex beyond = first[0].face == f ? first[1].face : first[0].face;
				if (pass.faceChunk[beyond] != pass.faceChunk[f])
					part.outlineEdges.push_back({std::min(a, b), std::max(a, b), f, beyond});
			}
	}

	// What the chunks leave, in their order, behind the faces outside the region;
	// a chunk the structure refused stays as it was.
	void PutBack(Pass& pass)
	{
		std::vector<StageFace> left;
		size_t numRefused = 0;
		for (size_t k = 0; k < pass.chunks.size(); ++k) {
			Chunk& chunk = pass.chunks[k];
			const size_t before = left.size();
			if (chunk.run.decimated) {
				CountRun(chunk.part, chunk.run, result);
				PutVertices(pass, chunk.part);
				PutFaces(pass, chunk.part, left);
			} else {
				++numRefused;
				for (const FIndex f : chunk.part.faceId)
					left.push_back(stage.GetFace(f));
			}
			for (size_t i = before; i < left.size(); ++i)
				left[i].group = static_cast<uint32_t>(k);
			chunk.part = DecimatorPart();
		}
		if (numRefused > 0)
			REPORT_WARNING("Simplify: the half-edge structure refused {} of {} pieces of the region around the part borders; they are not decimated", numRefused, pass.chunks.size());
		size_t kept = 0;
		for (size_t f = 0; f < pass.inRegion.size(); ++f)
			if (!pass.inRegion[f])
				stage.SetFace(kept++, stage.GetFace(f));
		stage.ResizeFaces(kept + left.size(), input.distance);
		for (size_t i = 0; i < left.size(); ++i)
			stage.SetFace(kept + i, left[i]);
	}

	// The survivors go back into the slots their ids name; an outline vertex did
	// not change, and may be there twice.
	void PutVertices(const Pass& pass, const DecimatorPart& part)
	{
		for (size_t i = 0; i < part.vertexId.size(); ++i) {
			const VIndex v = part.vertexId[i];
			// an outline vertex has faces on both sides: the larger error holds
			if (!part.error.empty())
				stage.error[v] = pass.outline[v] ? std::max(stage.error[v], part.error[i]) : part.error[i];
			if (pass.followed && !part.chainHead.empty()) {
				// The open edge that leaves a vertex has its face in one chunk,
				// and its list only grows: the longer one is the one that chunk
				// left.
				Stage::Chain chain = Stage::ChainOf(part, i);
				const auto held = stage.chains.find(v);
				if (chain.size() > (held == stage.chains.end() ? 0 : held->second.size()))
					stage.chains[v] = std::move(chain);
			}
			if (pass.outline[v])
				continue;
			stage.vertices[v] = part.vertices[i];
			stage.bound[v] = part.bound[i];
			if (part.moved[i])
				stage.origin[v] = NO_ID;
			if (!pass.followed)
				continue; // nothing reads the rest
			if (!input.distance) {
				stage.quadrics[v] = part.quadrics[i];
				stage.lines[v] = part.lines[i];
			}
			if (!stage.spent.empty()) {
				stage.tolerance[v] = part.tolerance[i];
				stage.spent[v] = part.spent[i];
			}
		}
	}

	void PutFaces(const Pass& pass, const DecimatorPart& part, std::vector<StageFace>& left)
	{
		bool lists = input.distance && pass.followed; // else nothing reads them
#ifdef HALFMESH_TEST_HOOKS
		lists = lists || (input.distance && input.params.checkEdgeRecordsForTest);
#endif
		const auto Global = [&](uint32_t r) { return pass.shares ? r : part.refId[r]; };
		for (size_t i = 0; i < part.faces.size(); ++i) {
			const Face& face = part.faces[i];
			StageFace row{Face(part.vertexId[face[0]], part.vertexId[face[1]], part.vertexId[face[2]]), stage.faceOrigin[part.faceId[i]], 0};
			if (input.distance)
				row.error = part.faceError[i];
			if (lists) {
				// (a shared reference is linked through the list of the stage)
				if (pass.shares)
					row.owned = part.ownedHead[i];
				else
					for (uint32_t r = part.ownedHead[i]; r != NO_ID; r = part.ownedNext[r]) {
						stage.ownedNext[part.refId[r]] = row.owned;
						row.owned = part.refId[r];
					}
				for (uint32_t t = part.throughHead[i]; t != NO_ID; t = part.throughPool[t].next) {
					stage.throughPool.push_back({Global(part.throughPool[t].ra), Global(part.throughPool[t].rb), row.through});
					row.through = static_cast<uint32_t>(stage.throughPool.size() - 1);
				}
			}
			left.push_back(row);
		}
	}

	const SimplifyInput& input;
	const unsigned partFaces;
	BS::light_thread_pool& pool;
	Stage& stage;
	SimplifyArraysResult& result;
	size_t numRegionFaces{0};
	// distance bound: the faces of the working input at each of its vertices,
	// who holds each as a pass begins, and the reference of the last pass
	FacesAtVertices facesAt;
	std::vector<uint32_t> holderOf;
	std::optional<SharedReference> shared;
};

} // namespace

void Stage::ResizeFaces(size_t numFaces, bool distance)
{
	faces.resize(numFaces);
	faceOrigin.resize(numFaces);
	faceGroup.resize(numFaces);
	if (!distance)
		return;
	faceError.resize(numFaces);
	ownedHead.resize(numFaces);
	throughHead.resize(numFaces);
}

StageFace Stage::GetFace(size_t f) const
{
	StageFace row{faces[f], faceOrigin[f], faceGroup[f]};
	if (!faceError.empty()) {
		row.error = faceError[f];
		row.owned = ownedHead[f];
		row.through = throughHead[f];
	}
	return row;
}

void Stage::SetFace(size_t f, const StageFace& row)
{
	faces[f] = row.face;
	faceOrigin[f] = row.origin;
	faceGroup[f] = row.group;
	if (!faceError.empty()) {
		faceError[f] = row.error;
		ownedHead[f] = row.owned;
		throughHead[f] = row.through;
	}
}

Stage::Chain Stage::ChainOf(const DecimatorPart& part, size_t v)
{
	Chain chain;
	for (uint32_t node = part.chainHead[v]; node != NO_ID; node = part.chainPool[node].next)
		chain.push_back(part.chainPool[node]);
	return chain;
}

size_t DecimateBorders(const SimplifyInput& input, unsigned partFaces, BS::light_thread_pool& pool, Stage& stage, SimplifyArraysResult& result)
{
	return BorderRound(input, partFaces, pool, stage, result).Run();
}

} // namespace detail
} // namespace halfmesh
