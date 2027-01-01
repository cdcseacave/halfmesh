/*
* Stage.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// A pass over a stage: the part of each chunk with the reference it needs, the
// chunks in parallel, and what they leave back in the stage. The chunks and their
// order are given, so the result is the same for any thread count.

#include "Stage.h"
#include "HeldOutline.h"
#include "ParallelFor.h"

#include <halfmesh/Util/Log.h>

#include <algorithm>
#include <utility>

namespace halfmesh {
namespace detail {

using math::NO_ID;

// Rings of faces around a part whose reference edges are followed: enough for most
// edges that cross its outline to be followed to their end.
static constexpr unsigned kHaloRings = 2;
// Rings of reference faces a part is given: at the vertices it stands for, and
// next to those, since a face is measured against what lies next to it too.
static constexpr unsigned kReferenceRings = 3;
// Where the mesh has no more than one face for this many of its reference, a face
// stands for much of that and a pass costs by its reference: the passes after are
// then run against the whole one, in place of one gathered for each chunk. For a
// reference of no more vertices than this, and in a pass of no more chunks than
// leaves this many entries between them: a chunk keeps a few per vertex of its
// reference.
static constexpr size_t kSharedShare = 8;
static constexpr size_t kSharedVertices = size_t(1) << 19;
static constexpr size_t kSharedEntries = size_t(16) << 20;

void StageRunner::Run(Pass& pass)
{
	Beyond beyond;
	bool prepares = false;
	if (reference) {
		LookAcross(pass, beyond);
		const size_t numVertices = reference->vertices.size();
		shares = shared && pass.chunks.size() * numVertices <= kSharedEntries;
		prepares = pass.followed && !shared && numVertices <= kSharedVertices && stage.faces.size() * kSharedShare <= reference->faces.size();
	}
#ifdef HALFMESH_TEST_HOOKS
	result.numSharedPasses += shares;
	if (reference)
		for (const Chunk& chunk : pass.chunks)
			for (const FIndex f : chunk.part.faceId)
				for ([[maybe_unused]] const EdgeLists::Edge& edge : stage.through[f])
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
		Chunk& chunk = *jobs[i];
		BuildChunk(pass, beyond, chunk.part);
		chunk.run = DecimatePart(chunk.part);
	});
	PutBack(pass);
	if (!pass.followed)
		return;
	stage.seed.resize(stage.vertices.size());
	for (size_t v = 0; v < stage.seed.size(); ++v)
		stage.seed[v] = pass.joint[v] && stage.bound[v] > 0;
}

// An edge that no part follows from end to end is held in spans by each part it
// comes near, and two parts may follow one edge over different faces: what each
// finds is kept at the faces around it too, so what it took for held is on record.
void StageRunner::RecordEdges(const std::vector<std::vector<FIndex>>& parts, const HeldOutline& outline, float knownRatio)
{
	ASSERT(std::all_of(stage.through.heads.begin(), stage.through.heads.end(), [](uint32_t head) { return head == NO_ID; }));
	const FacesAtVertices facesAt(stage.vertices.size(), stage.faces);
	// a ring of faces around those listed, behind them
	const auto AddRing = [&](std::vector<FIndex>& faces, IndexSet& taken) {
		for (size_t i = 0, count = faces.size(); i < count; ++i)
			for (int c = 0; c < 3; ++c)
				for (const FIndex f : facesAt[stage.faces[faces[i]][c]])
					if (taken.Add(f))
						faces.push_back(f);
	};
	struct Recorded
	{
		std::vector<FIndex> faces;
		std::vector<float> faceError;
		std::vector<std::pair<FIndex, std::pair<uint32_t, uint32_t>>> through;
		OutlineExits exits;
		float maxRatio{0};
	};
	std::vector<Recorded> recorded(parts.size());
	ParallelForEach(pool, parts.size(), [&](size_t p) {
		DecimatorPart part;
		part.faceId = parts[p];
		const size_t numOwn = parts[p].size();
		TakeFaces(part);
		const size_t numOwnVertices = part.vertexId.size();
		IndexSet taken(stage.faces.size());
		for (const FIndex f : part.faceId)
			taken.Add(f);
		for (unsigned ring = 0; ring < kHaloRings; ++ring)
			AddRing(part.faceId, taken);
		TakeFaces(part);
		part.frozen.resize(part.vertexId.size());
		for (size_t i = 0; i < part.vertexId.size(); ++i) {
			const std::span<const uint32_t> faces = facesAt[part.vertexId[i]];
			part.frozen[i] = stage.Frozen(part.vertexId[i]) || std::any_of(faces.begin(), faces.end(), [&](FIndex f) { return !taken.Has(f); });
		}
		GatherReference(part, numOwn, numOwnVertices);
		part.outline = &outline;
		part.maxRatio = knownRatio;
		Recorded& row = recorded[p];
		if (!RecordPart(part, row.exits))
			return;
		for (size_t i = 0; i < part.faceId.size(); ++i)
			for (const EdgeLists::Edge& edge : part.through[i])
				row.through.push_back({part.faceId[i], {part.RefName(edge.ra), part.RefName(edge.rb)}});
		row.faces = std::move(part.faceId);
		row.faceError = std::move(part.faceError);
		row.maxRatio = part.maxRatio;
	});
	for (Recorded& row : recorded) {
		for (size_t i = 0; i < row.faces.size(); ++i) {
			float& error = stage.faceError[row.faces[i]];
			error = std::max(error, row.faceError[i]);
		}
		for (const auto& [face, edge] : row.through) {
			if (!stage.through[face].Has(edge.first, edge.second))
				stage.through.Add(stage.through.heads[face], edge.first, edge.second);
		}
		stage.exits.merge(row.exits);
		result.maxError = std::max(result.maxError, std::sqrt(row.maxRatio));
		row = Recorded();
	}
#ifdef HALFMESH_TEST_HOOKS
	result.counters.numOutlineExits += stage.exits.size();
#endif
}

// What the chunks are told of the mesh beyond their outlines, as the pass
// begins: who holds each vertex of the reference, a face or the vertex
// that sits on it, and the sides by which a chunk finds the face across its
// outline.
void StageRunner::LookAcross(const Pass& pass, Beyond& beyond) const
{
	beyond.faceChunk.assign(stage.faces.size(), NO_ID);
	// (a chunk looks across the sides of its own faces only)
	std::vector<uint8_t> frozen(stage.vertices.size(), 0);
	for (size_t k = 0; k < pass.chunks.size(); ++k)
		for (const FIndex f : pass.chunks[k].part.faceId) {
			beyond.faceChunk[f] = static_cast<uint32_t>(k);
			for (int c = 0; c < 3; ++c)
				frozen[stage.faces[f][c]] = pass.outline[stage.faces[f][c]];
		}
	beyond.holder.assign(reference->vertices.size(), NO_ID);
	for (size_t f = 0; f < stage.faces.size(); ++f) {
		const Face& face = stage.faces[f];
		for (uint32_t c = 0; c < 3; ++c) {
			const VIndex a = face[c], b = face[(c + 1) % 3];
			if (stage.On(a) != NO_ID)
				beyond.holder[stage.On(a)] = kOnVertex | a;
			if (frozen[a] && frozen[b])
				beyond.sides.push_back({EdgeKey(a, b), static_cast<FIndex>(f), c});
		}
	}
	// (a vertex of the reference is in the list of one face, and in none
	// when a vertex sits on it)
	ParallelForPool(pool, stage.faces.size(), [this, &beyond](size_t f) {
		for (VIndex r = stage.ownedHead[f]; r != NO_ID; r = stage.ownedNext[r])
			beyond.holder[r] = static_cast<uint32_t>(f);
	});
	std::sort(beyond.sides.begin(), beyond.sides.end());
	beyond.around.emplace(Surroundings{stage.vertices, stage.faces, beyond.faceChunk, stage.faceError, stage.through, beyond.holder, stage.exits});
}

// The whole reference for the chunks of the passes after, which else gather one
// each, built next to the chunks of the pass before.
void StageRunner::PrepareShared()
{
	Mesh mesh;
	mesh.vertices.assign(reference->vertices.begin(), reference->vertices.end());
	mesh.faces.assign(reference->faces.begin(), reference->faces.end());
	shared.emplace(std::move(mesh), reference->tolerance, reference->facesAt, input.wholeFaces, stage.ownedNext);
}

// The vertices of the faces a part names, both with their rows; again after more
// faces are named behind those.
void StageRunner::TakeFaces(DecimatorPart& part) const
{
	std::vector<uint32_t>& ids = part.vertexId;
	ids.clear();
	part.faces.resize(part.faceId.size());
	IndexMap local(part.faceId.size());
	for (size_t i = 0; i < part.faces.size(); ++i)
		for (int c = 0; c < 3; ++c) {
			const VIndex v = stage.faces[part.faceId[i]][c];
			const auto [index, added] = local.Emplace(v, static_cast<VIndex>(ids.size()));
			if (added)
				ids.push_back(v);
			part.faces[i][c] = index;
		}
	part.vertices = Gather(ids, stage.vertices);
	part.faceError = Gather(part.faceId, stage.faceError);
}

// The part of a chunk, from the ids of its faces.
void StageRunner::BuildChunk(const Pass& pass, const Beyond& beyond, DecimatorPart& part) const
{
	TakeFaces(part);
	const std::vector<uint32_t>& ids = part.vertexId;
	input.SetOptions(part);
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
	if (!reference)
		return;
	if (shares) {
		part.reference = Kind();
		// in the indices of the reference, as the stage has them
		part.shared = &*shared;
		part.refIndex = Gather(ids, stage.on.empty() ? stage.origin : stage.on);
		part.ownedHead = Gather(part.faceId, stage.ownedHead);
		TakeThrough(part, [](VIndex v) { return v; });
	} else {
		GatherReference(part, part.faceId.size(), ids.size());
	}
	TakeOutline(pass, beyond, part);
}

void StageRunner::TakeChains(DecimatorPart& part) const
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
// vertex of the reference has in the one of the part. The lower end first, as
// DistanceBound::AddThrough keeps them, so that an edge is on record once.
template <class Fn>
void StageRunner::TakeThrough(DecimatorPart& part, const Fn& RefIndex) const
{
	part.through.Reset(part.faceId.size());
	for (size_t i = 0; i < part.faceId.size(); ++i)
		for (const EdgeLists::Edge& edge : stage.through[part.faceId[i]]) {
			uint32_t ra = RefIndex(edge.ra), rb = RefIndex(edge.rb);
			if (ra > rb)
				std::swap(ra, rb);
			part.through.Add(part.through.heads[i], ra, rb);
		}
}

// The reference of a part: the faces of it at the vertices the faces of the part
// stand for or still sit on, and at the face each descends from or that was under
// it, which lies near it also when it holds no vertex, with the rings around. In
// the order of the reference. By the first `numFaces` faces and their `numVertices` vertices alone;
// what others behind those hold is left out where it is not in there.
void StageRunner::GatherReference(DecimatorPart& part, size_t numFaces, size_t numVertices) const
{
	part.reference = Kind();
	const FacesAtVertices& facesAt = reference->facesAt;
	IndexSet vertexSet(reference->vertices.size()), faceSet(reference->faces.size());
	std::vector<uint32_t> frontier;
	const auto Mark = [&](uint32_t r) {
		if (vertexSet.Add(r))
			frontier.push_back(r);
	};
	const auto MarkUnder = [&](VIndex v) {
		if (!reference->under)
			return Mark(v);
		if (const uint32_t face = (*reference->under)[v]; face != NO_ID)
			for (int c = 0; c < 3; ++c)
				Mark(reference->faces[face][c]);
	};
	for (size_t i = 0; i < numVertices; ++i)
		if (stage.On(part.vertexId[i]) != NO_ID)
			Mark(stage.On(part.vertexId[i]));
	for (size_t i = 0; i < numFaces; ++i) {
		const FIndex f = part.faceId[i];
		for (int c = 0; c < 3; ++c)
			MarkUnder(input.faces[stage.faceOrigin[f]][c]);
		for (uint32_t r = stage.ownedHead[f]; r != NO_ID; r = stage.ownedNext[r])
			Mark(r);
	}
	// a face comes with the first of its vertices to get here
	std::vector<uint32_t> ring;
	for (unsigned i = 0; i < kReferenceRings; ++i) {
		// (the ends of the edges that pass over its faces: the vertices alone,
		// with a face each to come by)
		if (i == kReferenceRings - 1)
			for (size_t f = 0; f < numFaces; ++f)
				for (const EdgeLists::Edge& edge : stage.through[part.faceId[f]]) {
					Mark(edge.ra);
					Mark(edge.rb);
				}
		ring.clear();
		for (const uint32_t r : frontier)
			for (const uint32_t f : facesAt[r])
				if (faceSet.Add(f))
					ring.push_back(f);
		frontier.clear();
		for (const uint32_t f : ring)
			for (int c = 0; c < 3; ++c)
				Mark(reference->faces[f][c]);
	}
	// the vertices in the order the faces name them
	vertexSet.SetRanks();
	std::vector<uint32_t> refIndex(vertexSet.Size(), NO_ID); // by rank
	const auto RefIndex = [&](uint32_t r) -> uint32_t& { return refIndex[vertexSet.Rank(r)]; };
	part.refId.reserve(vertexSet.Size());
	part.refFaces.reserve(faceSet.Size());
	faceSet.ForEach([&](uint32_t f) {
		Face face = reference->faces[f];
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
	part.refVertices = Gather(part.refId, reference->vertices);
	part.refTolerance = Gather(part.refId, reference->tolerance);
	part.refIndex.resize(part.vertexId.size());
	for (size_t i = 0; i < part.refIndex.size(); ++i) {
		const uint32_t r = stage.On(part.vertexId[i]);
		part.refIndex[i] = r != NO_ID && vertexSet.Has(r) ? RefIndex(r) : NO_ID;
	}
	part.ownedHead.assign(part.faceId.size(), NO_ID);
	part.ownedNext.assign(part.refId.size(), NO_ID);
	for (size_t i = 0; i < part.faceId.size(); ++i)
		for (uint32_t r = stage.ownedHead[part.faceId[i]]; r != NO_ID; r = stage.ownedNext[r]) {
			if (i >= numFaces && !vertexSet.Has(r))
				continue;
			const uint32_t held = RefIndex(r);
			part.ownedNext[held] = part.ownedHead[i];
			part.ownedHead[i] = held;
		}
	TakeThrough(part, RefIndex);
}

// The mesh around a chunk, and the edges of its outline where that goes on.
void StageRunner::TakeOutline(const Pass& pass, const Beyond& beyond, DecimatorPart& part) const
{
	part.around = &*beyond.around;
	for (const FIndex f : part.faceId)
		for (int c = 0; c < 3; ++c) {
			const VIndex a = stage.faces[f][c], b = stage.faces[f][(c + 1) % 3];
			if (!pass.outline[a] || !pass.outline[b])
				continue;
			const auto [first, end] = std::equal_range(beyond.sides.begin(), beyond.sides.end(), Side{EdgeKey(a, b), 0, 0}, [](const Side& x, const Side& y) { return x.key < y.key; });
			if (end - first != 2)
				continue; // an open edge, or a pinch
			const FIndex across = first[0].face == f ? first[1].face : first[0].face;
			if (beyond.faceChunk[across] != beyond.faceChunk[f])
				part.outlineEdges.push_back({std::min(a, b), std::max(a, b), f, across});
		}
}

// What the chunks leave, in their order, behind the faces outside the region;
// a chunk the structure refused stays as it was.
void StageRunner::PutBack(Pass& pass)
{
	std::vector<StageFace> left;
	size_t numRefused = 0;
	for (size_t k = 0; k < pass.chunks.size(); ++k) {
		Chunk& chunk = pass.chunks[k];
		const size_t before = left.size();
		if (chunk.run.decimated) {
			CountRun(chunk.part, result);
			PutVertices(pass, chunk.part);
			PutFaces(pass, chunk.part, left);
		} else {
			numRefused += !chunk.run.bare;
			for (const FIndex f : chunk.part.faceId)
				left.push_back(stage.GetFace(f));
		}
		for (size_t i = before; i < left.size(); ++i)
			left[i].group = static_cast<uint32_t>(k);
		chunk.part = DecimatorPart();
	}
	if (numRefused > 0)
		REPORT_WARNING("Simplify: the half-edge structure refused {} of {} pieces; they are not decimated", numRefused, pass.chunks.size());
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
void StageRunner::PutVertices(const Pass& pass, const DecimatorPart& part)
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
		if (part.moved[i]) {
			stage.origin[v] = NO_ID;
			if (!stage.on.empty())
				stage.on[v] = NO_ID;
		}
		if (!pass.followed)
			continue; // nothing reads the rest
		if (!input.distance) {
			stage.quadrics[v] = part.quadrics[i];
			stage.lines[v] = part.lines[i];
		}
		if (!stage.tolerance.empty())
			stage.tolerance[v] = part.tolerance[i];
		if (!stage.spent.empty())
			stage.spent[v] = part.spent[i];
	}
}

void StageRunner::PutFaces(const Pass& pass, const DecimatorPart& part, std::vector<StageFace>& left)
{
	bool lists = input.distance && pass.followed; // else nothing reads them
#ifdef HALFMESH_TEST_HOOKS
	lists = lists || (input.distance && input.params.checkEdgeRecordsForTest);
#endif
	for (size_t i = 0; i < part.faces.size(); ++i) {
		const Face& face = part.faces[i];
		StageFace row{Face(part.vertexId[face[0]], part.vertexId[face[1]], part.vertexId[face[2]]), stage.faceOrigin[part.faceId[i]], 0};
		if (input.distance)
			row.error = part.faceError[i];
		if (lists) {
			// (a shared reference is linked through the list of the stage)
			if (part.shared)
				row.owned = part.ownedHead[i];
			else
				for (uint32_t r = part.ownedHead[i]; r != NO_ID; r = part.ownedNext[r]) {
					stage.ownedNext[part.RefName(r)] = row.owned;
					row.owned = part.RefName(r);
				}
			for (const EdgeLists::Edge& edge : part.through[i])
				stage.through.Add(row.through, part.RefName(edge.ra), part.RefName(edge.rb));
		}
		left.push_back(row);
	}
}

void Stage::ResizeFaces(size_t numFaces, bool distance)
{
	faces.resize(numFaces);
	faceOrigin.resize(numFaces);
	faceGroup.resize(numFaces);
	if (!distance)
		return;
	faceError.resize(numFaces);
	ownedHead.resize(numFaces);
	through.heads.resize(numFaces);
}

StageFace Stage::GetFace(size_t f) const
{
	StageFace row{faces[f], faceOrigin[f], faceGroup[f]};
	if (!faceError.empty()) {
		row.error = faceError[f];
		row.owned = ownedHead[f];
		row.through = through.heads[f];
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
		through.heads[f] = row.through;
	}
}

Stage::Chain Stage::ChainOf(const DecimatorPart& part, size_t v)
{
	Chain chain;
	for (uint32_t node = part.chainHead[v]; node != NO_ID; node = part.chainPool[node].next)
		chain.push_back(part.chainPool[node]);
	return chain;
}

} // namespace detail
} // namespace halfmesh
