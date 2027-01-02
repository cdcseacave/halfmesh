/*
* GpuDecimator.cu
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuDecimator.h"
#include "GpuCollapse.cuh"
#include "GpuPiece.cuh"
#include "GpuReference.cuh"

#include <algorithm>
#include <bit>

namespace halfmesh {
namespace gpu {

namespace {

constexpr float kPi = 3.14159265f;
constexpr int kPicks = 3; // times a round looks for edges beside those it has
// The rounds end at one with fewer candidates than a share of the faces and also than a
// share of the largest round: where the costs rise all the way across a mesh, or most of
// it is locked, every round has few.
constexpr size_t kFewest = 1024, kFewestOfMost = 64;

class Decimation
{
	public:
	explicit Decimation(const DecimateInput& input) :
	    options(input) {}

	bool Load();
	bool Empty() const { return numFaces == 0; }
	void Run();
	void Write(DecimateOutput& output);

	// the steps of these; public only for the kernels defined in them
	void Renew();
	void Pick();
	bool Round();
	uint32_t BuildFans(uint32_t count, State which);
	void TryPlan(int number, uint32_t count, uint32_t numRuns);
	void ResizePieces(size_t size);
	void RewritePieces(uint32_t count, uint32_t numRuns);
	void Commit(uint32_t count);
	void CompactPieces(const uint32_t* toFace);
	void Compact();
	void Measure(DecimateOutput& output);
#ifdef HALFMESH_TEST_HOOKS
	void CountFaults();
#endif

	private:
	Reference InputView() const { return options.numRefFaces ? given.View() : Reference{surface.View(), inputAt.Data(), {}, 0, false, 0}; }
	Current View() const { return {{vertex.Data(), twin.Data(), leaving.Data()}, at.Data(), planes.Data(), lines.Data(), open.Data(), merged.Data(), dirty.Data(), home.Data(), origin.Data(), faceOrigin.Data(), cost.Data(), owner.Data(), lowest.Data(), lowestAround.Data(), taken.Data(), next.Data()}; }
	Candidates CandidateView() const { return {edge.Data(), state.Data(), target.Data(), firstTriangle.Data(), firstSpoke.Data(), triangles.Data(), spokeFrom.Data(), spokeOf.Data(), spokeHome.Data()}; }
	Pieces PieceView() const { return {pieceEdge.Data(), pieceHolder.Data(), pieceFrom.Data(), pieceTo.Data(), pieceBefore.Data(), pieceAfter.Data()}; }

	const DecimateInput& options;
	Scratch scratch;
	size_t numVertices{0}, numFaces{0}, numPieces{0}, numLive{0}, mostTried{0};
	unsigned holesClosed{0}, componentsRemoved{0};
#ifdef HALFMESH_TEST_HOOKS
	unsigned numRounds{0};
	size_t numFaults{0};
#endif

	Surface surface; // the input
	Array<float4> inputAt;
	GivenReference given;

	Array<uint32_t> vertex, twin, leaving, home, origin, faceOrigin, owner;
	Array<float4> at;
	Array<Form> planes, lines;
	Array<uint8_t> open, merged, dirty, taken, next;
	Array<float> cost, errors;
	Array<unsigned long long> lowest, lowestAround;

	Array<uint32_t> pieceEdge, pieceHolder, pieceBefore, pieceAfter;
	Array<float> pieceFrom, pieceTo;

	// of one round
	Array<uint32_t> edge, firstTriangle, firstSpoke, spokeFrom, spokeOf, spokeHome, runs, runCount, runLength, runFirst, runSecond, moreFirst, dirtyList;
	Array<uint8_t> state;
	Array<float4> target;
	Array<Triangle> triangles;
	Array<float> runOver;
};

bool Decimation::Load()
{
	surface.Load(scratch, options);
	if (!options.repair && surface.numSplit + surface.numDropped + surface.numDroppedFaces > 0)
		return false;
	if (options.closeHoles)
		holesClosed = CloseHoles(scratch, options, surface);
	if (options.minFaces > 0 || options.minArea > 0)
		componentsRemoved = RemoveSmallComponents(scratch, options, surface);
	surface.Finish(scratch, options);
	numVertices = surface.numVertices;
	numFaces = numLive = surface.numFaces;
	if (numFaces == 0)
		return true;

	home.Resize(numVertices);
	if (options.numRefFaces) {
		given.Load(scratch, options, surface);
		given.Place(scratch, surface, home.Data());
		numPieces = given.Hold(scratch, surface, home.Data(), {pieceEdge, pieceHolder, pieceFrom, pieceTo, pieceBefore, pieceAfter});
	}
	at.Swap(surface.at);
	origin.Swap(surface.source);
	if (!options.numRefFaces) {
		inputAt.Resize(numVertices);
		const float* limit = surface.tolerance.Data();
		const float4* from = at.Data();
		float4* to = inputAt.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) { to[v] = {from[v].x, from[v].y, from[v].z, kShare * sqrtf(limit[v])}; });
	}
	surface.tolerance.Free();
	const size_t numHalfEdges = 3 * numFaces;
	vertex.Resize(numHalfEdges);
	twin.Resize(numHalfEdges);
	cost.Resize(numHalfEdges);
	leaving.Swap(surface.leaving);
	planes.Resize(numVertices);
	lines.Resize(numVertices);
	open.Resize(numVertices);
	merged.Resize(numVertices);
	dirty.Resize(numVertices);
	lowest.Resize(numVertices);
	lowestAround.Resize(numVertices);
	taken.Resize(numVertices);
	next.Resize(numVertices);
	faceOrigin.Resize(numFaces);
	owner.Resize(numFaces);
	const Connectivity from = surface.View();
	const Current now = View();
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		now.mesh.vertex[h] = from.vertex[h];
		now.mesh.twin[h] = from.twin[h];
		now.cost[h] = kNever;
	});
	const bool against = options.numRefFaces > 0;
	const uint32_t* faceSource = surface.faceSource.Size() ? surface.faceSource.Data() : nullptr;
	ForEach(numVertices, [=] __device__(uint32_t v) {
		now.dirty[v] = 1;
		now.next[v] = now.merged[v] = 0;
		if (!against)
			now.home[v] = now.mesh.leaving[v] / 3;
		else if (now.home[v] == kNone)
			now.at[v].w = 0; // what the reference does not reach stays
	});
	ForEach(numFaces, [=] __device__(uint32_t f) {
		now.faceOrigin[f] = faceSource ? faceSource[f] : f;
		now.owner[f] = kNone;
	});
	surface.faceSource.Free();
	if (against) {
		surface.vertex.Free();
		surface.twin.Free();
		return true;
	}
	const Reference input = InputView();
	numPieces = Select(scratch, numHalfEdges, pieceEdge, [=] __device__(uint32_t h) { return input.mesh.twin[h] > h; });
	const size_t numEdges = numPieces;
	ResizePieces(numEdges + numEdges / 2); // about what the first rounds need
	ResizePieces(numEdges);
	const Pieces pieces = PieceView();
	ForEach(numPieces, [=] __device__(uint32_t i) {
		pieces.holder[i] = pieces.edge[i];
		pieces.from[i] = 0;
		pieces.to[i] = 1;
		pieces.before[i] = pieces.after[i] = kNone;
	});
	return true;
}

// the quadrics of the vertices whose faces changed, and the costs of their edges
void Decimation::Renew()
{
	const Current now = View();
	const float weight = options.regularize;
	const uint32_t count = Select(scratch, numVertices, dirtyList, [=] __device__(uint32_t v) { return now.dirty[v] != 0; });
	const uint32_t* list = dirtyList.Data();
	ForEach(count, [=] __device__(uint32_t i) {
		Shape(now, list[i]);
		if (weight > 0)
			Regularize(now, list[i], weight);
	});
	ForEach(count, [=] __device__(uint32_t i) {
		const uint32_t v = list[i];
		const auto Cost = [&](uint32_t h) {
			const uint32_t stands = now.mesh.EdgeOf(h);
			const uint32_t other = now.mesh.twin[stands];
			if (other != kNone)
				now.cost[other] = kNever;
			now.cost[stands] = CostOf(now, stands);
		};
		now.mesh.Around(now.mesh.leaving[v], [&](uint32_t h) {
			Cost(h);
			if (now.mesh.twin[Previous(h)] == kNone)
				Cost(Previous(h));
		});
		now.dirty[v] = 0;
	});
}

// Takes every edge that is the next among all that share a face with one of its
// faces, and leaves those out from then on.
void Decimation::Pick()
{
	const Current now = View();
	const size_t numHalfEdges = 3 * numFaces;
	ForEach(numVertices, [=] __device__(uint32_t v) {
		if (now.taken[v] != 1)
			now.lowest[v] = ~0ull;
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		if (now.cost[h] == kNever)
			return;
		const uint32_t a = now.mesh.vertex[h], b = now.mesh.Head(h);
		if (now.taken[a] || now.taken[b])
			return;
		const unsigned long long key = KeyOf(now.cost[h], h);
		atomicMin(&now.lowest[a], key);
		atomicMin(&now.lowest[b], key);
	});
	ForEach(numVertices, [=] __device__(uint32_t v) { now.lowestAround[v] = now.taken[v] ? ~0ull : now.lowest[v]; });
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		const uint32_t a = now.mesh.vertex[h];
		if (a == kNone)
			return;
		const uint32_t b = now.mesh.Head(h);
		if (now.taken[a] || now.taken[b])
			return;
		if (now.lowest[b] < now.lowestAround[a])
			atomicMin(&now.lowestAround[a], now.lowest[b]);
		if (now.lowest[a] < now.lowestAround[b])
			atomicMin(&now.lowestAround[b], now.lowest[a]);
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		if (now.cost[h] == kNever)
			return;
		const uint32_t a = now.mesh.vertex[h], b = now.mesh.Head(h);
		const unsigned long long key = KeyOf(now.cost[h], h);
		if (!now.taken[a] && !now.taken[b] && now.lowestAround[a] == key && now.lowestAround[b] == key)
			now.next[a] = now.next[b] = 1;
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		const uint32_t a = now.mesh.vertex[h];
		if (a == kNone)
			return;
		const uint32_t b = now.mesh.Head(h);
		if (now.next[a] && !now.next[b])
			now.taken[b] = 2;
		if (now.next[b] && !now.next[a])
			now.taken[a] = 2;
	});
	ForEach(numVertices, [=] __device__(uint32_t v) {
		if (now.next[v])
			now.taken[v] = 1;
		now.next[v] = 0;
	});
}

bool Decimation::Round()
{
	Renew();
	const Current now = View();
	const size_t numHalfEdges = 3 * numFaces;
	ForEach(numVertices, [=] __device__(uint32_t v) { now.taken[v] = 0; });
	for (int pick = 0; pick < kPicks; ++pick)
		Pick();
	const uint32_t count = Select(scratch, numHalfEdges, edge, [=] __device__(uint32_t h) {
		return now.cost[h] != kNever && now.taken[now.mesh.vertex[h]] == 1 && now.taken[now.mesh.Head(h)] == 1 && now.lowest[now.mesh.vertex[h]] == KeyOf(now.cost[h], h);
	});
	mostTried = std::max<size_t>(mostTried, count);
	if (count <= std::min(numLive / kFewest, mostTried / kFewestOfMost))
		return false;

	state.Resize(count);
	target.Resize(count);
	firstTriangle.Resize(count + 1);
	firstSpoke.Resize(count + 1);
	const Candidates all = CandidateView();
	ForEach(count, [=] __device__(uint32_t i) {
		const uint32_t h = all.edge[i];
		Fan fan0, fan1;
		now.mesh.Gather(now.mesh.vertex[h], fan0);
		now.mesh.Gather(now.mesh.Head(h), fan1);
		all.state[i] = Connects(now, h, fan0, fan1) ? kWaits : kFails;
		if (all.state[i] != kWaits)
			return;
		for (const Fan* fan : {&fan0, &fan1})
			for (int k = 0; k < fan->size; ++k)
				now.owner[fan->out[k] / 3] = i;
	});

	const Pieces pieces = PieceView();
	const uint32_t numRuns = Select(scratch, numPieces, runs, [=] __device__(uint32_t i) {
		if (pieces.holder[i] == kNone)
			return false;
		const uint32_t own = now.owner[pieces.Face(i)];
		return own != kNone && (pieces.before[i] == kNone || now.owner[pieces.Face(pieces.before[i])] != own);
	});
	runCount.Resize(numRuns);
	runLength.Resize(numRuns);
	runFirst.Resize(numRuns);
	runSecond.Resize(numRuns);
	runOver.Resize(numRuns);
	for (int number = 0; number < 3; ++number)
		TryPlan(number, count, numRuns);
	RewritePieces(count, numRuns);
	Commit(count);
#ifdef HALFMESH_TEST_HOOKS
	++numRounds;
#endif
	return true;
}

// The faces around the survivor and its new edges, for the candidates in a state,
// each by its plan. Returns the number of edges.
uint32_t Decimation::BuildFans(uint32_t count, State which)
{
	const Current now = View();
	{
		const Candidates all = CandidateView();
		ForEach(count, [=] __device__(uint32_t i) {
			all.firstTriangle[i] = all.firstSpoke[i] = 0;
			if (all.state[i] != which)
				return;
			const Plan plan = all.PlanAt(now.mesh, i);
			Fan fan0, fan1;
			now.mesh.Gather(plan.v0, fan0);
			now.mesh.Gather(plan.v1, fan1);
			uint32_t faces = 0, spokes = 0;
			EachNew(now, all.edge[i], plan, fan0, fan1, [&](uint32_t) { ++faces; }, [&](uint32_t) { ++spokes; });
			all.firstTriangle[i] = faces;
			all.firstSpoke[i] = spokes;
		});
	}
	triangles.Resize(Offsets(scratch, firstTriangle.Data(), count));
	const uint32_t totalSpokes = Offsets(scratch, firstSpoke.Data(), count);
	spokeFrom.Resize(totalSpokes);
	spokeOf.Resize(totalSpokes);
	spokeHome.Resize(totalSpokes);
	const Candidates all = CandidateView();
	ForEach(count, [=] __device__(uint32_t i) {
		if (all.state[i] != which)
			return;
		const uint32_t h = all.edge[i];
		const Plan plan = all.PlanAt(now.mesh, i);
		Fan fan0, fan1;
		now.mesh.Gather(plan.v0, fan0);
		now.mesh.Gather(plan.v1, fan1);
		uint32_t triangle = all.firstTriangle[i], spoke = all.firstSpoke[i];
		EachNew(now, h, plan, fan0, fan1, [&](uint32_t out) {
			Triangle& entry = all.triangles[triangle++];
			entry.face = out / 3;
			for (int c = 0; c < 3; ++c) {
				const uint32_t v = now.mesh.vertex[3 * entry.face + c];
				entry.corner[c] = v == plan.v0 || v == plan.v1 ? plan.to : Xyz(now.at[v]);
			} }, [&](uint32_t v) {
			all.spokeFrom[spoke] = v;
			all.spokeOf[spoke++] = i; });
	});
	return totalSpokes;
}

// Tests the candidates that wait by one of their plans.
void Decimation::TryPlan(int number, uint32_t count, uint32_t numRuns)
{
	const Current now = View();
	const Reference input = InputView();
	const Pieces pieces = PieceView();
	// (with no limit a face still does not turn over)
	const float cosTurn = options.maxNormalChange > 0 ? cosf(options.maxNormalChange * kPi / 180) : 0.f;
	const float cosAngle = options.minAngle > 0 ? cosf(options.minAngle * kPi / 180) : 2.f;
	{
		const Candidates all = CandidateView();
		ForEach(count, [=] __device__(uint32_t i) {
			Plan plan;
			if (all.state[i] != kWaits || !PlanOf(now, all.edge[i], number, plan))
				return;
			Fan fan0, fan1;
			now.mesh.Gather(plan.v0, fan0);
			now.mesh.Gather(plan.v1, fan1);
			if (!ShapeFits(now, plan, fan0, fan1, cosTurn, cosAngle))
				return;
			all.state[i] = kTried;
			all.to[i] = {plan.to.x, plan.to.y, plan.to.z, static_cast<float>(plan.keep)};
		});
	}
	const uint32_t numEdges = BuildFans(count, kTried);
	const Candidates all = CandidateView();
	// the input first: it rejects more, and for less
	const uint32_t* list = runs.Data();
	uint32_t *made = runCount.Data(), *length = runLength.Data(), *firstFace = runFirst.Data(), *secondFace = runSecond.Data();
	float* over = runOver.Data();
	ForEach(numRuns, [=] __device__(uint32_t r) {
		const uint32_t first = list[r], i = now.owner[pieces.Face(first)];
		if (all.state[i] != kTried)
			return;
		const Plan plan = all.PlanAt(now.mesh, i);
		if (input.Outline(pieces.edge[first])) {
			made[r] = length[r] = 1;
			if (!HoldsOutline(input, pieces.edge[first], now, plan, OutlineAfter(now.mesh, all.edge[i], plan, pieces.holder[first])))
				all.state[i] = kWaits;
			return;
		}
		// a stretch over faces that stay as they are needs no look
		bool changes = plan.keep == 2;
		const uint32_t gone = plan.Removed();
		uint32_t last = first, size = 0;
		for (uint32_t k = first; k != kNone && now.owner[pieces.Face(k)] == i; k = pieces.after[k]) {
			++size;
			const uint32_t f = pieces.Face(k);
			changes = changes || now.mesh.vertex[3 * f] == gone || now.mesh.vertex[3 * f + 1] == gone || now.mesh.vertex[3 * f + 2] == gone;
			last = k;
		}
		made[r] = 0;
		length[r] = size;
		if (!changes)
			return;
		made[r] = Cover(input, pieces.edge[first], pieces.from[first], pieces.to[last], all.triangles + all.firstTriangle[i], all.NumTriangles(i), [&](int number, uint32_t face, float at) {
			if (number == 0) {
				firstFace[r] = face;
			} else if (number == 1) {
				secondFace[r] = face;
				over[r] = at;
			} });
		if (made[r] == 0)
			all.state[i] = kWaits;
	});
	ForEach(numEdges, [=] __device__(uint32_t s) {
		const uint32_t i = all.spokeOf[s], v = all.spokeFrom[s];
		if (all.state[i] != kTried)
			return;
		const Plan plan = all.PlanAt(now.mesh, i);
		all.spokeHome[s] = Walk(input, Xyz(now.at[v]), plan.to, now.home[v]);
		if (all.spokeHome[s] == kNone)
			all.state[i] = kWaits;
	});
	ForEach(count, [=] __device__(uint32_t i) {
		if (all.state[i] != kTried)
			return;
		all.state[i] = kGoes;
		const Plan plan = all.PlanAt(now.mesh, i);
		if (plan.keep != 2)
			return;
		// somewhere new: its new edges end there, at the nearest of these faces
		uint32_t nearest = now.home[plan.v0];
		float least = FLT_MAX;
		for (uint32_t s = all.firstSpoke[i]; s < all.firstSpoke[i + 1]; ++s) {
			float3 corner[3];
			input.Corners(all.spokeHome[s], corner);
			const float distanceSq = TriangleDistanceSq(plan.to, corner);
			if (distanceSq < least) {
				least = distanceSq;
				nearest = all.spokeHome[s];
			}
		}
		now.home[plan.v0] = now.home[plan.v1] = nearest;
	});
}

void Decimation::ResizePieces(size_t size)
{
	for (Array<uint32_t>* row : {&pieceEdge, &pieceHolder, &pieceBefore, &pieceAfter})
		row->Resize(size, true);
	for (Array<float>* row : {&pieceFrom, &pieceTo})
		row->Resize(size, true);
	numPieces = size;
}

// Gives the stretches over the faces that change to the faces that replace them.
// The new pieces take the places of the old, and what is more goes to the end.
void Decimation::RewritePieces(uint32_t count, uint32_t numRuns)
{
	BuildFans(count, kGoes);
	const Current now = View();
	const Reference input = InputView();
	const Candidates all = CandidateView();
	const uint32_t *list = runs.Data(), *made = runCount.Data(), *length = runLength.Data(), *firstFace = runFirst.Data(), *secondFace = runSecond.Data();
	const float* over = runOver.Data();
	moreFirst.Resize(numRuns + 1);
	uint32_t* more = moreFirst.Data();
	{
		const Pieces pieces = PieceView();
		ForEach(numRuns, [=] __device__(uint32_t r) {
			const bool goes = all.state[now.owner[pieces.Face(list[r])]] == kGoes;
			more[r] = goes && made[r] > length[r] ? made[r] - length[r] : 0;
		});
	}
	const uint32_t end = static_cast<uint32_t>(numPieces);
	ResizePieces(numPieces + Offsets(scratch, more, numRuns));
	const Pieces pieces = PieceView();
	ForEach(numRuns, [=] __device__(uint32_t r) {
		const uint32_t first = list[r], i = now.owner[pieces.Face(first)];
		if (all.state[i] != kGoes || made[r] == 0)
			return;
		if (input.Outline(pieces.edge[first])) {
			const Plan plan = all.PlanAt(now.mesh, i);
			pieces.holder[first] = OutlineAfter(now.mesh, all.edge[i], plan, pieces.holder[first]);
			return;
		}
		uint32_t last = first;
		for (uint32_t k = 1; k < length[r]; ++k)
			last = pieces.after[last];
		const uint32_t edge = pieces.edge[first], beyond = pieces.after[last];
		const float to = pieces.to[last];
		uint32_t at = first;
		const auto Take = [&](int number, uint32_t face, float from) {
			if (number > 0) {
				pieces.to[at] = from;
				if (static_cast<uint32_t>(number) >= length[r]) {
					const uint32_t place = end + more[r] + number - length[r];
					pieces.after[at] = place;
					pieces.before[place] = at;
					pieces.edge[place] = edge;
				}
				at = pieces.after[at];
				pieces.from[at] = from;
			}
			pieces.holder[at] = 3 * face;
		};
		const uint32_t size = made[r];
		if (size <= 2) {
			Take(0, firstFace[r], 0);
			if (size == 2)
				Take(1, secondFace[r], over[r]);
		} else {
			Cover(input, edge, pieces.from[first], to, all.triangles + all.firstTriangle[i], all.NumTriangles(i), Take);
		}
		for (uint32_t k = size, rest = at; k < length[r]; ++k) {
			rest = pieces.after[rest];
			pieces.holder[rest] = kNone;
		}
		pieces.to[at] = to;
		pieces.after[at] = beyond;
		if (beyond != kNone)
			pieces.before[beyond] = at;
	});
}

// Does the collapses that went through. No two share a face, so each writes at its
// own faces alone, and at a vertex next to several what is the same for all.
void Decimation::Commit(uint32_t count)
{
	const Current now = View();
	const Candidates all = CandidateView();
	Array<uint32_t> removedFaces(1);
	uint32_t* removed = removedFaces.Data();
	ForEach(1, [=] __device__(uint32_t) { *removed = 0; });
	ForEach(count, [=] __device__(uint32_t i) {
		const uint32_t h = all.edge[i], back = now.mesh.twin[h];
		const uint32_t v0 = now.mesh.vertex[h], v1 = now.mesh.Head(h);
		if (all.state[i] == kFails) {
			now.cost[h] = kNever;
			return;
		}
		Fan fan0, fan1;
		now.mesh.Gather(v0, fan0);
		now.mesh.Gather(v1, fan1);
		for (const Fan* fan : {&fan0, &fan1})
			for (int k = 0; k < fan->size; ++k)
				now.owner[fan->out[k] / 3] = kNone;
		if (all.state[i] != kGoes) {
			now.cost[h] = kNever;
			return;
		}
		const Plan plan = all.PlanAt(now.mesh, i);
		const uint32_t survivor = plan.Survivor(), gone = plan.Removed();
		for (const Fan* fan : {&fan0, &fan1})
			for (int k = 0; k < now.mesh.RingSize(*fan); ++k)
				now.dirty[now.mesh.Ring(*fan, k)] = 1;
		now.dirty[gone] = 0;
		now.dirty[survivor] = now.merged[survivor] = 1;

		// DecimatorPart::bound of the survivor
		const float keeps = now.at[survivor].w, goes = now.at[gone].w;
		const float bound = keeps > 0 ? fminf(keeps, goes) : keeps < 0 ? fmaxf(keeps, -goes)
		                                                               : keeps;
		now.at[survivor] = {plan.to.x, plan.to.y, plan.to.z, bound};
		if (plan.keep == 2)
			now.origin[survivor] = kNone;

		const Fan& moves = gone == v0 ? fan0 : fan1;
		for (int k = 0; k < moves.size; ++k)
			now.mesh.vertex[moves.out[k]] = survivor;
		uint32_t leaves = kNone;
		for (const uint32_t side : {h, back}) {
			if (side == kNone)
				continue;
			// what is across the two other sides of a face that goes meets
			const uint32_t a = now.mesh.twin[Next(side)], b = now.mesh.twin[Previous(side)], wing = now.mesh.Third(side);
			if (a != kNone)
				now.mesh.twin[a] = b;
			if (b != kNone)
				now.mesh.twin[b] = a;
			if (now.mesh.leaving[wing] / 3 == side / 3)
				now.mesh.leaving[wing] = a != kNone ? a : Next(b);
			leaves = b != kNone ? b : Next(a);
		}
		now.mesh.leaving[survivor] = leaves;
		now.mesh.leaving[gone] = kNone;
		for (const uint32_t side : {h, back}) {
			if (side == kNone)
				continue;
			const uint32_t f = side / 3;
			for (int c = 0; c < 3; ++c) {
				now.mesh.vertex[3 * f + c] = kNone;
				now.cost[3 * f + c] = kNever;
			}
			atomicAdd(removed, 1u);
		}
	});
	numLive -= removedFaces.At(0);
}

#ifdef HALFMESH_TEST_HOOKS
// Counts what no longer fits together in the connectivity and the pieces.
void Decimation::CountFaults()
{
	const Current now = View();
	const Reference input = InputView();
	const Pieces pieces = PieceView();
	Array<uint32_t> found(1);
	uint32_t* bad = found.Data();
	ForEach(1, [=] __device__(uint32_t) { *bad = 0; });
	ForEach(3 * numFaces, [=] __device__(uint32_t h) {
		if (now.mesh.vertex[h] == kNone)
			return;
		const uint32_t back = now.mesh.twin[h];
		if (now.mesh.leaving[now.mesh.vertex[h]] == kNone)
			atomicAdd(bad, 1u);
		if (back == kNone)
			return;
		if (now.mesh.vertex[back] == kNone)
			atomicAdd(bad, 1u);
		else if (now.mesh.twin[back] != h)
			atomicAdd(bad, 1u);
		else if (now.mesh.vertex[back] != now.mesh.Head(h) || now.mesh.Head(back) != now.mesh.vertex[h])
			atomicAdd(bad, 1u);
	});
	ForEach(numVertices, [=] __device__(uint32_t v) {
		const uint32_t h = now.mesh.leaving[v];
		if (h == kNone)
			atomicAdd(bad, now.dirty[v] ? 1u : 0u);
		else if (now.mesh.vertex[h] != v)
			atomicAdd(bad, 1u);
	});
	ForEach(numPieces, [=] __device__(uint32_t k) {
		if (pieces.holder[k] == kNone)
			return;
		if (now.mesh.vertex[pieces.holder[k]] == kNone || (input.Outline(pieces.edge[k]) && now.mesh.twin[pieces.holder[k]] != kNone))
			atomicAdd(bad, 1u);
		const uint32_t before = pieces.before[k], after = pieces.after[k];
		if (before == kNone ? !input.given && pieces.from[k] != 0 : pieces.after[before] != k || pieces.from[k] != pieces.to[before] || pieces.edge[before] != pieces.edge[k])
			atomicAdd(bad, 1u);
		if (after == kNone ? !input.given && pieces.to[k] != 1 : pieces.before[after] != k)
			atomicAdd(bad, 1u);
	});
	numFaults += found.At(0);
}
#endif

// Closes the gaps between the pieces, and gives them the new numbers of the faces.
void Decimation::CompactPieces(const uint32_t* toFace)
{
	const uint32_t* holder = pieceHolder.Data();
	Array<uint32_t> ids, places(numPieces);
	const uint32_t size = Select(scratch, numPieces, ids, [=] __device__(uint32_t k) { return holder[k] != kNone; });
	const uint32_t* id = ids.Data();
	uint32_t* place = places.Data();
	ForEach(size, [=] __device__(uint32_t k) { place[id[k]] = k; });
	const auto Place = [=] __device__(uint32_t k) { return k == kNone ? kNone : place[k]; };
	const size_t room = pieceEdge.Capacity(); // they grow again
	Keep(pieceEdge, ids, room);
	Keep(pieceHolder, ids, room, [=] __device__(uint32_t side) { return 3 * toFace[side / 3] + side % 3; });
	Keep(pieceFrom, ids, room);
	Keep(pieceTo, ids, room);
	Keep(pieceBefore, ids, room, Place);
	Keep(pieceAfter, ids, room, Place);
	numPieces = size;
}

// Closes the gaps of what went.
void Decimation::Compact()
{
	for (Array<uint32_t>* row : {&edge, &firstTriangle, &firstSpoke, &spokeFrom, &spokeOf, &spokeHome, &runs, &runCount, &runLength, &runFirst, &runSecond, &moreFirst, &dirtyList})
		row->Free();
	triangles.Free();
	target.Free();
	runOver.Free();
	Pool::Trim();
	Array<uint32_t> faceIds, vertexIds, sideIds, faceTo(numFaces), vertexTo(numVertices);
	uint32_t *toFace = faceTo.Data(), *toVertex = vertexTo.Data();
	{
		const Connectivity was = View().mesh;
		const uint32_t faces = Select(scratch, numFaces, faceIds, [=] __device__(uint32_t f) { return was.vertex[3 * f] != kNone; });
		const uint32_t vertices = Select(scratch, numVertices, vertexIds, [=] __device__(uint32_t v) { return was.leaving[v] != kNone; });
		sideIds.Resize(3 * size_t(faces));
		const uint32_t *oldFace = faceIds.Data(), *oldVertex = vertexIds.Data();
		uint32_t* side = sideIds.Data();
		ForEach(faces, [=] __device__(uint32_t f) {
			toFace[oldFace[f]] = f;
			for (int c = 0; c < 3; ++c)
				side[3 * f + c] = 3 * oldFace[f] + c;
		});
		ForEach(vertices, [=] __device__(uint32_t v) { toVertex[oldVertex[v]] = v; });
		numFaces = numLive = faces;
		numVertices = vertices;
	}
	CompactPieces(toFace);
	const auto Side = [=] __device__(uint32_t h) { return h == kNone ? kNone : 3 * toFace[h / 3] + h % 3; };
	Keep(vertex, sideIds, 0, [=] __device__(uint32_t v) { return toVertex[v]; });
	Keep(twin, sideIds, 0, Side);
	Keep(cost, sideIds);
	Keep(faceOrigin, faceIds);
	Keep(leaving, vertexIds, 0, Side);
	for (Array<uint32_t>* row : {&home, &origin})
		Keep(*row, vertexIds);
	Keep(at, vertexIds);
	for (Array<Form>* row : {&planes, &lines})
		Keep(*row, vertexIds);
	for (Array<uint8_t>* row : {&open, &merged, &dirty})
		Keep(*row, vertexIds);
	// (between rounds no face has an owner, and the rest is made anew in each)
}

void Decimation::Run()
{
	while (Round()) {
#ifdef HALFMESH_TEST_HOOKS
		if (options.countFaults)
			CountFaults();
#endif
		if (numLive < numFaces - numFaces / 4)
			Compact();
	}
	Compact();
}

// How far the surfaces are from each other: every piece at its ends, and every
// edge that is left followed over the reference once more. What holds a place need not
// be what is nearest to it, so this is no less than the distance, and may be more.
void Decimation::Measure(DecimateOutput& output)
{
	const Current now = View();
	const Reference input = InputView();
	const Pieces pieces = PieceView();
	Array<uint32_t> faceErrors(numFaces), totals(1);
	uint32_t *error = faceErrors.Data(), *total = totals.Data();
	ForEach(1, [=] __device__(uint32_t) { *total = 0; });
	ForEach(numFaces, [=] __device__(uint32_t f) { error[f] = 0; });
	// (floats that are not negative are in the order of their bits)
	ForEach(numPieces, [=] __device__(uint32_t k) {
		const uint32_t e = pieces.edge[k], f = pieces.Face(k);
		const float4 a = input.at[input.mesh.vertex[e]], b = input.at[input.mesh.Head(e)];
		const bool open = input.Outline(e);
		const float tolerance = input.ToleranceOf(e, pieces.from[k], pieces.to[k]) * (open && input.given ? kShareOfGiven / kShare : 1.f);
		const uint32_t side = pieces.holder[k];
		float3 corner[3];
		for (int c = 0; c < 3; ++c)
			corner[c] = Xyz(now.at[now.mesh.vertex[3 * f + c]]);
		if (Same(Xyz(a), corner[side % 3]) && Same(Xyz(b), corner[Next(side) % 3]))
			return; // as it was
		float mostSq = 0, most = 0, ratio = 0;
		for (const float t : {pieces.from[k], pieces.to[k]}) {
			const float3 q = t < 1 ? Xyz(a) + (Xyz(b) - Xyz(a)) * t : Xyz(b);
			mostSq = fmaxf(mostSq, open ? EdgeDistanceSq(q, corner[side % 3], corner[Next(side) % 3]) : TriangleDistanceSq(q, corner));
		}
		input.Count(mostSq, tolerance, most, ratio);
		atomicMax(&error[f], __float_as_uint(most));
		atomicMax(total, __float_as_uint(ratio));
	});
	ForEach(3 * numFaces, [=] __device__(uint32_t h) {
		if (now.mesh.EdgeOf(h) != h)
			return;
		const uint32_t v0 = now.mesh.vertex[h], v1 = now.mesh.Head(h);
		if (now.home[v0] == kNone || now.home[v1] == kNone)
			return; // out of reach
		if (IsInputEdge(input, now.home[v0], Xyz(now.at[v0]), Xyz(now.at[v1])) || IsInputEdge(input, now.home[v1], Xyz(now.at[v1]), Xyz(now.at[v0])))
			return;
		float most = 0, ratio = 0;
		uint32_t end = Walk(input, Xyz(now.at[v0]), Xyz(now.at[v1]), now.home[v0], &most, &ratio);
		if (end == kNone) {
			most = ratio = 0;
			end = Walk(input, Xyz(now.at[v1]), Xyz(now.at[v0]), now.home[v1], &most, &ratio);
		}
		if (end == kNone && input.given && !now.merged[v0] && !now.merged[v1]) // (one no collapse made)
			most = ratio = 0;
		else if (end == kNone) {
			// held when it was made, but not found again: at most the tolerance
			for (const uint32_t v : {v0, v1}) {
				const float tolerance = input.ToleranceOf(now.home[v]);
				input.Count(tolerance * tolerance, tolerance, most, ratio);
			}
		}
		atomicMax(&error[h / 3], __float_as_uint(most));
		if (now.mesh.twin[h] != kNone)
			atomicMax(&error[now.mesh.twin[h] / 3], __float_as_uint(most));
		atomicMax(total, __float_as_uint(ratio));
	});
	// (as floats, from here on)
	lowestAround.Free();
	errors.Resize(numVertices);
	uint32_t* errorAt = reinterpret_cast<uint32_t*>(errors.Data());
	ForEach(numVertices, [=] __device__(uint32_t v) {
		errorAt[v] = 0;
		if (!input.given || now.home[v] == kNone)
			return;
		float3 corner[3];
		const float tolerance = input.Corners(now.home[v], corner);
		float most = 0, ratio = 0;
		input.Count(TriangleDistanceSq(Xyz(now.at[v]), corner), tolerance, most, ratio);
		errorAt[v] = __float_as_uint(most);
		atomicMax(total, __float_as_uint(ratio));
	});
	ForEach(3 * numFaces, [=] __device__(uint32_t h) { atomicMax(&errorAt[now.mesh.vertex[h]], error[h / 3]); });
	output.maxRatio = std::bit_cast<float>(totals.At(0));
}

// A row of the output, value(i) at each place.
template <typename T, typename Value>
void Give(bool onDevice, size_t size, OutputRow<T>& row, Value value)
{
	Array<T> staged;
	T* to = nullptr;
	if (onDevice) {
		void* memory = nullptr;
		Ensure(cudaMalloc(&memory, std::max<size_t>(size, 1) * sizeof(T)), "out of memory");
		row.device = std::shared_ptr<T>(static_cast<T*>(memory), [](T* held) { cudaFree(held); });
		to = row.device.get();
	} else {
		staged.Resize(size);
		to = staged.Data();
	}
	ForEach(size, [=] __device__(uint32_t i) { to[i] = value(i); });
	if (!onDevice)
		staged.Download(row.host);
}

void Decimation::Write(DecimateOutput& output)
{
	output.numVertices = numVertices;
	output.numFaces = numFaces;
	output.numSplit = surface.numSplit;
	output.numDropped = surface.numDropped;
	output.numDroppedFaces = surface.numDroppedFaces;
	output.holesClosed = holesClosed;
	output.componentsRemoved = componentsRemoved;
#ifdef HALFMESH_TEST_HOOKS
	output.numRounds = numRounds;
	output.numFaults = numFaults;
#endif
	if (numFaces == 0) {
		numVertices = 0;
		output.numVertices = 0;
	} else {
		Measure(output);
	}
	const bool onDevice = options.onDevice;
	if (onDevice) {
		// the rows come from the device itself, not from the memory of the run
		for (Array<Form>* row : {&planes, &lines})
			row->Free();
		for (Array<uint32_t>* row : {&twin, &leaving, &home, &owner, &pieceEdge, &pieceHolder, &pieceBefore, &pieceAfter})
			row->Free();
		Pool::Trim();
	}
	const float4* from = at.Data();
	const uint32_t *corner = vertex.Data(), *source = origin.Data(), *faceSource = faceOrigin.Data();
	const float *error = errors.Data(), *caller = onDevice ? options.maxError : nullptr;
	Give(onDevice, 3 * numVertices, output.positions, [=] __device__(uint32_t i) { return i % 3 == 0 ? from[i / 3].x : i % 3 == 1 ? from[i / 3].y
		                                                                                                                          : from[i / 3].z; });
	Give(onDevice, numVertices, output.maxError, [=] __device__(uint32_t v) {
		const float bound = fabsf(from[v].w);
		return !(bound > 0) && caller && source[v] != kNone ? caller[source[v]] : bound;
	});
	Give(onDevice, numVertices, output.error, [=] __device__(uint32_t v) { return error[v] * error[v]; });
	Give(onDevice, numVertices, output.origin, [=] __device__(uint32_t v) { return source[v]; });
	Give(onDevice, 3 * numFaces, output.faces, [=] __device__(uint32_t h) { return corner[h]; });
	Give(onDevice, numFaces, output.faceOrigin, [=] __device__(uint32_t f) { return faceSource[f]; });
	// (no download waits for the last of them, and reports that it failed)
	if (onDevice)
		Ensure(cudaDeviceSynchronize(), "run");
}

// Whether the values are those that the host is asked for as well, in device memory.
void Check(const DecimateInput& input)
{
	Array<uint32_t> faults(1);
	uint32_t* fault = faults.Data();
	ForEach(1, [=] __device__(uint32_t) { *fault = 0; });
	const auto CheckIndices = [&](const uint32_t* vertex, size_t numFaces, size_t numVertices, const char* what) {
		const uint32_t size = static_cast<uint32_t>(numVertices);
		ForEach(3 * numFaces, [=] __device__(uint32_t h) {
			if (vertex[h] >= size)
				*fault = 1;
		});
		if (faults.At(0))
			throw std::invalid_argument(what);
	};
	CheckIndices(input.faces, input.numFaces, input.numVertices, "a face index is out of range for the vertices");
	if (input.numRefFaces == 0)
		return;
	CheckIndices(input.refFaces, input.numRefFaces, input.numRefVertices, "a reference face index is out of range for the reference vertices");
	const float* bound = input.refMaxError;
	ForEach(input.numRefVertices, [=] __device__(uint32_t v) {
		if (!isfinite(bound[v]))
			atomicOr(fault, 1u);
		else if (bound[v] > 0)
			atomicOr(fault, 2u);
	});
	if (faults.At(0) != 2)
		throw std::invalid_argument("the bounds of a reference must be finite and at least one of them positive");
}

__global__ void Probe() {}

} // namespace

bool Available()
{
	// (fails on a device older than what this was built for, too)
	cudaFuncAttributes attributes;
	int device = 0, pools = 0;
	const bool found = cudaFuncGetAttributes(&attributes, Probe) == cudaSuccess && cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device) == cudaSuccess && pools;
	cudaGetLastError();
	return found;
}

int UseDeviceOf(std::span<const void* const> rows)
{
	int device = -1, before = -1;
	for (const void* row : rows) {
		if (!row)
			continue;
		cudaPointerAttributes attributes{};
		const bool known = cudaPointerGetAttributes(&attributes, row) == cudaSuccess && attributes.type == cudaMemoryTypeDevice;
		cudaGetLastError();
		if (!known || (device >= 0 && attributes.device != device))
			return -1;
		device = attributes.device;
	}
	if (device < 0 || cudaGetDevice(&before) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) {
		cudaGetLastError();
		return -1;
	}
	return before;
}

void UseDevice(int device) { cudaSetDevice(device); }

bool Decimate(const DecimateInput& input, DecimateOutput& output)
{
	cudaGetLastError(); // of a run that failed before
	const Pool pool;
	if (input.onDevice)
		Check(input);
	Decimation run(input);
	if (!run.Load())
		return false;
	if (!run.Empty())
		run.Run();
	run.Write(output);
	return true;
}

} // namespace gpu
} // namespace halfmesh
