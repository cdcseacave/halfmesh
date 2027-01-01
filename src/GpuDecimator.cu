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
#include "GpuSurface.cuh"

#include <bit>

namespace halfmesh {
namespace gpu {

namespace {

constexpr int kPicks = 3; // times a round looks for edges beside those it has

class Decimation
{
	public:
	explicit Decimation(const DecimateInput& input) :
	    options(input) {}

	bool Load();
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
	Reference InputView() const { return {surface.View(), inputAt.Data(), inputCorners.Data()}; }
	Current View() const { return {{vertex.Data(), twin.Data(), leaving.Data()}, at.Data(), planes.Data(), lines.Data(), open.Data(), dirty.Data(), home.Data(), origin.Data(), faceOrigin.Data(), cost.Data(), owner.Data(), lowest.Data(), lowestAround.Data(), taken.Data(), next.Data()}; }
	Candidates CandidateView() const { return {edge.Data(), state.Data(), plan.Data(), numTriangles.Data(), firstTriangle.Data(), numSpokes.Data(), firstSpoke.Data(), triangles.Data(), spokeFrom.Data(), spokeOf.Data(), spokeHome.Data()}; }
	Pieces PieceView() const { return {pieceEdge.Data(), pieceHolder.Data(), pieceFrom.Data(), pieceTo.Data(), pieceBefore.Data(), pieceAfter.Data()}; }

	const DecimateInput& options;
	Scratch scratch;
	size_t numVertices{0}, numFaces{0}, numPieces{0}, numLive{0};
#ifdef HALFMESH_TEST_HOOKS
	unsigned numRounds{0};
	size_t numFaults{0};
#endif

	Surface surface; // the input
	Array<float4> inputAt, inputCorners;

	Array<uint32_t> vertex, twin, leaving, home, origin, faceOrigin, owner;
	Array<float4> at;
	Array<Form> planes, lines;
	Array<uint8_t> open, dirty, taken, next;
	Array<float> cost;
	Array<unsigned long long> lowest, lowestAround;

	Array<uint32_t> pieceEdge, pieceHolder, pieceBefore, pieceAfter;
	Array<float> pieceFrom, pieceTo;

	Array<uint32_t> edge, numTriangles, firstTriangle, numSpokes, firstSpoke, spokeFrom, spokeOf, spokeHome, runs, runCount, runLength, moreCount, moreOffset, dirtyList;
	Array<uint8_t> state, plan;
	Array<Triangle> triangles;
};

bool Decimation::Load()
{
	if (!surface.Load(scratch, options) || (!options.repair && surface.numSplit + surface.numDropped > 0))
		return false;
	numVertices = surface.numVertices;
	numFaces = numLive = surface.numFaces;

	at.Swap(surface.at);
	origin.Swap(surface.source);
	inputAt.Resize(numVertices);
	{
		const float* limit = surface.tolerance.Data();
		const float4* from = at.Data();
		float4* to = inputAt.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) { to[v] = {from[v].x, from[v].y, from[v].z, kShare * sqrtf(limit[v])}; });
	}
	const size_t numHalfEdges = 3 * numFaces;
	vertex.Resize(numHalfEdges);
	twin.Resize(numHalfEdges);
	cost.Resize(numHalfEdges);
	leaving.Resize(numVertices);
	home.Resize(numVertices);
	planes.Resize(numVertices);
	lines.Resize(numVertices);
	open.Resize(numVertices);
	dirty.Resize(numVertices);
	lowest.Resize(numVertices);
	lowestAround.Resize(numVertices);
	taken.Resize(numVertices);
	next.Resize(numVertices);
	faceOrigin.Resize(numFaces);
	owner.Resize(numFaces);
	inputCorners.Resize(numHalfEdges);
	const Reference input = InputView();
	const Current now = View();
	ForEach(numFaces, [=] __device__(uint32_t f) {
		float tolerance = FLT_MAX;
		for (int c = 0; c < 3; ++c) {
			input.corners[3 * f + c] = input.at[input.mesh.vertex[3 * f + c]];
			tolerance = fminf(tolerance, input.corners[3 * f + c].w);
		}
		for (int c = 0; c < 3; ++c)
			input.corners[3 * f + c].w = tolerance;
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		now.mesh.vertex[h] = input.mesh.vertex[h];
		now.mesh.twin[h] = input.mesh.twin[h];
		now.cost[h] = kNever;
	});
	ForEach(numVertices, [=] __device__(uint32_t v) {
		now.mesh.leaving[v] = input.mesh.leaving[v];
		now.home[v] = input.mesh.leaving[v] / 3;
		now.dirty[v] = 1;
		now.next[v] = 0;
	});
	ForEach(numFaces, [=] __device__(uint32_t f) {
		now.faceOrigin[f] = f;
		now.owner[f] = kNone;
	});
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
	if (count == 0)
		return false;

	state.Resize(count);
	plan.Resize(count);
	numTriangles.Resize(count + 1);
	firstTriangle.Resize(count + 1);
	numSpokes.Resize(count + 1);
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
			all.numTriangles[i] = all.numSpokes[i] = 0;
			if (all.state[i] != which)
				return;
			Plan plan;
			PlanOf(now, all.edge[i], all.plan[i], plan);
			Fan fan0, fan1;
			now.mesh.Gather(plan.v0, fan0);
			now.mesh.Gather(plan.v1, fan1);
			uint32_t faces = 0, spokes = 0;
			EachNew(now, all.edge[i], plan, fan0, fan1, [&](uint32_t) { ++faces; }, [&](uint32_t) { ++spokes; });
			all.numTriangles[i] = faces;
			all.numSpokes[i] = spokes;
		});
	}
	triangles.Resize(Offsets(scratch, numTriangles.Data(), firstTriangle.Data(), count));
	const uint32_t totalSpokes = Offsets(scratch, numSpokes.Data(), firstSpoke.Data(), count);
	spokeFrom.Resize(totalSpokes);
	spokeOf.Resize(totalSpokes);
	spokeHome.Resize(totalSpokes);
	const Candidates all = CandidateView();
	ForEach(count, [=] __device__(uint32_t i) {
		if (all.state[i] != which)
			return;
		const uint32_t h = all.edge[i];
		Plan plan;
		PlanOf(now, h, all.plan[i], plan);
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
	const float cosTurn = options.maxNormalChange > 0 ? cosf(options.maxNormalChange * float(M_PI) / 180) : 0.f;
	const float cosAngle = options.minAngle > 0 ? cosf(options.minAngle * float(M_PI) / 180) : 2.f;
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
			all.plan[i] = static_cast<uint8_t>(number);
		});
	}
	const uint32_t numEdges = BuildFans(count, kTried);
	const Candidates all = CandidateView();
	// the input first: it rejects more, and for less
	const uint32_t* list = runs.Data();
	uint32_t *made = runCount.Data(), *length = runLength.Data();
	ForEach(numRuns, [=] __device__(uint32_t r) {
		const uint32_t first = list[r], i = now.owner[pieces.Face(first)];
		if (all.state[i] != kTried)
			return;
		Plan plan;
		PlanOf(now, all.edge[i], number, plan);
		if (input.mesh.twin[pieces.edge[first]] == kNone) {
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
		made[r] = Cover(input, pieces.edge[first], pieces.from[first], pieces.to[last], all.triangles + all.firstTriangle[i], all.numTriangles[i], [](int, uint32_t, float) {});
		if (made[r] == 0)
			all.state[i] = kWaits;
	});
	ForEach(numEdges, [=] __device__(uint32_t s) {
		const uint32_t i = all.spokeOf[s], v = all.spokeFrom[s];
		if (all.state[i] != kTried)
			return;
		Plan plan;
		PlanOf(now, all.edge[i], number, plan);
		all.spokeHome[s] = Walk(input, Xyz(now.at[v]), plan.to, now.home[v]);
		if (all.spokeHome[s] == kNone)
			all.state[i] = kWaits;
	});
	ForEach(count, [=] __device__(uint32_t i) {
		if (all.state[i] != kTried)
			return;
		all.state[i] = kGoes;
		Plan plan;
		PlanOf(now, all.edge[i], number, plan);
		if (plan.keep != 2)
			return;
		// somewhere new: its new edges end there, at the nearest of these faces
		uint32_t nearest = now.home[plan.v0];
		float least = FLT_MAX;
		for (uint32_t s = all.firstSpoke[i]; s < all.firstSpoke[i] + all.numSpokes[i]; ++s) {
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
	const uint32_t *list = runs.Data(), *made = runCount.Data(), *length = runLength.Data();
	moreCount.Resize(numRuns + 1);
	moreOffset.Resize(numRuns + 1);
	uint32_t *more = moreCount.Data(), *offset = moreOffset.Data();
	{
		const Pieces pieces = PieceView();
		ForEach(numRuns, [=] __device__(uint32_t r) {
			const bool goes = all.state[now.owner[pieces.Face(list[r])]] == kGoes;
			more[r] = goes && made[r] > length[r] ? made[r] - length[r] : 0;
		});
	}
	const uint32_t end = static_cast<uint32_t>(numPieces);
	ResizePieces(numPieces + Offsets(scratch, more, offset, numRuns));
	const Pieces pieces = PieceView();
	ForEach(numRuns, [=] __device__(uint32_t r) {
		const uint32_t first = list[r], i = now.owner[pieces.Face(first)];
		if (all.state[i] != kGoes || made[r] == 0)
			return;
		if (input.mesh.twin[pieces.edge[first]] == kNone) {
			Plan plan;
			PlanOf(now, all.edge[i], all.plan[i], plan);
			pieces.holder[first] = OutlineAfter(now.mesh, all.edge[i], plan, pieces.holder[first]);
			return;
		}
		uint32_t last = first;
		for (uint32_t k = 1; k < length[r]; ++k)
			last = pieces.after[last];
		const uint32_t edge = pieces.edge[first], beyond = pieces.after[last];
		const float to = pieces.to[last];
		uint32_t at = first;
		const uint32_t size = Cover(input, edge, pieces.from[first], to, all.triangles + all.firstTriangle[i], all.numTriangles[i], [&](int number, uint32_t face, float from) {
			if (number > 0) {
				pieces.to[at] = from;
				if (static_cast<uint32_t>(number) >= length[r]) {
					const uint32_t place = end + offset[r] + number - length[r];
					pieces.after[at] = place;
					pieces.before[place] = at;
					pieces.edge[place] = edge;
				}
				at = pieces.after[at];
				pieces.from[at] = from;
			}
			pieces.holder[at] = 3 * face;
		});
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
		Plan plan;
		PlanOf(now, h, all.plan[i], plan);
		const uint32_t survivor = plan.Survivor(), gone = plan.Removed();
		for (const Fan* fan : {&fan0, &fan1})
			for (int k = 0; k < now.mesh.RingSize(*fan); ++k)
				now.dirty[now.mesh.Ring(*fan, k)] = 1;
		now.dirty[gone] = 0;
		now.dirty[survivor] = 1;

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
		if (now.mesh.vertex[pieces.holder[k]] == kNone || (input.mesh.twin[pieces.edge[k]] == kNone && now.mesh.twin[pieces.holder[k]] != kNone))
			atomicAdd(bad, 1u);
		const uint32_t before = pieces.before[k], after = pieces.after[k];
		if (before == kNone ? pieces.from[k] != 0 : pieces.after[before] != k || pieces.from[k] != pieces.to[before] || pieces.edge[before] != pieces.edge[k])
			atomicAdd(bad, 1u);
		if (after == kNone ? pieces.to[k] != 1 : pieces.before[after] != k)
			atomicAdd(bad, 1u);
	});
	numFaults += found.At(0);
}
#endif

// Closes the gaps between the pieces, and gives them the new numbers of the faces.
void Decimation::CompactPieces(const uint32_t* toFace)
{
	const Pieces was = PieceView();
	Array<uint32_t> ids, places(numPieces);
	const uint32_t size = Select(scratch, numPieces, ids, [=] __device__(uint32_t k) { return was.holder[k] != kNone; });
	Array<uint32_t> newEdge(size), newHolder(size), newBefore(size), newAfter(size);
	Array<float> newFrom(size), newTo(size);
	const Pieces pieces{newEdge.Data(), newHolder.Data(), newFrom.Data(), newTo.Data(), newBefore.Data(), newAfter.Data()};
	const uint32_t* id = ids.Data();
	uint32_t* place = places.Data();
	ForEach(size, [=] __device__(uint32_t k) { place[id[k]] = k; });
	ForEach(size, [=] __device__(uint32_t k) {
		const uint32_t old = id[k];
		pieces.edge[k] = was.edge[old];
		pieces.holder[k] = 3 * toFace[was.Face(old)] + was.holder[old] % 3;
		pieces.from[k] = was.from[old];
		pieces.to[k] = was.to[old];
		pieces.before[k] = was.before[old] == kNone ? kNone : place[was.before[old]];
		pieces.after[k] = was.after[old] == kNone ? kNone : place[was.after[old]];
	});
	pieceEdge.Swap(newEdge);
	pieceHolder.Swap(newHolder);
	pieceFrom.Swap(newFrom);
	pieceTo.Swap(newTo);
	pieceBefore.Swap(newBefore);
	pieceAfter.Swap(newAfter);
	numPieces = size;
}

// Closes the gaps of what went.
void Decimation::Compact()
{
	const Current was = View();
	Array<uint32_t> faceIds, vertexIds, faceTo(numFaces), vertexTo(numVertices);
	const uint32_t faces = Select(scratch, numFaces, faceIds, [=] __device__(uint32_t f) { return was.mesh.vertex[3 * f] != kNone; });
	const uint32_t vertices = Select(scratch, numVertices, vertexIds, [=] __device__(uint32_t v) { return was.mesh.leaving[v] != kNone; });
	const uint32_t *faceId = faceIds.Data(), *vertexId = vertexIds.Data();
	uint32_t *toFace = faceTo.Data(), *toVertex = vertexTo.Data();
	ForEach(faces, [=] __device__(uint32_t f) { toFace[faceId[f]] = f; });
	ForEach(vertices, [=] __device__(uint32_t v) { toVertex[vertexId[v]] = v; });
	CompactPieces(toFace);

	Array<uint32_t> newVertex(3 * size_t(faces)), newTwin(3 * size_t(faces)), newFaceOrigin(faces), newLeaving(vertices), newHome(vertices), newOrigin(vertices);
	Array<float> newCost(3 * size_t(faces));
	Array<float4> newAt(vertices);
	Array<Form> newPlanes(vertices), newLines(vertices);
	Array<uint8_t> newOpen(vertices), newDirty(vertices);
	{
		uint32_t *vertex = newVertex.Data(), *twin = newTwin.Data(), *faceOrigin = newFaceOrigin.Data();
		float* cost = newCost.Data();
		const auto Side = [=] __device__(uint32_t h) { return h == kNone ? kNone : 3 * toFace[h / 3] + h % 3; };
		ForEach(faces, [=] __device__(uint32_t f) {
			const uint32_t old = faceId[f];
			faceOrigin[f] = was.faceOrigin[old];
			for (int c = 0; c < 3; ++c) {
				vertex[3 * f + c] = toVertex[was.mesh.vertex[3 * old + c]];
				twin[3 * f + c] = Side(was.mesh.twin[3 * old + c]);
				cost[3 * f + c] = was.cost[3 * old + c];
			}
		});
		uint32_t *leaving = newLeaving.Data(), *home = newHome.Data(), *origin = newOrigin.Data();
		float4* at = newAt.Data();
		Form *planes = newPlanes.Data(), *lines = newLines.Data();
		uint8_t *open = newOpen.Data(), *dirty = newDirty.Data();
		ForEach(vertices, [=] __device__(uint32_t v) {
			const uint32_t old = vertexId[v];
			leaving[v] = Side(was.mesh.leaving[old]);
			home[v] = was.home[old];
			origin[v] = was.origin[old];
			at[v] = was.at[old];
			planes[v] = was.planes[old];
			lines[v] = was.lines[old];
			open[v] = was.open[old];
			dirty[v] = was.dirty[old];
		});
	}
	vertex.Swap(newVertex);
	twin.Swap(newTwin);
	cost.Swap(newCost);
	faceOrigin.Swap(newFaceOrigin);
	leaving.Swap(newLeaving);
	home.Swap(newHome);
	origin.Swap(newOrigin);
	at.Swap(newAt);
	planes.Swap(newPlanes);
	lines.Swap(newLines);
	open.Swap(newOpen);
	dirty.Swap(newDirty);
	numFaces = numLive = faces;
	numVertices = vertices;
	// (between rounds no face has an owner)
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
// edge that is left followed over the reference once more.
void Decimation::Measure(DecimateOutput& output)
{
	const Current now = View();
	const Reference input = InputView();
	const Pieces pieces = PieceView();
	Array<uint32_t> errors(numFaces), totals(1);
	uint32_t *error = errors.Data(), *total = totals.Data();
	ForEach(1, [=] __device__(uint32_t) { *total = 0; });
	ForEach(numFaces, [=] __device__(uint32_t f) { error[f] = 0; });
	// (floats that are not negative are in the order of their bits)
	ForEach(numPieces, [=] __device__(uint32_t k) {
		const uint32_t e = pieces.edge[k], f = pieces.Face(k);
		const float4 a = input.at[input.mesh.vertex[e]], b = input.at[input.mesh.Head(e)];
		const float tolerance = fminf(a.w, b.w);
		const bool open = input.mesh.twin[e] == kNone;
		const uint32_t side = pieces.holder[k];
		float3 corner[3];
		for (int c = 0; c < 3; ++c)
			corner[c] = Xyz(now.at[now.mesh.vertex[3 * f + c]]);
		if (Same(Xyz(a), corner[side % 3]) && Same(Xyz(b), corner[Next(side) % 3]))
			return; // as it was
		float most = 0;
		for (const float t : {pieces.from[k], pieces.to[k]}) {
			const float3 q = t < 1 ? Xyz(a) + (Xyz(b) - Xyz(a)) * t : Xyz(b);
			most = fmaxf(most, open ? EdgeDistanceSq(q, corner[side % 3], corner[Next(side) % 3]) : TriangleDistanceSq(q, corner));
		}
		atomicMax(&error[f], __float_as_uint(sqrtf(most)));
		if (tolerance > 0)
			atomicMax(total, __float_as_uint(most / (tolerance * tolerance)));
	});
	ForEach(3 * numFaces, [=] __device__(uint32_t h) {
		if (now.mesh.EdgeOf(h) != h)
			return;
		const uint32_t v0 = now.mesh.vertex[h], v1 = now.mesh.Head(h);
		if (IsInputEdge(input, now.home[v0], Xyz(now.at[v0]), Xyz(now.at[v1])) || IsInputEdge(input, now.home[v1], Xyz(now.at[v1]), Xyz(now.at[v0])))
			return;
		float most = 0, ratio = 0;
		uint32_t end = Walk(input, Xyz(now.at[v0]), Xyz(now.at[v1]), now.home[v0], &most, &ratio);
		if (end == kNone) {
			most = ratio = 0;
			end = Walk(input, Xyz(now.at[v1]), Xyz(now.at[v0]), now.home[v1], &most, &ratio);
		}
		if (end == kNone) {
			// held when it was made, but not found again: at most the tolerance
			most = fmaxf(input.corners[3 * now.home[v0]].w, input.corners[3 * now.home[v1]].w);
			ratio = 1;
		}
		atomicMax(&error[h / 3], __float_as_uint(most));
		if (now.mesh.twin[h] != kNone)
			atomicMax(&error[now.mesh.twin[h] / 3], __float_as_uint(most));
		atomicMax(total, __float_as_uint(fminf(ratio, 1)));
	});
	Array<uint32_t> around(numVertices);
	uint32_t* most = around.Data();
	ForEach(numVertices, [=] __device__(uint32_t v) { most[v] = 0; });
	ForEach(3 * numFaces, [=] __device__(uint32_t h) { atomicMax(&most[now.mesh.vertex[h]], error[h / 3]); });
	static_assert(sizeof(float) == sizeof(uint32_t));
	output.error.resize(numVertices);
	Ensure(cudaMemcpy(output.error.data(), most, numVertices * sizeof(float), cudaMemcpyDeviceToHost), "download");
	output.maxRatio = std::bit_cast<float>(totals.At(0)) * kShare * kShare;
}

void Decimation::Write(DecimateOutput& output)
{
	Measure(output);
	output.positions.resize(3 * numVertices);
	output.maxError.resize(numVertices);
	output.origin.resize(numVertices);
	output.faces.resize(3 * numFaces);
	output.faceOrigin.resize(numFaces);
	output.numSplit = surface.numSplit;
	output.numDropped = surface.numDropped;
	Array<float> positions(3 * numVertices), bounds(numVertices);
	float *p = positions.Data(), *bound = bounds.Data();
	const Current now = View();
	ForEach(numVertices, [=] __device__(uint32_t v) {
		p[3 * v] = now.at[v].x;
		p[3 * v + 1] = now.at[v].y;
		p[3 * v + 2] = now.at[v].z;
		bound[v] = fabsf(now.at[v].w);
	});
	positions.Download(output.positions.data(), 3 * numVertices);
	bounds.Download(output.maxError.data(), numVertices);
	origin.Download(output.origin.data(), numVertices);
	vertex.Download(output.faces.data(), 3 * numFaces);
	faceOrigin.Download(output.faceOrigin.data(), numFaces);
#ifdef HALFMESH_TEST_HOOKS
	output.numRounds = numRounds;
	output.numFaults = numFaults;
#endif
}

__global__ void Probe() {}

} // namespace

bool Available()
{
	// (fails on a device older than what this was built for, too)
	cudaFuncAttributes attributes;
	const bool found = cudaFuncGetAttributes(&attributes, Probe) == cudaSuccess;
	cudaGetLastError();
	return found;
}

bool Decimate(const DecimateInput& input, DecimateOutput& output)
{
	cudaGetLastError(); // of a run that failed before
	Decimation run(input);
	if (!run.Load())
		return false;
	run.Run();
	run.Write(output);
	return true;
}

} // namespace gpu
} // namespace halfmesh
