/*
* GpuCollapse.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// One collapse on the GPU: what it costs, where it may go, and whether the mesh and
// the input stay within the tolerance of each other. Library-internal header, for
// CUDA sources only.
#pragma once

#include "GpuMesh.cuh"
#include "GpuTree.cuh"

namespace halfmesh {
namespace gpu {

constexpr float kNever = FLT_MAX; // the cost of an edge that stays
// what the distances are held to, as a share of the tolerance, so that rounding
// cannot carry one over it
constexpr float kShare = .9998f;
// the same against a reference of the caller's, which an earlier run may have left the
// mesh all of the tolerance away from: what rounding puts beyond it is within it still
constexpr float kShareOfGiven = 1.0002f;
constexpr float kSlack = 1e-6f; // in shares of the way along a segment
constexpr int kMostSteps = 2048;

__device__ inline float3 Xyz(const float4& v) { return {v.x, v.y, v.z}; }

// the surface everything is measured against: the input, or what the caller gives
struct Reference
{
	// (of the caller's only `vertex` and `twin`, and its fans are not split)
	Connectivity mesh;
	float4* at; // w: the distance around it is held to
	// returns what the face is held to
	__device__ float Corners(uint32_t face, float3 corner[3]) const { return Triangles{mesh.vertex, at}.Corners(face, corner); }
	__device__ float ToleranceOf(uint32_t face) const
	{
		float3 corner[3];
		return Corners(face, corner);
	}
	TreeView tree; // over the caller's
	float reach; // the largest distance a face of that is held to
	bool given; // by the caller
	// From this half-edge on, behind the faces of the caller's: the open edges of the mesh
	// as it came, each the first side of a face of its own that is no part of the surface.
	uint32_t outline;

	// Takes the distance of something that is held, and the tolerance it is held to, a
	// share of the whole one. `ratio`: the largest squared ratio to that.
	__device__ void Count(float distanceSq, float tolerance, float& most, float& ratio) const
	{
		const float whole = tolerance / (given ? kShareOfGiven : kShare);
		most = fmaxf(most, sqrtf(distanceSq));
		if (whole > 0)
			ratio = fmaxf(ratio, distanceSq / (whole * whole));
	}

	// An open edge of the input is held by an open edge. Those of the caller's reference
	// need not be those of the mesh: each is held like any other.
	__device__ bool Outline(uint32_t edge) const { return given ? edge >= outline : mesh.twin[edge] == kNone; }
	// what a stretch of an edge is held to
	__device__ float ToleranceOf(uint32_t edge, float from, float to) const
	{
		const float a = at[mesh.vertex[edge]].w, b = at[mesh.Head(edge)].w;
		return to <= 0 ? a : from >= 1 ? b
		                               : fminf(a, b);
	}
};

// the mesh as it is
struct Current
{
	Connectivity mesh;
	float4* at; // w: the bound, as DecimatorPart::bound
	Form *planes, *lines; // about the vertex
	uint8_t* open;
	uint8_t* merged; // whether a collapse ended there
	uint8_t* dirty;
	uint32_t* home; // a face of the reference within its tolerance of the vertex; kNone: out of reach
	uint32_t* origin;
	uint32_t* faceOrigin;
	float* cost; // per half-edge, at the one that stands for the edge
	uint32_t* owner; // per face: the candidate that may change it
	unsigned long long *lowest, *lowestAround;
	uint8_t *taken, *next; // 1: an end of an edge that is picked, 2: next to one

	__device__ bool Locked(uint32_t v) const { return !(at[v].w > 0); }
	__device__ int Rank(uint32_t v) const { return Locked(v) ? 2 : open[v] ? 1
		                                                                   : 0; }
};

// The edges of the reference in pieces, each along one face within its tolerance of
// both ends and so of all of it. Those of one edge are linked in their order. An open
// edge of the input is one piece, along one open edge: no vertex of an outline moves, so
// what one open edge holds begins and ends where it does, and the two are as near both
// ways. Of an edge of the caller's reference only the stretches the mesh was within the
// tolerance of at the start have pieces, each stretch a chain of its own, and a vertex
// that only its own tolerance reaches has a piece without length.
struct Pieces
{
	uint32_t* edge;
	uint32_t* holder; // a half-edge: the open one, or the first of the face; kNone: a free place
	float *from, *to;
	uint32_t *before, *after;
	__device__ uint32_t Face(uint32_t i) const { return holder[i] / 3; }
};

struct Triangle
{
	float3 corner[3];
	uint32_t face;
};

// how a candidate would collapse
struct Plan
{
	uint32_t v0, v1;
	int keep; // 0 or 1: that end stays; 2: both move
	float3 to;
	__device__ uint32_t Removed() const { return keep == 1 ? v0 : v1; }
	__device__ uint32_t Survivor() const { return keep == 1 ? v1 : v0; }
};

struct Candidates
{
	uint32_t* edge;
	uint8_t* state;
	float4* to; // where the one that is tried ends; w: Plan::keep
	uint32_t *firstTriangle, *firstSpoke; // of each, and where the last ends
	Triangle* triangles;
	uint32_t *spokeFrom, *spokeOf, *spokeHome;

	__device__ int NumTriangles(uint32_t i) const { return static_cast<int>(firstTriangle[i + 1] - firstTriangle[i]); }
	__device__ Plan PlanAt(const Connectivity& mesh, uint32_t i) const
	{
		return {mesh.vertex[edge[i]], mesh.Head(edge[i]), static_cast<int>(to[i].w), {to[i].x, to[i].y, to[i].z}};
	}
};
enum State : uint8_t { kWaits,
	                   kTried,
	                   kFails,
	                   kGoes };

__device__ inline uint32_t Mix(uint32_t x)
{
	x ^= x >> 16;
	x *= 0x7feb352du;
	x ^= x >> 15;
	x *= 0x846ca68bu;
	return x ^ (x >> 16);
}

// What is next: the lowest cost, and by chance among equal ones, for in the order
// of their numbers only one of a row would go at a time.
__device__ inline unsigned long long KeyOf(float cost, uint32_t h)
{
	return (static_cast<unsigned long long>(__float_as_uint(cost)) << 32) | Mix(h);
}

__device__ inline void Shape(const Current& now, uint32_t v)
{
	Fan fan;
	now.mesh.Gather(v, fan);
	now.open[v] = fan.open;
	Form planes, lines;
	if (!fan.whole) {
		planes.xx = NAN;
		now.planes[v] = planes;
		return;
	}
	const float3 p = Xyz(now.at[v]);
	float3 sum{0, 0, 0};
	for (int i = 0; i < fan.size; ++i) {
		const float3 a = Xyz(now.at[now.mesh.Head(fan.out[i])]) - p, b = Xyz(now.at[now.mesh.Third(fan.out[i])]) - p;
		const float3 normal = Cross(a, b);
		const float lengthSq = LengthSq(normal);
		sum = sum + normal;
		if (lengthSq > 0)
			planes.AddPlane(normal, 1 / lengthSq);
		if (!fan.open)
			continue;
		for (int side = 0; side < 2; ++side) {
			if (side == 0 ? i != 0 : i != fan.size - 1)
				continue;
			const float3 across = Cross(side == 0 ? a : b, normal);
			const float acrossSq = LengthSq(across);
			if (acrossSq > 0)
				lines.AddPlane(across, 9 / acrossSq);
		}
	}
	now.planes[v] = planes;
	now.lines[v] = lines;
}

__device__ inline void Regularize(const Current& now, uint32_t v, float weight)
{
	Fan fan;
	now.mesh.Gather(v, fan);
	if (!fan.whole)
		return;
	const float3 p = Xyz(now.at[v]);
	float3 sum{0, 0, 0};
	for (int i = 0; i < fan.size; ++i)
		sum = sum + Cross(Xyz(now.at[now.mesh.Head(fan.out[i])]) - p, Xyz(now.at[now.mesh.Third(fan.out[i])]) - p);
	const float lengthSq = LengthSq(sum);
	if (!(lengthSq > 0))
		return;
	now.lines[v].AddUnit(weight * fan.size);
	now.lines[v].AddPlane(sum, -weight * fan.size / lengthSq);
}

__device__ inline float CostOf(const Current& now, uint32_t h)
{
	const uint32_t v0 = now.mesh.vertex[h], v1 = now.mesh.Head(h);
	const int rank0 = now.Rank(v0), rank1 = now.Rank(v1);
	if ((rank0 == 2 && rank1 == 2) || now.home[v0] == kNone || now.home[v1] == kNone)
		return kNever;
	const Form &planes0 = now.planes[v0], &planes1 = now.planes[v1];
	const float weight = planes0.Trace() + planes1.Trace();
	const Form all0 = planes0 + now.lines[v0], all1 = planes1 + now.lines[v1];
	const float3 edge = Xyz(now.at[v1]) - Xyz(now.at[v0]);
	float3 to;
	if (rank0 == 0 && rank1 == 0) {
		to = OptimalOffset(all0, all1, edge);
	} else {
		const bool keep0 = rank0 != rank1 ? rank0 > rank1 : all1.At(edge) <= all0.At(edge);
		if (now.open[keep0 ? v1 : v0] && now.mesh.twin[h] != kNone)
			return kNever;
		to = keep0 ? float3{0, 0, 0} : edge;
	}
	const float bound = rank0 == 2 ? now.at[v1].w : rank1 == 2 ? now.at[v0].w
	                                                           : fminf(now.at[v0].w, now.at[v1].w);
	// (also where there is no number: around a vertex of too many faces)
	if (!(planes0.At(to) + planes1.At(to - edge) <= bound * (weight > 0 ? weight : 1)))
		return kNever;
	return all0.At(to) + all1.At(to - edge);
}

// the `number`-th way to try an edge; false when there is none
__device__ inline bool PlanOf(const Current& now, uint32_t h, int number, Plan& plan)
{
	const uint32_t v0 = now.mesh.vertex[h], v1 = now.mesh.Head(h);
	plan.v0 = v0;
	plan.v1 = v1;
	const int rank0 = now.Rank(v0), rank1 = now.Rank(v1);
	const float3 p0 = Xyz(now.at[v0]), p1 = Xyz(now.at[v1]), edge = p1 - p0;
	if (rank0 != rank1) {
		if (number > 0)
			return false;
		plan.keep = rank0 > rank1 ? 0 : 1;
		plan.to = plan.keep == 0 ? p0 : p1;
		return true;
	}
	// where it costs least first: at an end all of a curved surface is to one side of
	// the new faces, and half the tolerance goes unused
	if (number == 0) {
		if (rank0 != 0)
			return false;
		plan.keep = 2;
		plan.to = p0 + OptimalOffset(now.planes[v0] + now.lines[v0], now.planes[v1] + now.lines[v1], edge);
		return true;
	}
	const bool first0 = rank0 != 0 ? (now.planes[v1] + now.lines[v1]).At(edge) <= (now.planes[v0] + now.lines[v0]).At(edge) : now.planes[v1].At(edge) <= now.planes[v0].At(edge);
	plan.keep = first0 == (number == 1) ? 0 : 1;
	plan.to = plan.keep == 0 ? p0 : p1;
	return true;
}

// Whether the edge may go as far as the connectivity is concerned: the surface
// stays one, and no edge comes twice.
__device__ inline bool Connects(const Current& now, uint32_t h, const Fan& fan0, const Fan& fan1)
{
	const Connectivity& mesh = now.mesh;
	const uint32_t v0 = mesh.vertex[h], v1 = mesh.Head(h), back = mesh.twin[h];
	if (!fan0.whole || !fan1.whole || fan0.size + fan1.size > kMostFaces)
		return false;
	const uint32_t wing0 = mesh.Third(h), wing1 = back != kNone ? mesh.Third(back) : kNone;
	if (mesh.twin[Next(h)] == kNone && mesh.twin[Previous(h)] == kNone)
		return false;
	if (back != kNone && ((mesh.twin[Next(back)] == kNone && mesh.twin[Previous(back)] == kNone) || (fan0.open && fan1.open) || wing0 == wing1))
		return false;
	const int ring0 = mesh.RingSize(fan0), ring1 = mesh.RingSize(fan1);
	for (int i = 0; i < ring0; ++i) {
		const uint32_t a = mesh.Ring(fan0, i);
		if (a == wing0 || a == wing1)
			continue;
		for (int j = 0; j < ring1; ++j)
			if (mesh.Ring(fan1, j) == a)
				return false;
	}
	// no new edge between two that are locked, whose other faces the caller may have
	const bool locked0 = now.Locked(v0), locked1 = now.Locked(v1);
	if (locked0 || locked1) {
		const Fan& leaves = locked0 ? fan1 : fan0;
		const uint32_t keep = locked0 ? v0 : v1;
		for (int i = 0; i < mesh.RingSize(leaves); ++i) {
			const uint32_t a = mesh.Ring(leaves, i);
			if (a != keep && a != wing0 && a != wing1 && now.Locked(a))
				return false;
		}
	}
	if (back == kNone)
		return true;
	// A wing keeps three faces at least. (Other picks next to it change nothing: no two
	// have ends that are neighbours, so of each three faces there one goes at most.)
	for (const uint32_t wing : {wing0, wing1}) {
		if (now.open[wing])
			continue;
		Fan fan;
		mesh.Gather(wing, fan);
		if (fan.whole && fan.size <= 3)
			return false;
	}
	return true;
}

__device__ inline float WorstCos(const float3 p[3])
{
	float worst = -1;
	for (int c = 0; c < 3; ++c) {
		const float3 a = p[(c + 1) % 3] - p[c], b = p[(c + 2) % 3] - p[c];
		const float scale = LengthSq(a) * LengthSq(b);
		if (!(scale > 0))
			return 1;
		worst = fmaxf(worst, Dot(a, b) / sqrtf(scale));
	}
	return worst;
}

// Decimation::GuardsPass()
__device__ inline bool ShapeFits(const Current& now, const Plan& plan, const Fan& fan0, const Fan& fan1, float cosTurn, float cosAngle)
{
	float worstOld = -1, worstNew = -1;
	for (int end = 0; end < 2; ++end) {
		if (plan.keep == end)
			continue;
		const Fan& fan = end == 0 ? fan0 : fan1;
		const uint32_t other = end == 0 ? plan.v1 : plan.v0;
		for (int i = 0; i < fan.size; ++i) {
			const uint32_t a = now.mesh.Head(fan.out[i]), b = now.mesh.Third(fan.out[i]);
			float3 p[3]{Xyz(now.at[end == 0 ? plan.v0 : plan.v1]), Xyz(now.at[a]), Xyz(now.at[b])};
			worstOld = fmaxf(worstOld, WorstCos(p));
			if (a == other || b == other)
				continue;
			const float3 before = Cross(p[1] - p[0], p[2] - p[0]);
			p[0] = plan.to;
			const float3 after = Cross(p[1] - p[0], p[2] - p[0]);
			const float lengthBefore = sqrtf(LengthSq(before)), lengthAfter = sqrtf(LengthSq(after));
			if (!(lengthAfter > 0) || (lengthBefore > 0 && Dot(before, after) < cosTurn * lengthBefore * lengthAfter))
				return false;
			worstNew = fmaxf(worstNew, WorstCos(p));
		}
	}
	return !(worstNew > cosAngle) || !(worstNew > worstOld);
}

__device__ inline bool Removes(uint32_t h, uint32_t back, uint32_t face) { return face == h / 3 || (back != kNone && face == back / 3); }

// The faces around the survivor of a plan, and the far ends of its new edges.
template <typename Face, typename Spoke>
__device__ void EachNew(const Current& now, uint32_t h, const Plan& plan, const Fan& fan0, const Fan& fan1, const Face& onFace, const Spoke& onSpoke)
{
	const Connectivity& mesh = now.mesh;
	const uint32_t back = mesh.twin[h];
	const uint32_t wing0 = mesh.Third(h), wing1 = back != kNone ? mesh.Third(back) : kNone;
	for (int end = 0; end < 2; ++end) {
		const Fan& fan = end == 0 ? fan0 : fan1;
		for (int i = 0; i < fan.size; ++i)
			if (!Removes(h, back, fan.out[i] / 3))
				onFace(fan.out[i]);
		if (plan.keep == end)
			continue;
		for (int i = 0; i < mesh.RingSize(fan); ++i) {
			const uint32_t a = mesh.Ring(fan, i);
			const bool wing = a == wing0 || a == wing1;
			if (a != plan.v0 && a != plan.v1 && (!wing || (plan.keep == 2 && end == 0)))
				onSpoke(a);
		}
	}
}

// Follows a segment from a point near `home` over the reference, each time to the
// face that holds it furthest. The face it ends at, or kNone. `most` and `ratio` as in
// Reference::Count().
__device__ inline uint32_t Walk(const Reference& input, float3 p, float3 to, uint32_t home, float* most = nullptr, float* ratio = nullptr)
{
	const float3 d = to - p;
	float3 corner[3];
	uint32_t face = home;
	if (face == kNone)
		return kNone;
	float tolerance = input.Corners(face, corner);
	const auto Measure = [&](float3 q, const float3* of, float limit) {
		const float distanceSq = TriangleDistanceSq(q, of);
		if (!(distanceSq <= limit * limit * 1.0001f))
			return false;
		if (most)
			input.Count(distanceSq, limit, *most, *ratio);
		return true;
	};
	if (!Measure(p, corner, tolerance))
		return kNone;
	Span held = NearTriangle(p, d, corner, tolerance);
	if (!(held.from <= kSlack))
		held = {0, 0};
	float done = 0;
	for (int step = 0; step < kMostSteps; ++step) {
		if (held.to >= 1 - kSlack && Measure(to, corner, tolerance))
			return face;
		uint32_t best = kNone;
		Span bestSpan{0, held.to + kSlack};
		const auto Try = [&](uint32_t other) {
			float3 q[3];
			const float reach = input.Corners(other, q);
			const Span span = NearTriangle(p, d, q, reach);
			if (!span.Empty() && span.from <= held.to && span.to > bestSpan.to) {
				best = other;
				bestSpan = span;
			}
		};
		// through the side it leaves the face by, or else through any
		const float3 normal = Cross(corner[1] - corner[0], corner[2] - corner[0]), q = p + d * held.to;
		int side = 0;
		float least = FLT_MAX;
		for (int c = 0; c < 3; ++c) {
			const float3 along = corner[(c + 1) % 3] - corner[c];
			const float inside = Dot(q - corner[c], Cross(normal, along)), lengthSq = LengthSq(along);
			const float share = lengthSq > 0 ? inside / sqrtf(lengthSq) : FLT_MAX;
			if (share < least) {
				least = share;
				side = c;
			}
		}
		for (int i = 0; i < 3 && (i == 0 || best == kNone); ++i) {
			const uint32_t across = input.mesh.twin[3 * face + (side + i) % 3];
			if (across != kNone)
				Try(across / 3);
		}
		if (best == kNone)
			for (int c = 0; c < 3; ++c) {
				Fan fan;
				input.mesh.GatherFrom(3 * face + c, fan);
				for (int i = 0; i < fan.size; ++i)
					if (fan.out[i] / 3 != face)
						Try(fan.out[i] / 3);
			}
		if (best == kNone && input.given) {
			// (faces that only lie next to each other, or an edge of more than two)
			input.tree.Each([&](const Box& box) { return box.DistanceSq(q) <= input.reach * input.reach * 1.01f; }, Try);
		}
		if (best == kNone)
			return kNone;
		// over to the next where both hold it
		const float over = .5f * (fmaxf(bestSpan.from, done) + held.to);
		const float3 at = p + d * over;
		if (!Measure(at, corner, tolerance))
			return kNone;
		face = best;
		tolerance = input.Corners(face, corner);
		if (!Measure(at, corner, tolerance))
			return kNone;
		done = over;
		held = bestSpan;
	}
	return kNone;
}

__device__ inline bool Same(float3 a, float3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

// Whether the reference has the edge from a vertex of a face to a point, and so nothing
// to measure there. (Not looked for at a vertex of very many faces.)
__device__ inline bool IsInputEdge(const Reference& input, uint32_t face, float3 from, float3 to)
{
	for (uint32_t h = 3 * face; h < 3 * face + 3; ++h) {
		if (!Same(Xyz(input.at[input.mesh.vertex[h]]), from))
			continue;
		Fan fan;
		input.mesh.GatherFrom(h, fan);
		for (int i = 0; fan.whole && i < input.mesh.RingSize(fan); ++i)
			if (Same(Xyz(input.at[input.mesh.Ring(fan, i)]), to))
				return true;
	}
	return false;
}

// The open edge that holds what the open edge `side` held, when a plan is done.
__device__ inline uint32_t OutlineAfter(const Connectivity& mesh, uint32_t h, const Plan& plan, uint32_t side)
{
	const uint32_t back = mesh.twin[h];
	if (side == h) {
		// the next one past the vertex that goes
		Fan fan;
		mesh.Gather(plan.Removed(), fan);
		side = plan.Removed() == mesh.vertex[h] ? Previous(fan.out[fan.size - 1]) : fan.out[0];
	}
	for (const uint32_t edge : {h, back})
		if (edge != kNone && side / 3 == edge / 3)
			return mesh.twin[side == Next(edge) ? Previous(edge) : Next(edge)];
	return side;
}

// Whether an open edge of the input is within its tolerance of a side, by its ends.
__device__ inline bool HoldsOutline(const Reference& input, uint32_t edge, const Current& now, const Plan& plan, uint32_t side)
{
	const auto At = [&](uint32_t v) { return v == plan.v0 || v == plan.v1 ? plan.to : Xyz(now.at[v]); };
	const float3 from = At(now.mesh.vertex[side]), to = At(now.mesh.Head(side));
	const float4 a = input.at[input.mesh.vertex[edge]], b = input.at[input.mesh.Head(edge)];
	const float tolerance = fminf(a.w, b.w), limitSq = tolerance * tolerance * 1.0001f;
	return EdgeDistanceSq(Xyz(a), from, to) <= limitSq && EdgeDistanceSq(Xyz(b), from, to) <= limitSq;
}

// Covers a stretch of an edge that is no Outline() with the faces of a fan. The
// number of pieces, 0 when it cannot be; onPiece(number, face, from) for each.
template <typename Fn>
__device__ int Cover(const Reference& input, uint32_t edge, float from, float to, const Triangle* triangles, int numTriangles, const Fn& onPiece)
{
	const float4 a = input.at[input.mesh.vertex[edge]], b = input.at[input.mesh.Head(edge)];
	const float3 p = Xyz(a), d = Xyz(b) - p;
	const float tolerance = input.ToleranceOf(edge, from, to), limitSq = tolerance * tolerance * 1.0001f;
	struct Holder
	{
		Span span;
		int triangle;
	} holders[kMostFaces];
	int size = 0;
	for (int i = 0; i < numTriangles; ++i) {
		const Span span = NearTriangle(p, d, triangles[i].corner, tolerance);
		if (!span.Empty() && span.to >= from && span.from <= to)
			holders[size++] = {span, i};
	}
	const auto Holds = [&](const Holder& holder, float t) { return TriangleDistanceSq(p + d * t, triangles[holder.triangle].corner) <= limitSq; };
	int count = 0, last = -1;
	float done = from, reach = from + kSlack;
	while (true) {
		int best = -1;
		float furthest = last < 0 ? from - kSlack : reach + kSlack;
		for (int i = 0; i < size; ++i)
			if (holders[i].span.from <= reach && holders[i].span.to > furthest) {
				best = i;
				furthest = holders[i].span.to;
			}
		if (best < 0)
			return 0;
		float over = from;
		if (last >= 0) {
			over = .5f * (fmaxf(holders[best].span.from, done) + reach);
			if (!Holds(holders[last], over))
				return 0;
		}
		if (!Holds(holders[best], over))
			return 0;
		onPiece(count, triangles[holders[best].triangle].face, over);
		++count;
		done = over;
		last = best;
		reach = furthest;
		if (reach >= to - kSlack)
			return Holds(holders[best], to) ? count : 0;
	}
}

} // namespace gpu
} // namespace halfmesh
