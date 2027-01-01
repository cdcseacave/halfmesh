/*
* GpuSurface.cu
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuSurface.cuh"

#include <bit>

namespace halfmesh {
namespace gpu {

namespace {
// Pairs these half-edges among themselves; `sides` is left sorted by their two vertices,
// where the two of an edge meet. Returns whether none of their faces is there twice.
bool PairSides(Scratch& scratch, size_t numVertices, const Connectivity& mesh, Array<uint32_t>& sides)
{
	const size_t size = sides.Size();
	const int bits = std::bit_width(numVertices);
	Array<unsigned long long> keys(size);
	{
		unsigned long long* key = keys.Data();
		const uint32_t* side = sides.Data();
		ForEach(size, [=] __device__(uint32_t i) {
			const unsigned long long a = mesh.vertex[side[i]], b = mesh.Head(side[i]);
			key[i] = a < b ? a << bits | b : b << bits | a;
		});
	}
	SortPairs(scratch, keys, sides, 2 * bits);
	const unsigned long long* key = keys.Data();
	const uint32_t* side = sides.Data();
	const auto Starts = [=] __device__(uint32_t i) { return i == 0 || key[i - 1] != key[i]; };
	const auto Ends = [=] __device__(uint32_t i) { return i + 1 == size || key[i + 1] != key[i]; };
	// the first of an edge with two
	const auto IsPair = [=] __device__(uint32_t i) { return Starts(i) && !Ends(i) && Ends(i + 1); };
	Array<uint32_t> faults(1);
	uint32_t* fault = faults.Data();
	ForEach(1, [=] __device__(uint32_t) { *fault = 0; });
	ForEach(size, [=] __device__(uint32_t i) {
		if (!IsPair(i))
			return;
		const uint32_t h = side[i], other = side[i + 1];
		if (mesh.Third(h) == mesh.Third(other))
			*fault = 1;
		if (mesh.vertex[h] != mesh.vertex[other]) {
			mesh.twin[h] = other;
			mesh.twin[other] = h;
		}
	});
	// of an edge with more, the same face twice is next to itself by the third vertex
	Array<uint32_t> among;
	const size_t numMore = Select(scratch, size, among, [=] __device__(uint32_t i) { return !(Starts(i) && Ends(i)) && !IsPair(i) && !(i > 0 && IsPair(i - 1)); });
	if (numMore > 0) {
		Array<unsigned long long> thirds(numMore);
		unsigned long long* third = thirds.Data();
		uint32_t* place = among.Data();
		ForEach(numMore, [=] __device__(uint32_t i) { third[i] = mesh.Third(side[place[i]]); });
		SortPairs(scratch, thirds, among, bits);
		third = thirds.Data();
		place = among.Data();
		ForEach(numMore, [=] __device__(uint32_t i) { third[i] = key[place[i]]; });
		SortPairs(scratch, thirds, among, 2 * bits);
		third = thirds.Data();
		place = among.Data();
		ForEach(numMore, [=] __device__(uint32_t i) {
			if (i > 0 && third[i - 1] == third[i] && mesh.Third(side[place[i - 1]]) == mesh.Third(side[place[i]]))
				*fault = 1;
		});
	}
	return faults.At(0) == 0;
}
} // namespace

bool Pair(Scratch& scratch, size_t numVertices, size_t numFaces, const Connectivity& mesh)
{
	Array<uint32_t> sides(3 * numFaces), faults(1);
	uint32_t *side = sides.Data(), *fault = faults.Data();
	ForEach(1, [=] __device__(uint32_t) { *fault = 0; });
	ForEach(3 * numFaces, [=] __device__(uint32_t h) {
		side[h] = h;
		mesh.twin[h] = kNone;
		if (mesh.vertex[h] == mesh.Head(h))
			*fault = 1;
	});
	return PairSides(scratch, numVertices, mesh, sides) && faults.At(0) == 0;
}

namespace {
__device__ uint32_t Bits(float value) { return __float_as_uint(value); }
} // namespace

// (the floats that are not negative are in the order of their bits, and the others
// all come after them)
void Spread(Array<float>& tolerance, const Connectivity& mesh, size_t numVertices, size_t numFaces)
{
	Array<float> next(numVertices);
	Array<uint32_t> least(2);
	uint32_t* smallest = least.Data();
	float *now = tolerance.Data(), *to = next.Data();
	ForEach(2, [=] __device__(uint32_t i) { smallest[i] = i == 0 ? ~0u : 0u; });
	ForEach(numVertices, [=] __device__(uint32_t v) {
		if (now[v] >= 0)
			atomicMin(&smallest[0], Bits(now[v]));
		else
			smallest[1] = 1;
	});
	const auto TakeLeast = [&](const float* from, float* into, bool all) {
		ForEach(numVertices, [=] __device__(uint32_t v) { into[v] = from[v]; });
		ForEach(3 * numFaces, [=] __device__(uint32_t h) {
			const uint32_t v = mesh.vertex[h];
			if (!all && from[v] >= 0)
				return;
			for (const uint32_t other : {mesh.Head(h), mesh.Third(h)})
				if (from[other] >= 0)
					atomicMin(reinterpret_cast<uint32_t*>(into) + v, Bits(from[other]));
		});
	};
	uint32_t found[2];
	least.Download(found, 2);
	if (found[1])
		for (int ring = 0; ring < 2; ++ring) {
			TakeLeast(now, to, false);
			std::swap(now, to);
		}
	ForEach(numVertices, [=] __device__(uint32_t v) {
		if (!(now[v] >= 0))
			now[v] = smallest[0] == ~0u ? 0.f : __uint_as_float(smallest[0]);
	});
	TakeLeast(now, to, true);
	if (to != tolerance.Data())
		tolerance.Swap(next);
}

bool Surface::Load(Scratch& scratch, const DecimateInput& input)
{
	numFaces = input.numFaces;
	const size_t numHalfEdges = 3 * numFaces;
	size_t numGiven = input.numVertices;
	vertex.Upload(input.faces, numHalfEdges);
	Array<float> positions, bounds;
	positions.Upload(input.positions, 3 * numGiven);
	bounds.Upload(input.maxError, numGiven);
	Array<uint8_t> lockedMask, openMask;
	if (input.locked)
		lockedMask.Upload(input.locked, numGiven);
	if (input.lockBoundaryMask)
		openMask.Upload(input.lockBoundaryMask, numGiven);

	twin.Resize(numHalfEdges);
	leaving.Resize(numGiven);
	if (!Pair(scratch, numGiven, numFaces, View()))
		return false;

	// the first fan keeps the vertex, and each other one gets a copy behind all
	Array<uint32_t> firsts(numHalfEdges), copies, copyOf(numHalfEdges);
	{
		const Connectivity mesh = View();
		uint32_t *first = firsts.Data(), *copy = copyOf.Data();
		const Groups fans{first};
		ForEach(numGiven, [=] __device__(uint32_t v) { mesh.leaving[v] = kNone; });
		ForEach(numHalfEdges, [=] __device__(uint32_t h) {
			first[h] = h;
			atomicMin(&mesh.leaving[mesh.vertex[h]], h);
		});
		ForEach(numHalfEdges, [=] __device__(uint32_t h) {
			if (const uint32_t before = mesh.twin[Previous(h)]; before != kNone)
				fans.Join(h, before);
		});
		ForEach(numHalfEdges, [=] __device__(uint32_t h) { first[h] = fans.First(h); });
		numSplit = Select(scratch, numHalfEdges, copies, [=] __device__(uint32_t h) { return first[h] == h && mesh.leaving[mesh.vertex[h]] != h; });
		const uint32_t* from = copies.Data();
		ForEach(numSplit, [=] __device__(uint32_t i) { copy[from[i]] = i; });
	}
	Array<uint32_t> used, places(numGiven);
	{
		const uint32_t* leaves = leaving.Data();
		numVertices = Select(scratch, numGiven, used, [=] __device__(uint32_t v) { return leaves[v] != kNone; });
	}
	numDropped = numGiven - numVertices;
	const uint32_t numKept = static_cast<uint32_t>(numVertices);
	numVertices += numSplit;
	source.Resize(numVertices);
	at.Resize(numVertices);
	tolerance.Resize(numVertices);
	Array<uint32_t> newLeaving(numVertices);
	Array<uint8_t> opens(numVertices);
	{
		const Connectivity mesh = View();
		const uint32_t *use = used.Data(), *from = copies.Data(), *first = firsts.Data(), *copy = copyOf.Data();
		uint32_t *origin = source.Data(), *leaves = newLeaving.Data(), *place = places.Data();
		uint8_t* open = opens.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) {
			leaves[v] = v < numKept ? mesh.leaving[use[v]] : from[v - numKept];
			origin[v] = mesh.vertex[leaves[v]];
			if (v < numKept)
				place[use[v]] = v;
			open[v] = 0;
		});
		ForEach(numHalfEdges, [=] __device__(uint32_t h) {
			const uint32_t v = mesh.vertex[h];
			mesh.vertex[h] = first[h] == mesh.leaving[v] ? place[v] : numKept + copy[first[h]];
		});
		// (an edge of more than two faces may be one of two in each fan now)
		if (numSplit > 0) {
			Array<uint32_t> sides;
			if (Select(scratch, numHalfEdges, sides, [=] __device__(uint32_t h) { return mesh.twin[h] == kNone; }) > 0)
				PairSides(scratch, numVertices, mesh, sides);
		}
		ForEach(numHalfEdges, [=] __device__(uint32_t h) {
			if (mesh.twin[h] == kNone)
				open[mesh.vertex[h]] = open[mesh.Head(h)] = 1;
		});
		const float *p = positions.Data(), *bound = bounds.Data();
		const uint8_t *locks = input.locked ? lockedMask.Data() : nullptr, *locksOpen = input.lockBoundaryMask ? openMask.Data() : nullptr;
		const bool allOpen = input.lockBoundary;
		float4* to = at.Data();
		float* limit = tolerance.Data();
		Array<uint32_t> furthest(1);
		uint32_t* most = furthest.Data();
		ForEach(1, [=] __device__(uint32_t) { *most = 0; });
		ForEach(3 * numGiven, [=] __device__(uint32_t i) {
			if (fabsf(p[i]) < 1e15f) // (past it the squares are out of range as well)
				atomicMax(most, Bits(fabsf(p[i])));
		});
		ForEach(numVertices, [=] __device__(uint32_t v) {
			const uint32_t of = origin[v];
			const float own = bound[of];
			const bool locked = (locks && locks[of]) || (open[v] && (allOpen || (locksOpen && locksOpen[of])));
			to[v] = {p[3 * of], p[3 * of + 1], p[3 * of + 2], !(own > 0) ? 0.f : locked ? -own
			                                                                            : own};
			// (no more than WithinRadius() can take the product of with the square of a
			// length in the mesh)
			const float across = 4 * __uint_as_float(*most);
			limit[v] = own > 0 ? fminf(own, 1e38f / fmaxf(across * across, 1.f)) : -1.f;
		});
	}
	leaving.Swap(newLeaving);
	Spread(tolerance, View(), numVertices, numFaces);
	return true;
}

} // namespace gpu
} // namespace halfmesh
