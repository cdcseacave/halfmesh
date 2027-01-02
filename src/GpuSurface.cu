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

void Surface::TakeFaces(const Array<uint32_t>& places)
{
	const size_t size = places.Size();
	Array<uint32_t> newVertex(3 * size), newTwin(3 * size), newPlaces(numFaces);
	const Connectivity from = View();
	const uint32_t* place = places.Data();
	uint32_t *toVertex = newVertex.Data(), *toTwin = newTwin.Data(), *newPlace = newPlaces.Data();
	ForEach(numFaces, [=] __device__(uint32_t f) { newPlace[f] = kNone; });
	ForEach(size, [=] __device__(uint32_t i) { newPlace[place[i]] = i; });
	ForEach(3 * size, [=] __device__(uint32_t h) {
		const uint32_t came = 3 * place[h / 3] + h % 3, across = from.twin[came];
		toVertex[h] = from.vertex[came];
		toTwin[h] = across == kNone || newPlace[across / 3] == kNone ? kNone : 3 * newPlace[across / 3] + across % 3;
	});
	vertex.Swap(newVertex);
	twin.Swap(newTwin);
	if (faceSource.Size()) {
		Keep(faceSource, places);
	} else {
		faceSource.Resize(size);
		uint32_t* origin = faceSource.Data();
		ForEach(size, [=] __device__(uint32_t i) { origin[i] = place[i]; });
	}
	numFaces = size;
}

// Of the faces with the same three vertices the lowest stays.
void Surface::DropFaces(Scratch& scratch)
{
	const uint32_t* corner = vertex.Data();
	const int bits = std::bit_width(numVertices);
	Array<uint32_t> faces;
	Select(scratch, numFaces, faces, [=] __device__(uint32_t f) { return corner[3 * f] != corner[3 * f + 1] && corner[3 * f + 1] != corner[3 * f + 2] && corner[3 * f + 2] != corner[3 * f]; });
	const size_t size = faces.Size();
	const auto Sorted = [=] __device__(uint32_t f) {
		const uint32_t a = corner[3 * f], b = corner[3 * f + 1], c = corner[3 * f + 2];
		const uint32_t low = umin(a, umin(b, c)), high = umax(a, umax(b, c));
		return uint3{low, a ^ b ^ c ^ low ^ high, high};
	};
	Array<unsigned long long> keys(size);
	unsigned long long* key = keys.Data();
	uint32_t* face = faces.Data();
	ForEach(size, [=] __device__(uint32_t i) { key[i] = Sorted(face[i]).z; });
	SortPairs(scratch, keys, faces, bits);
	key = keys.Data();
	face = faces.Data();
	ForEach(size, [=] __device__(uint32_t i) {
		const uint3 of = Sorted(face[i]);
		key[i] = static_cast<unsigned long long>(of.x) << bits | of.y;
	});
	SortPairs(scratch, keys, faces, 2 * bits);
	face = faces.Data();
	Array<uint8_t> stay(numFaces);
	uint8_t* stays = stay.Data();
	ForEach(numFaces, [=] __device__(uint32_t f) { stays[f] = 0; });
	ForEach(size, [=] __device__(uint32_t i) {
		const uint3 of = Sorted(face[i]), before = i > 0 ? Sorted(face[i - 1]) : uint3{kNone, kNone, kNone};
		stays[face[i]] = of.x != before.x || of.y != before.y || of.z != before.z;
	});
	Array<uint32_t> places;
	numDroppedFaces = numFaces - Select(scratch, numFaces, places, [=] __device__(uint32_t f) { return stays[f] != 0; });
	TakeFaces(places);
}

void Surface::Load(Scratch& scratch, const DecimateInput& input)
{
	const size_t numGiven = input.numVertices;
	numVertices = numGiven;
	numFaces = input.numFaces;
	vertex.Upload(input.faces, 3 * numFaces);
	twin.Resize(3 * numFaces);
	if (!Pair(scratch, numGiven, numFaces, View())) {
		DropFaces(scratch);
		Pair(scratch, numGiven, numFaces, View());
	}

	// the first fan keeps the vertex, and each other one gets a copy behind all
	const size_t numHalfEdges = 3 * numFaces;
	Array<uint32_t> firsts(numHalfEdges), lowests(numGiven), copies;
	uint32_t *first = firsts.Data(), *lowest = lowests.Data();
	const Connectivity mesh = View();
	const Groups fans{first};
	ForEach(numGiven, [=] __device__(uint32_t v) { lowest[v] = kNone; });
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		first[h] = h;
		atomicMin(&lowest[mesh.vertex[h]], h);
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		if (const uint32_t before = mesh.twin[Previous(h)]; before != kNone)
			fans.Join(h, before);
	});
	ForEach(numHalfEdges, [=] __device__(uint32_t h) { first[h] = fans.First(h); });
	numSplit = Select(scratch, numHalfEdges, copies, [=] __device__(uint32_t h) { return first[h] == h && lowest[mesh.vertex[h]] != h; });
	const uint32_t* copy = copies.Data();
	const uint32_t numFirst = static_cast<uint32_t>(numGiven);
	numVertices = numGiven + numSplit;
	source.Resize(numVertices);
	at.Resize(numVertices);
	{
		const Given<float> positions(input.positions, 3 * numGiven, input.onDevice), bounds(input.maxError, numGiven, input.onDevice);
		const float *p = positions.Data(), *bound = bounds.Data();
		uint32_t* origin = source.Data();
		float4* to = at.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) {
			const uint32_t of = v < numFirst ? v : mesh.vertex[copy[v - numFirst]];
			origin[v] = of;
			to[v] = {p[3 * of], p[3 * of + 1], p[3 * of + 2], bound[of]};
		});
	}
	{
		Array<uint32_t> unused;
		numDropped = Select(scratch, numGiven, unused, [=] __device__(uint32_t v) { return lowest[v] == kNone; });
	}
	if (numSplit == 0)
		return;
	Array<uint32_t> copyOf(numHalfEdges), sides;
	uint32_t* number = copyOf.Data();
	ForEach(numSplit, [=] __device__(uint32_t i) { number[copy[i]] = i; });
	ForEach(numHalfEdges, [=] __device__(uint32_t h) {
		if (first[h] != lowest[mesh.vertex[h]])
			first[h] = numFirst + number[first[h]];
		else
			first[h] = mesh.vertex[h];
	});
	vertex.Swap(firsts);
	// (an edge of more than two faces may be one of two in each fan now)
	const Connectivity split = View();
	Select(scratch, numHalfEdges, sides, [=] __device__(uint32_t h) { return split.twin[h] == kNone; });
	PairSides(scratch, numVertices, split, sides);
}

void Surface::Finish(Scratch& scratch, const DecimateInput& input)
{
	leaving.Resize(numVertices);
	Array<uint32_t> used;
	{
		const Connectivity mesh = View();
		ForEach(numVertices, [=] __device__(uint32_t v) { mesh.leaving[v] = kNone; });
		ForEach(3 * numFaces, [=] __device__(uint32_t h) { atomicMin(&mesh.leaving[mesh.vertex[h]], h); });
		if (Select(scratch, numVertices, used, [=] __device__(uint32_t v) { return mesh.leaving[v] != kNone; }) < numVertices) {
			Array<uint32_t> places(numVertices);
			const uint32_t* use = used.Data();
			uint32_t* place = places.Data();
			ForEach(used.Size(), [=] __device__(uint32_t i) { place[use[i]] = i; });
			ForEach(3 * numFaces, [=] __device__(uint32_t h) { mesh.vertex[h] = place[mesh.vertex[h]]; });
			numVertices = used.Size();
			Keep(leaving, used);
			Keep(at, used);
			Keep(source, used);
		}
	}
	used.Free();

	tolerance.Resize(numVertices);
	const Given<uint8_t> lockedMask(input.locked, input.numVertices, input.onDevice), openMask(input.lockBoundaryMask, input.numVertices, input.onDevice);
	Array<uint8_t> opens(numVertices);
	Array<uint32_t> furthest(1);
	const Connectivity mesh = View();
	const uint32_t* origin = source.Data();
	const uint8_t *locks = lockedMask.Data(), *locksOpen = openMask.Data();
	const bool allOpen = input.lockBoundary;
	uint8_t* open = opens.Data();
	float4* to = at.Data();
	float* limit = tolerance.Data();
	uint32_t* most = furthest.Data();
	ForEach(1, [=] __device__(uint32_t) { *most = 0; });
	ForEach(numVertices, [=] __device__(uint32_t v) {
		open[v] = 0;
		for (const float c : {to[v].x, to[v].y, to[v].z})
			if (fabsf(c) < 1e15f) // (past it the squares are out of range as well)
				atomicMax(most, Bits(fabsf(c)));
	});
	ForEach(3 * numFaces, [=] __device__(uint32_t h) {
		if (mesh.twin[h] == kNone)
			open[mesh.vertex[h]] = open[mesh.Head(h)] = 1;
	});
	ForEach(numVertices, [=] __device__(uint32_t v) {
		const auto Set = [&](const uint8_t* mask) { return mask && origin[v] != kNone && mask[origin[v]]; };
		const float own = to[v].w;
		const bool locked = Set(locks) || (open[v] && (allOpen || Set(locksOpen)));
		to[v].w = !(own > 0) ? 0.f : locked ? -own
		                                    : own;
		// (no more than WithinRadius() can take the product of with the square of a
		// length in the mesh)
		const float across = 4 * __uint_as_float(*most);
		limit[v] = own > 0 ? fminf(own, 1e38f / fmaxf(across * across, 1.f)) : -1.f;
	});
	Spread(tolerance, mesh, numVertices, numFaces);
}

} // namespace gpu
} // namespace halfmesh
