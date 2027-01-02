/*
* GpuReference.cu
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuReference.cuh"

#include <halfmesh/Util/Assert.h>

namespace halfmesh {
namespace gpu {

namespace {

// how much of its end a stretch leaves out where the edge goes on out of reach, in
// shares of the tolerance: there its distance is all of it, and would not be found
// again for rounding
constexpr float kEnd = 5e-4f;

__device__ unsigned long long PlaceKey(float3 p)
{
	// (the two zeros are one place)
	const uint32_t x = __float_as_uint(p.x + 0.f), y = __float_as_uint(p.y + 0.f), z = __float_as_uint(p.z + 0.f);
	unsigned long long key = (static_cast<unsigned long long>(x) << 32 | y) * 0x9e3779b97f4a7c15ull;
	key = (key ^ key >> 32 ^ z) * 0xd6e8feb86659fd93ull;
	return key ^ key >> 32;
}

// The stretches of an edge that some face of the mesh is within its tolerance of, in
// pieces: onPiece(face, from, to, whether it goes on from the one before).
template <typename Fn>
__device__ void EachStretch(const Reference& input, const TreeView& mesh, uint32_t edge, const Fn& onPiece)
{
	const float3 p = Xyz(input.at[input.mesh.vertex[edge]]), b = Xyz(input.at[input.mesh.Head(edge)]), d = b - p;
	const float tolerance = input.ToleranceOf(edge, 0, 1), length = sqrtf(LengthSq(d));
	if (!(length > 0))
		return;
	const float end = fminf(kEnd * tolerance / length, .5f);
	const float around = 1.01f * tolerance; // (for the rounding of the boxes)
	uint32_t face = kNone; // that holds the piece being made
	float from = 0, reach = 0; // where it begins, and how far the face holds
	bool goesOn = false;
	while (true) { // (each time further)
		// (along a very long edge the faces are shorter than kSlack, but no step is finer than the floats there)
		const float slack = fminf(kSlack, fmaxf(end, 4 * FLT_EPSILON * reach));
		ASSERT(slack > 0);
		Box here;
		here.Add(p + d * reach);
		here.Add(p + d * (reach + slack));
		uint32_t best = kNone, later = kNone;
		float furthest = face == kNone ? reach : reach + slack, begins = 0, start = FLT_MAX;
		const auto SpanOf = [&](uint32_t other) {
			float3 corner[3];
			mesh.Corners(other, corner);
			return NearTriangle(p, d, corner, tolerance);
		};
		mesh.Each([&](const Box& box) { return box.Near(here, around); }, [&](uint32_t other) {
			const Span span = SpanOf(other);
			if (!span.Empty() && span.from <= reach + slack && (span.to > furthest || (span.to == furthest && other < best))) {
				best = other;
				furthest = span.to;
				begins = span.from;
			} });
		if (best == kNone)
			mesh.Each([&](const Box& box) { return box.Enters(p, d, around, reach, fminf(start, 1.f)); }, [&](uint32_t other) {
				const Span span = SpanOf(other);
				if (!span.Empty() && span.from > reach + slack && (span.from < start || (span.from == start && other < later))) {
					later = other;
					start = span.from;
				} });
		if (best != kNone) {
			if (face != kNone) {
				// (half way along what both hold)
				const float over = .5f * (fmaxf(begins, from) + reach);
				onPiece(face, from, over, goesOn);
				from = over;
				goesOn = true;
			}
			face = best;
			reach = furthest;
		} else {
			if (face != kNone)
				onPiece(face, from, fmaxf(reach - end, from), goesOn);
			face = later;
			if (face == kNone)
				return;
			reach = SpanOf(face).to;
			// (in the middle of what is shorter than the ends left out)
			from = fminf(start + end, .5f * (start + reach));
			goesOn = false;
		}
		if (reach >= 1 - slack) {
			onPiece(face, from, 1.f, goesOn);
			return;
		}
	}
}

} // namespace

void GivenReference::Load(Scratch& scratch, const DecimateInput& input, const Surface& surface)
{
	numVertices = input.numRefVertices;
	size_t numGiven = input.numRefFaces;
	const Given<float> positions(input.refPositions, 3 * numVertices, input.onDevice);
	const Given<uint32_t> faces(input.refFaces, 3 * numGiven, input.onDevice);
	const float* position = positions.Data();
	const uint32_t* given = faces.Data();
	Array<float> tolerance, morePositions;
	Array<uint32_t> moreFaces, kept;
	tolerance.Upload(input.refMaxError, numVertices);
	const uint32_t* source = surface.faceSource.Data();
	Array<uint32_t> fills;
	const uint32_t numFills = source ? Select(scratch, surface.numFaces, fills, [=] __device__(uint32_t f) { return source[f] == kNone; }) : 0;
	if (numFills > 0) {
		// the reference has the holes that were closed: their fills join it, each
		// vertex with the bound it has
		const uint32_t* vertexOf = surface.vertex.Data();
		Array<uint32_t> ends, marks(surface.numVertices);
		const uint32_t* fill = fills.Data();
		uint32_t* mark = marks.Data();
		ForEach(surface.numVertices, [=] __device__(uint32_t v) { mark[v] = kNone; });
		ForEach(3 * numFills, [=] __device__(uint32_t i) { mark[vertexOf[3 * fill[i / 3] + i % 3]] = 0; });
		const uint32_t numEnds = Select(scratch, surface.numVertices, ends, [=] __device__(uint32_t v) { return mark[v] != kNone; });
		const uint32_t numBefore = static_cast<uint32_t>(numVertices), numFacesBefore = static_cast<uint32_t>(numGiven);
		numVertices += numEnds;
		numGiven += numFills;
		morePositions.Resize(3 * numVertices);
		moreFaces.Resize(3 * numGiven);
		tolerance.Extend(numVertices);
		const uint32_t* end = ends.Data();
		const float4* meshAt = surface.at.Data();
		float *to = morePositions.Data(), *limit = tolerance.Data() + numBefore;
		uint32_t* corner = moreFaces.Data();
		ForEach(3 * size_t(numBefore), [=] __device__(uint32_t i) { to[i] = position[i]; });
		ForEach(numEnds, [=] __device__(uint32_t i) {
			const float4 at = meshAt[end[i]];
			to[3 * (numBefore + i)] = at.x;
			to[3 * (numBefore + i) + 1] = at.y;
			to[3 * (numBefore + i) + 2] = at.z;
			limit[i] = fminf(fabsf(at.w), FLT_MAX);
			mark[end[i]] = numBefore + i;
		});
		ForEach(3 * numGiven, [=] __device__(uint32_t h) { corner[h] = h / 3 < numFacesBefore ? given[h] : mark[vertexOf[3 * fill[h / 3 - numFacesBefore] + h % 3]]; });
		position = to;
		given = corner;
	}
	const auto At = [=] __device__(uint32_t v) { return float3{position[3 * v], position[3 * v + 1], position[3 * v + 2]}; };
	const auto Take = [&] {
		numFaces = kept.Size();
		vertex.Resize(3 * numFaces);
		const uint32_t* keep = kept.Data();
		uint32_t* to = vertex.Data();
		ForEach(3 * numFaces, [=] __device__(uint32_t h) { to[h] = given[3 * keep[h / 3] + h % 3]; });
	};
	// (a face without area, or with a vertex nowhere, is no surface)
	const auto IsSurface = [=] __device__(uint32_t f) {
		const uint32_t a = given[3 * f], b = given[3 * f + 1], c = given[3 * f + 2];
		const float3 sum = At(a) + At(b) + At(c);
		return a != b && b != c && c != a && isfinite(sum.x) && isfinite(sum.y) && isfinite(sum.z);
	};
	Select(scratch, numGiven, kept, IsSurface);
	Take();

	// what each vertex is held to, over all of it
	{
		float* limit = tolerance.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) { limit[v] = limit[v] > 0 ? limit[v] : -1.f; });
		twin.Resize(3 * numFaces);
		Spread(tolerance, {vertex.Data(), twin.Data(), nullptr}, numVertices, numFaces);
	}

	// and then only the faces that the mesh may reach
	Array<Box> boxes(1);
	Array<float> most(1);
	{
		const float* limit = tolerance.Data();
		const float4* meshAt = surface.at.Data();
		Array<uint32_t> bits(7);
		uint32_t* extent = bits.Data();
		const auto Ordered = [] __device__(float value) { const uint32_t b = __float_as_uint(value); return b >> 31 ? ~b : b | 0x80000000u; };
		ForEach(7, [=] __device__(uint32_t i) { extent[i] = 0; });
		ForEach(surface.numVertices, [=] __device__(uint32_t v) {
			const float p[3]{meshAt[v].x, meshAt[v].y, meshAt[v].z};
			for (int axis = 0; axis < 3; ++axis)
				if (isfinite(p[axis])) {
					atomicMax(&extent[axis], Ordered(p[axis]));
					atomicMax(&extent[3 + axis], Ordered(-p[axis]));
				}
		});
		ForEach(numVertices, [=] __device__(uint32_t v) { atomicMax(&extent[6], __float_as_uint(limit[v])); });
		Box* box = boxes.Data();
		float* furthest = most.Data();
		ForEach(1, [=] __device__(uint32_t) {
			const auto Value = [&](int i) { return __uint_as_float(extent[i] >> 31 ? extent[i] & 0x7fffffffu : ~extent[i]); };
			box->high = {Value(0), Value(1), Value(2)};
			box->low = {-Value(3), -Value(4), -Value(5)};
			*furthest = kShareOfGiven * sqrtf(__uint_as_float(extent[6]));
		});
		reach = most.At(0);
		const float margin = reach * 1.01f;
		Select(scratch, numGiven, kept, [=] __device__(uint32_t f) {
			if (!IsSurface(f))
				return false;
			Box around;
			for (int c = 0; c < 3; ++c)
				around.Add(At(given[3 * f + c]));
			return around.Near(*box, margin);
		});
		Take();
	}

	// vertices at one place are one, held to the smallest tolerance of them
	{
		Array<unsigned long long> keys(numVertices);
		Array<uint32_t> order(numVertices), names(numVertices);
		unsigned long long* key = keys.Data();
		uint32_t *by = order.Data(), *name = names.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) {
			key[v] = PlaceKey(At(v));
			by[v] = v;
		});
		SortPairs(scratch, keys, order, 64);
		key = keys.Data();
		by = order.Data();
		ForEach(numVertices, [=] __device__(uint32_t i) {
			const uint32_t v = by[i];
			name[v] = v;
			for (uint32_t k = i; k > 0 && key[k - 1] == key[i]; --k)
				if (Same(At(by[k - 1]), At(v)))
					name[v] = by[k - 1];
		});
		at.Resize(numVertices);
		float* limit = tolerance.Data();
		float4* to = at.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) { atomicMin(reinterpret_cast<uint32_t*>(limit) + name[v], __float_as_uint(limit[v])); });
		ForEach(numVertices, [=] __device__(uint32_t v) {
			const float3 p = At(v);
			to[v] = {p.x, p.y, p.z, kShareOfGiven * sqrtf(limit[name[v]])};
		});
		uint32_t* corner = vertex.Data();
		ForEach(3 * numFaces, [=] __device__(uint32_t h) { corner[h] = name[corner[h]]; });
	}
	twin.Resize(3 * numFaces);
	Pair(scratch, numVertices, numFaces, {vertex.Data(), twin.Data(), nullptr});

	// the open edges of the mesh behind it, each a face of its two vertices
	const Connectivity mesh = surface.View();
	const uint32_t numOpen = Select(scratch, 3 * surface.numFaces, outline, [=] __device__(uint32_t h) { return mesh.twin[h] == kNone; });
	vertex.Resize(3 * (numFaces + numOpen), true);
	twin.Resize(3 * (numFaces + numOpen), true);
	at.Resize(numVertices + 2 * size_t(numOpen), true);
	{
		const uint32_t* open = outline.Data();
		const float4* from = surface.at.Data();
		const float* limit = surface.tolerance.Data();
		uint32_t *corner = vertex.Data() + 3 * numFaces, *across = twin.Data() + 3 * numFaces;
		float4* to = at.Data() + numVertices;
		const uint32_t first = static_cast<uint32_t>(numVertices);
		ForEach(numOpen, [=] __device__(uint32_t i) {
			const uint32_t ends[2]{mesh.vertex[open[i]], mesh.Head(open[i])};
			for (int k = 0; k < 2; ++k)
				to[2 * i + k] = {from[ends[k]].x, from[ends[k]].y, from[ends[k]].z, kShare * sqrtf(limit[ends[k]])};
			for (int c = 0; c < 3; ++c) {
				corner[3 * i + c] = first + 2 * i + (c > 0 ? 1 : 0);
				across[3 * i + c] = kNone;
			}
		});
	}
	tree.Build(scratch, {vertex.Data(), at.Data()}, numFaces);
}

void GivenReference::Place(Scratch& scratch, const Surface& surface, uint32_t* home)
{
	const size_t numMesh = surface.numVertices, numMeshFaces = surface.numFaces;
	const float4* meshAt = surface.at.Data();
	const uint32_t* meshVertex = surface.vertex.Data();
	meshTree.Build(scratch, {meshVertex, meshAt}, numMeshFaces);

	const Reference input = View();
	const TreeView mesh = meshTree.View();
	holder.Resize(numVertices);
	Array<float> gaps(numVertices), homeGaps(numMesh);
	uint32_t* held = holder.Data();
	float *gap = gaps.Data(), *homeGap = homeGaps.Data();
	Array<uint8_t> uses(numVertices);
	uint8_t* used = uses.Data();
	ForEach(numVertices, [=] __device__(uint32_t r) { used[r] = 0; });
	ForEach(3 * numFaces, [=] __device__(uint32_t h) { used[input.mesh.vertex[h]] = 1; });
	ForEach(numVertices, [=] __device__(uint32_t r) {
		held[r] = kNone;
		if (!used[r])
			return;
		const Nearest found = mesh.NearestTo(Xyz(input.at[r]), input.at[r].w * input.at[r].w);
		held[r] = found.face;
		gap[r] = found.distanceSq;
	});
	const auto Within = [=] __device__(uint32_t v) { const float there = input.ToleranceOf(home[v]); return homeGap[v] <= there * there; };
	ForEach(numMesh, [=] __device__(uint32_t v) {
		const Nearest found = input.tree.NearestTo(Xyz(meshAt[v]), input.reach * input.reach);
		home[v] = found.face;
		homeGap[v] = found.distanceSq;
		if (home[v] != kNone && !Within(v))
			home[v] = kNone;
	});

	// A vertex of the mesh with a smaller bound than the reference has under it holds the
	// reference to it, there and where a face at the vertex is the nearest.
	Array<float> bounds(numMesh), lowered(numVertices);
	Array<uint32_t> anys(1);
	float *bound = bounds.Data(), *low = lowered.Data();
	uint32_t* any = anys.Data();
	ForEach(1, [=] __device__(uint32_t) { *any = 0; });
	ForEach(numMesh, [=] __device__(uint32_t v) {
		bound[v] = FLT_MAX;
		const float own = kShareOfGiven * sqrtf(fabsf(meshAt[v].w));
		if (home[v] == kNone || !(own > 0) || !(own < input.ToleranceOf(home[v])))
			return;
		bound[v] = own;
		*any = 1;
	});
	if (anys.At(0) == 0)
		return;
	ForEach(numVertices, [=] __device__(uint32_t r) {
		low[r] = input.at[r].w;
		for (int c = 0; held[r] != kNone && c < 3; ++c)
			low[r] = fminf(low[r], bound[meshVertex[3 * held[r] + c]]);
	});
	ForEach(numMesh, [=] __device__(uint32_t v) {
		for (int c = 0; bound[v] != FLT_MAX && c < 3; ++c)
			atomicMin(reinterpret_cast<uint32_t*>(low) + input.mesh.vertex[3 * home[v] + c], __float_as_uint(bound[v]));
	});
	ForEach(numVertices, [=] __device__(uint32_t r) {
		input.at[r].w = low[r];
		if (held[r] != kNone && !(gap[r] <= low[r] * low[r]))
			held[r] = kNone;
	});
	ForEach(numMesh, [=] __device__(uint32_t v) {
		if (home[v] != kNone && !Within(v))
			home[v] = kNone;
	});
}

size_t GivenReference::Hold(Scratch& scratch, const Surface& surface, const uint32_t* home, const Stretches& pieces)
{
	const Reference input = View();
	const TreeView mesh = meshTree.View();
	Array<uint32_t> edges, offsets;
	const uint32_t numEdges = Select(scratch, 3 * numFaces, edges, [=] __device__(uint32_t h) { return input.mesh.twin[h] > h; });
	offsets.Resize(numEdges + size_t(1));
	// a half-edge that leaves each vertex no stretch reaches
	Array<uint32_t> lefts(numVertices);
	const uint32_t* edge = edges.Data();
	uint32_t *offset = offsets.Data(), *left = lefts.Data();
	const uint32_t* held = holder.Data();
	ForEach(numVertices, [=] __device__(uint32_t r) { left[r] = kNone; });
	ForEach(3 * numFaces, [=] __device__(uint32_t h) { atomicMin(&left[input.mesh.vertex[h]], h); });
	ForEach(numEdges, [=] __device__(uint32_t e) {
		offset[e] = 0;
		EachStretch(input, mesh, edge[e], [&](uint32_t, float from, float to, bool) {
			++offset[e];
			if (from <= 0)
				left[input.mesh.vertex[edge[e]]] = kNone;
			if (to >= 1)
				left[input.mesh.Head(edge[e])] = kNone;
		});
	});
	const size_t numAlong = Offsets(scratch, offset, numEdges);
	Array<uint32_t> alones;
	const uint32_t numAlone = Select(scratch, numVertices, alones, [=] __device__(uint32_t r) { return left[r] != kNone && held[r] != kNone; });
	const size_t numOpen = outline.Size(), numPieces = numAlong + numAlone + numOpen;
	for (Array<uint32_t>* row : {&pieces.edge, &pieces.holder, &pieces.before, &pieces.after})
		row->Resize(numPieces);
	for (Array<float>* row : {&pieces.from, &pieces.to})
		row->Resize(numPieces);
	const Pieces to{pieces.edge.Data(), pieces.holder.Data(), pieces.from.Data(), pieces.to.Data(), pieces.before.Data(), pieces.after.Data()};
	ForEach(numEdges, [=] __device__(uint32_t e) {
		uint32_t at = offset[e];
		EachStretch(input, mesh, edge[e], [&](uint32_t face, float from, float end, bool goesOn) {
			to.edge[at] = edge[e];
			to.holder[at] = 3 * face;
			to.from[at] = from;
			to.to[at] = end;
			to.before[at] = goesOn ? at - 1 : kNone;
			to.after[at] = kNone;
			if (goesOn)
				to.after[at - 1] = at;
			++at;
		});
	});
	const uint32_t* alone = alones.Data();
	ForEach(numAlone, [=] __device__(uint32_t i) {
		const uint32_t k = static_cast<uint32_t>(numAlong) + i;
		to.edge[k] = left[alone[i]];
		to.holder[k] = 3 * held[alone[i]];
		to.from[k] = to.to[k] = 0;
		to.before[k] = to.after[k] = kNone;
	});
	const uint32_t* open = outline.Data();
	const Connectivity came = surface.View();
	ForEach(numOpen, [=] __device__(uint32_t i) {
		const uint32_t k = static_cast<uint32_t>(numAlong) + numAlone + i;
		to.edge[k] = input.outline + 3 * i;
		to.holder[k] = open[i];
		to.from[k] = 0;
		to.to[k] = 1;
		to.before[k] = to.after[k] = kNone;
		// the smaller of the two bounds
		const uint32_t ends[2]{came.vertex[open[i]], came.Head(open[i])};
		for (int c = 0; c < 2; ++c)
			if (home[ends[c]] != kNone) {
				float& held = input.at[input.mesh.vertex[to.edge[k] + c]].w;
				held = fminf(held, kShare / kShareOfGiven * input.ToleranceOf(home[ends[c]]));
			}
	});
	outline.Free();
	meshTree.Free();
	holder.Free();
	return numPieces;
}

} // namespace gpu
} // namespace halfmesh
