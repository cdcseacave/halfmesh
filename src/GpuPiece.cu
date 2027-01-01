/*
* GpuPiece.cu
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuPiece.cuh"

namespace halfmesh {
namespace gpu {

namespace {

// Per face the lowest face of its component, which stands for it.
void FindComponents(const Surface& surface, Array<uint32_t>& components)
{
	components.Resize(surface.numFaces);
	const Connectivity mesh = surface.View();
	uint32_t* component = components.Data();
	const Groups joined{component};
	ForEach(surface.numFaces, [=] __device__(uint32_t f) { component[f] = f; });
	ForEach(3 * surface.numFaces, [=] __device__(uint32_t h) {
		if (mesh.twin[h] != kNone && mesh.twin[h] > h)
			joined.Join(h / 3, mesh.twin[h] / 3);
	});
	ForEach(surface.numFaces, [=] __device__(uint32_t f) { component[f] = joined.First(f); });
}

// The number of faces and the surface of each component, at the face that stands for it.
// The areas are added as integers, in a unit of the component's own: a sum of floats is
// another one in another order.
void MeasureComponents(const Surface& surface, const Array<uint32_t>& components, Array<uint32_t>& sizes, Array<double>& areas)
{
	const size_t numFaces = surface.numFaces;
	sizes.Resize(numFaces);
	areas.Resize(numFaces);
	Array<float> largest(numFaces);
	Array<unsigned long long> sums(numFaces);
	const uint32_t *component = components.Data(), *vertex = surface.vertex.Data();
	const float4* at = surface.at.Data();
	uint32_t* size = sizes.Data();
	double* area = areas.Data();
	float* most = largest.Data();
	unsigned long long* sum = sums.Data();
	const auto AreaOf = [=] __device__(uint32_t f) {
		const float4 a = at[vertex[3 * f]], b = at[vertex[3 * f + 1]], c = at[vertex[3 * f + 2]];
		const double u[3]{double(b.x) - a.x, double(b.y) - a.y, double(b.z) - a.z}, v[3]{double(c.x) - a.x, double(c.y) - a.y, double(c.z) - a.z};
		const double n[3]{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
		return .5 * sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
	};
	ForEach(numFaces, [=] __device__(uint32_t f) {
		size[f] = 0;
		most[f] = 0;
		sum[f] = 0;
	});
	// (the floats that are not negative, and the one that is no number, are in the
	// order of their bits)
	ForEach(numFaces, [=] __device__(uint32_t f) {
		atomicAdd(&size[component[f]], 1u);
		atomicMax(reinterpret_cast<uint32_t*>(most) + component[f], __float_as_uint(fabsf(static_cast<float>(AreaOf(f)))));
	});
	const auto UnitOf = [=] __device__(uint32_t f) { return double(most[f]) * size[f] / double(1ull << 62); };
	ForEach(numFaces, [=] __device__(uint32_t f) {
		const uint32_t of = component[f];
		if (most[of] > 0 && isfinite(most[of]))
			atomicAdd(&sum[of], static_cast<unsigned long long>(AreaOf(f) / UnitOf(of) + .5));
	});
	ForEach(numFaces, [=] __device__(uint32_t f) { area[f] = isfinite(most[f]) ? double(sum[f]) * UnitOf(f) : double(NAN); });
}

// A vertex for each that is on the rim of a hole to close, from the open half-edges.
void MarkRims(Scratch& scratch, const DecimateInput& input, const Surface& surface, Array<uint8_t>& rims)
{
	rims.Resize(surface.numVertices);
	uint8_t* rim = rims.Data();
	ForEach(surface.numVertices, [=] __device__(uint32_t v) { rim[v] = 0; });
	const Connectivity mesh = surface.View();
	Array<uint32_t> opens;
	const uint32_t numOpen = Select(scratch, 3 * surface.numFaces, opens, [=] __device__(uint32_t h) { return mesh.twin[h] == kNone; });
	const Given<uint8_t> excluded(input.exclude, input.numVertices, input.onDevice), onlys(input.only, input.numVertices, input.onDevice);
	Array<uint32_t> loops(numOpen), sizes(numOpen);
	Array<uint8_t> refusals(numOpen);
	const uint32_t *open = opens.Data(), *source = surface.source.Data();
	const uint8_t *exclude = excluded.Data(), *only = onlys.Data();
	uint32_t *loop = loops.Data(), *size = sizes.Data();
	uint8_t* refused = refusals.Data();
	const Groups joined{loop};
	ForEach(numOpen, [=] __device__(uint32_t i) {
		loop[i] = i;
		size[i] = 0;
		refused[i] = 0;
	});
	ForEach(numOpen, [=] __device__(uint32_t i) {
		// the one that ends where this one starts
		uint32_t before = Previous(open[i]);
		while (mesh.twin[before] != kNone)
			before = Previous(mesh.twin[before]);
		uint32_t low = 0, high = numOpen - 1;
		while (low < high) {
			const uint32_t middle = (low + high) / 2;
			if (open[middle] < before)
				low = middle + 1;
			else
				high = middle;
		}
		joined.Join(i, low);
	});
	ForEach(numOpen, [=] __device__(uint32_t i) { loop[i] = joined.First(i); });
	ForEach(numOpen, [=] __device__(uint32_t i) {
		const uint32_t of = source[mesh.vertex[open[i]]];
		atomicAdd(&size[loop[i]], 1u);
		if ((exclude && exclude[of]) || (only && !only[of]))
			refused[loop[i]] = 1;
	});
	const uint32_t most = input.maxHoleEdges;
	ForEach(numOpen, [=] __device__(uint32_t i) {
		const uint32_t of = loop[i];
		if (!refused[of] && size[of] >= 3 && (most == 0 || size[of] <= most))
			rim[mesh.vertex[open[i]]] = 1;
	});
}

} // namespace

unsigned CloseHoles(Scratch& scratch, const DecimateInput& input, Surface& surface)
{
	const size_t numVertices = surface.numVertices, numFaces = surface.numFaces;
	Array<uint8_t> rims;
	MarkRims(scratch, input, surface, rims);
	const uint8_t* rim = rims.Data();
	Array<uint32_t> faces, corners;
	Array<uint8_t> strips(numFaces);
	uint8_t* inStrip = strips.Data();
	{
		// All faces of the rims and of the vertices next to them: with only some of its
		// faces a vertex is split on the host, and is no longer seen to be next to two
		// copies of a point, which then must not become one.
		const uint32_t* vertex = surface.vertex.Data();
		Array<uint8_t> besides(numVertices);
		uint8_t* beside = besides.Data();
		ForEach(numVertices, [=] __device__(uint32_t v) { beside[v] = 0; });
		ForEach(numFaces, [=] __device__(uint32_t f) {
			if (rim[vertex[3 * f]] || rim[vertex[3 * f + 1]] || rim[vertex[3 * f + 2]])
				beside[vertex[3 * f]] = beside[vertex[3 * f + 1]] = beside[vertex[3 * f + 2]] = 1;
		});
		ForEach(numFaces, [=] __device__(uint32_t f) { inStrip[f] = beside[vertex[3 * f]] || beside[vertex[3 * f + 1]] || beside[vertex[3 * f + 2]]; });
	}
	const uint32_t numStripFaces = Select(scratch, numFaces, faces, [=] __device__(uint32_t f) { return inStrip[f] != 0; });
	if (numStripFaces == 0)
		return 0;

	HoleStrip strip;
	{
		Array<uint32_t> components, sizes, places(numVertices);
		Array<double> areas;
		FindComponents(surface, components);
		MeasureComponents(surface, components, sizes, areas);
		const uint32_t *face = faces.Data(), *component = components.Data(), *vertex = surface.vertex.Data();
		const double* area = areas.Data();
		uint32_t* place = places.Data();
		// the vertices in use, each by a half-edge that leaves it
		ForEach(numVertices, [=] __device__(uint32_t v) { place[v] = kNone; });
		ForEach(3 * numStripFaces, [=] __device__(uint32_t i) { atomicMin(&place[vertex[3 * face[i / 3] + i % 3]], 3 * face[i / 3] + i % 3); });
		const uint32_t size = Select(scratch, numVertices, corners, [=] __device__(uint32_t v) { return place[v] != kNone; });
		Array<float> positions(3 * size_t(size)), bounds(size);
		Array<uint8_t> onRims(size);
		Array<double> around(size);
		Array<uint32_t> indices(3 * size_t(numStripFaces));
		const uint32_t* corner = corners.Data();
		const float4* at = surface.at.Data();
		float *p = positions.Data(), *bound = bounds.Data();
		uint8_t* onRim = onRims.Data();
		double* areaAt = around.Data();
		uint32_t* index = indices.Data();
		ForEach(size, [=] __device__(uint32_t i) {
			const uint32_t v = corner[i];
			p[3 * i] = at[v].x;
			p[3 * i + 1] = at[v].y;
			p[3 * i + 2] = at[v].z;
			bound[i] = at[v].w;
			onRim[i] = rim[v];
			areaAt[i] = area[component[place[v] / 3]];
		});
		ForEach(size, [=] __device__(uint32_t i) { place[corner[i]] = i; });
		ForEach(3 * numStripFaces, [=] __device__(uint32_t i) { index[i] = place[vertex[3 * face[i / 3] + i % 3]]; });
		positions.Download(strip.positions);
		bounds.Download(strip.maxError);
		onRims.Download(strip.rim);
		around.Download(strip.area);
		indices.Download(strip.faces);
	}
	input.closeHoles(strip);
	if (strip.numClosed == 0)
		return 0;

	// back to where they were, and the new ones behind all
	const uint32_t numCorners = static_cast<uint32_t>(corners.Size()), firstVertex = static_cast<uint32_t>(numVertices), firstFace = static_cast<uint32_t>(numFaces);
	const size_t numNew = strip.newMaxError.size(), numAll = strip.faces.size() / 3;
	surface.numVertices += numNew;
	surface.numFaces += numAll - numStripFaces;
	if (numNew > 0) {
		surface.at.Extend(surface.numVertices);
		surface.source.Extend(surface.numVertices);
		Array<float> positions, bounds;
		positions.Upload(strip.newPositions.data(), 3 * numNew);
		bounds.Upload(strip.newMaxError.data(), numNew);
		const float *p = positions.Data(), *bound = bounds.Data();
		float4* at = surface.at.Data() + numVertices;
		uint32_t* source = surface.source.Data() + numVertices;
		ForEach(numNew, [=] __device__(uint32_t i) {
			at[i] = {p[3 * i], p[3 * i + 1], p[3 * i + 2], bound[i]};
			source[i] = kNone;
		});
	}
	if (surface.faceSource.Size() == 0) {
		surface.faceSource.Resize(surface.numFaces);
		uint32_t* source = surface.faceSource.Data();
		ForEach(numFaces, [=] __device__(uint32_t f) { source[f] = f; });
	} else {
		surface.faceSource.Extend(surface.numFaces);
	}
	surface.vertex.Extend(3 * surface.numFaces);
	surface.twin.Extend(3 * surface.numFaces);
	Array<uint32_t> indices, sides;
	indices.Upload(strip.faces.data(), strip.faces.size());
	const uint32_t *index = indices.Data(), *corner = corners.Data(), *face = faces.Data();
	uint32_t* source = surface.faceSource.Data();
	const Connectivity mesh = surface.View();
	// (the host may turn a face, so that all of its edges are paired again)
	Select(scratch, 3 * surface.numFaces, sides, [=] __device__(uint32_t h) { return h / 3 >= firstFace || inStrip[h / 3] || (mesh.twin[h] != kNone && inStrip[mesh.twin[h] / 3]); });
	const uint32_t* side = sides.Data();
	ForEach(sides.Size(), [=] __device__(uint32_t i) { mesh.twin[side[i]] = kNone; });
	ForEach(3 * numAll, [=] __device__(uint32_t i) {
		const uint32_t f = i / 3 < numStripFaces ? face[i / 3] : firstFace + i / 3 - numStripFaces;
		mesh.vertex[3 * f + i % 3] = index[i] < numCorners ? corner[index[i]] : firstVertex + index[i] - numCorners;
		if (f >= firstFace)
			source[f] = kNone;
	});
	PairSides(scratch, surface.numVertices, mesh, sides);
	return strip.numClosed;
}

unsigned RemoveSmallComponents(Scratch& scratch, const DecimateInput& input, Surface& surface)
{
	const size_t numFaces = surface.numFaces;
	Array<uint32_t> components, sizes, places;
	FindComponents(surface, components);
	const uint32_t* component = components.Data();
	if (Select(scratch, numFaces, places, [=] __device__(uint32_t f) { return component[f] == f; }) <= 1)
		return 0; // the last one stays
	Array<double> areas;
	MeasureComponents(surface, components, sizes, areas);
	const Given<uint8_t> keeps(input.keep, input.numVertices, input.onDevice);
	Array<uint8_t> marks(numFaces);
	uint8_t* isSmall = marks.Data();
	const uint8_t* keep = keeps.Data();
	const uint32_t *size = sizes.Data(), *vertex = surface.vertex.Data(), *source = surface.source.Data();
	const double *area = areas.Data(), minArea = input.minArea;
	const uint32_t minFaces = input.minFaces;
	ForEach(numFaces, [=] __device__(uint32_t f) { isSmall[f] = (minFaces == 0 || size[f] < minFaces) && (!(minArea > 0) || area[f] < minArea); });
	if (keep)
		ForEach(3 * numFaces, [=] __device__(uint32_t h) {
			if (source[vertex[h]] != kNone && keep[source[vertex[h]]])
				isSmall[component[h / 3]] = 0;
		});
	const unsigned numSmall = Select(scratch, numFaces, places, [=] __device__(uint32_t f) { return component[f] == f && isSmall[f]; });
	if (numSmall > 0) {
		Select(scratch, numFaces, places, [=] __device__(uint32_t f) { return !isSmall[component[f]]; });
		surface.TakeFaces(places);
	}
	return numSmall;
}

} // namespace gpu
} // namespace halfmesh
