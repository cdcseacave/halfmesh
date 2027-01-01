/*
* GpuTree.cu
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuTree.cuh"

namespace halfmesh {
namespace gpu {

namespace {

constexpr int kAxisBits = 21;

__device__ unsigned long long Spread3(unsigned long long x)
{
	x = (x | x << 32) & 0x1f00000000ffffull;
	x = (x | x << 16) & 0x1f0000ff0000ffull;
	x = (x | x << 8) & 0x100f00f00f00f00full;
	x = (x | x << 4) & 0x10c30c30c30c30c3ull;
	return (x | x << 2) & 0x1249249249249249ull;
}

// the leading bits the keys of two leaves share, equal ones told apart by their order
__device__ int Shared(const unsigned long long* keys, int64_t size, int64_t i, int64_t j)
{
	if (j < 0 || j >= size)
		return -1;
	const unsigned long long differ = keys[i] ^ keys[j];
	return differ ? __clzll(differ) : 64 + __clz(static_cast<uint32_t>(i) ^ static_cast<uint32_t>(j));
}

} // namespace

void Tree::Build(Scratch& scratch, const Triangles& over, size_t size)
{
	numFaces = size;
	triangles = over;
	if (size == 0)
		return;
	const size_t numInner = size - 1;
	boxes.Resize(size + numInner);
	children.Resize(numInner);
	faces.Resize(size);
	const Triangles all = over;
	Box* box = boxes.Data();
	uint32_t* face = faces.Data();

	Array<unsigned long long> keys(size);
	{
		// (floats in the order of their bits, once those below zero are turned around)
		Array<uint32_t> extent(6);
		uint32_t* most = extent.Data();
		const auto Ordered = [] __device__(float value) { const uint32_t bits = __float_as_uint(value); return bits >> 31 ? ~bits : bits | 0x80000000u; };
		ForEach(6, [=] __device__(uint32_t i) { most[i] = 0; });
		ForEach(3 * size, [=] __device__(uint32_t i) {
			const float4 p = all.at[all.vertex[i]];
			const float at[3]{p.x, p.y, p.z};
			for (int axis = 0; axis < 3; ++axis)
				if (isfinite(at[axis])) {
					atomicMax(&most[axis], Ordered(at[axis]));
					atomicMax(&most[3 + axis], Ordered(-at[axis]));
				}
		});
		unsigned long long* key = keys.Data();
		ForEach(size, [=] __device__(uint32_t f) {
			const auto Value = [&](int i) { const uint32_t bits = most[i]; return __uint_as_float(bits >> 31 ? bits & 0x7fffffffu : ~bits); };
			float3 corner[3];
			all.Corners(f, corner);
			const float3 sum = corner[0] + corner[1] + corner[2];
			const float center[3]{sum.x / 3, sum.y / 3, sum.z / 3};
			const float across = fmaxf(fmaxf(Value(0) + Value(3), Value(1) + Value(4)), Value(2) + Value(5));
			key[f] = 0;
			for (int axis = 0; axis < 3; ++axis) {
				const float share = across > 0 ? (center[axis] + Value(3 + axis)) / across : 0.f;
				const float cell = fminf(fmaxf(share, 0.f), 1.f) * ((1 << kAxisBits) - 1);
				key[f] |= Spread3(static_cast<unsigned long long>(cell)) << axis;
			}
			face[f] = f;
		});
	}
	SortPairs(scratch, keys, faces, 3 * kAxisBits);
	face = faces.Data();
	const unsigned long long* key = keys.Data();

	Array<uint32_t> parents(size + numInner), visits(numInner);
	uint32_t *parent = parents.Data(), *visited = visits.Data();
	uint2* child = children.Data();
	ForEach(numInner, [=] __device__(uint32_t node) {
		const int64_t i = node, n = static_cast<int64_t>(size);
		const int64_t d = Shared(key, n, i, i + 1) > Shared(key, n, i, i - 1) ? 1 : -1;
		const int least = Shared(key, n, i, i - d);
		int64_t most = 2;
		while (Shared(key, n, i, i + most * d) > least)
			most *= 2;
		int64_t length = 0;
		for (int64_t step = most / 2; step > 0; step /= 2)
			if (Shared(key, n, i, i + (length + step) * d) > least)
				length += step;
		const int64_t j = i + length * d;
		const int common = Shared(key, n, i, j);
		int64_t split = 0;
		for (int64_t step = (length + 1) / 2;; step = (step + 1) / 2) {
			if (Shared(key, n, i, i + (split + step) * d) > common)
				split += step;
			if (step == 1)
				break;
		}
		const int64_t middle = i + split * d + (d < 0 ? -1 : 0);
		const int64_t first = i < j ? i : j, last = i < j ? j : i;
		const uint32_t left = static_cast<uint32_t>(first == middle ? numInner + middle : middle);
		const uint32_t right = static_cast<uint32_t>(last == middle + 1 ? numInner + middle + 1 : middle + 1);
		child[node] = {left, right};
		parent[left] = parent[right] = node;
		visited[node] = 0;
	});
	ForEach(size, [=] __device__(uint32_t leaf) {
		Box around;
		for (int c = 0; c < 3; ++c) {
			const float4 p = all.at[all.vertex[3 * face[leaf] + c]];
			around.Add(float3{p.x, p.y, p.z});
		}
		uint32_t node = static_cast<uint32_t>(numInner) + leaf;
		box[node] = around;
		// the second to come has the boxes of both
		while (node != 0) {
			node = parent[node];
			__threadfence();
			if (atomicAdd(&visited[node], 1u) == 0)
				return;
			__threadfence();
			around = box[child[node].x];
			around.Add(box[child[node].y]);
			box[node] = around;
		}
	});
}

} // namespace gpu
} // namespace halfmesh
