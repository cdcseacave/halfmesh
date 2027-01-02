/*
* GpuTree.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// A binary tree of boxes over triangles, to find the near ones: along the Z-order of
// their centers, all nodes built at once (Karras 2012, "Maximizing Parallelism in the
// Construction of BVHs, Octrees, and k-d Trees"). Library-internal header, for CUDA
// sources only.
#pragma once

#include "GpuArray.cuh"
#include "GpuGeometry.cuh"

namespace halfmesh {
namespace gpu {

struct Box
{
	float3 low{FLT_MAX, FLT_MAX, FLT_MAX}, high{-FLT_MAX, -FLT_MAX, -FLT_MAX};

	__host__ __device__ void Add(float3 p)
	{
		low = {fminf(low.x, p.x), fminf(low.y, p.y), fminf(low.z, p.z)};
		high = {fmaxf(high.x, p.x), fmaxf(high.y, p.y), fmaxf(high.z, p.z)};
	}
	__host__ __device__ void Add(const Box& box)
	{
		Add(box.low);
		Add(box.high);
	}
	// whether some point of it may be this near to some point of the other
	__device__ bool Near(const Box& o, float distance) const
	{
		return low.x - distance <= o.high.x && o.low.x - distance <= high.x && low.y - distance <= o.high.y && o.low.y - distance <= high.y && low.z - distance <= o.high.z && o.low.z - distance <= high.z;
	}
	// whether the line p + d * t, for a t from `from` to `to`, may come this near to it
	__device__ bool Enters(float3 p, float3 d, float distance, float from, float to) const
	{
		const float at[3]{p.x, p.y, p.z}, along[3]{d.x, d.y, d.z};
		const float least[3]{low.x, low.y, low.z}, most[3]{high.x, high.y, high.z};
		for (int axis = 0; axis < 3; ++axis) {
			const float a = least[axis] - distance - at[axis], b = most[axis] + distance - at[axis];
			if (along[axis] == 0) {
				if (a > 0 || b < 0)
					return false;
				continue;
			}
			from = fmaxf(from, fminf(a / along[axis], b / along[axis]));
			to = fminf(to, fmaxf(a / along[axis], b / along[axis]));
		}
		return from <= to;
	}
	__device__ float DistanceSq(float3 p) const
	{
		return LengthSq({fmaxf(fmaxf(low.x - p.x, p.x - high.x), 0.f), fmaxf(fmaxf(low.y - p.y, p.y - high.y), 0.f), fmaxf(fmaxf(low.z - p.z, p.z - high.z), 0.f)});
	}
};

struct Nearest
{
	uint32_t face;
	float distanceSq;
};

// The inner nodes come first, the root at 0, and then a leaf per triangle.
struct TreeView
{
	// more than the bits two keys can differ in, those of the order of equal ones included
	static constexpr int kDepth = 96;

	uint32_t size; // triangles
	const Box* boxes;
	const uint2* children;
	const uint32_t* faces; // of the leaves
	Triangles triangles;

	__device__ void Corners(uint32_t face, float3 corner[3]) const { triangles.Corners(face, corner); }
	// fn(face) for each triangle whose box, and all around it, `enters` is true for
	template <typename Enters, typename Fn>
	__device__ void Each(const Enters& enters, const Fn& fn) const
	{
		uint32_t stack[kDepth];
		int top = 0;
		if (size > 0)
			stack[top++] = 0;
		while (top > 0) {
			const uint32_t node = stack[--top];
			if (!enters(boxes[node]))
				continue;
			if (node >= size - 1) {
				fn(faces[node - (size - 1)]);
				continue;
			}
			stack[top++] = children[node].y;
			stack[top++] = children[node].x;
		}
	}
	// the nearest triangle no further than `reachSq`; face ~0 when there is none
	__device__ Nearest NearestTo(float3 p, float reachSq) const
	{
		Nearest best{~0u, reachSq};
		struct Entry
		{
			uint32_t node;
			float distanceSq;
		} stack[kDepth];
		int top = 0;
		if (size > 0)
			stack[top++] = {0, boxes[0].DistanceSq(p)};
		while (top > 0) {
			const Entry entry = stack[--top];
			if (!(entry.distanceSq <= best.distanceSq))
				continue;
			if (entry.node >= size - 1) {
				const uint32_t face = faces[entry.node - (size - 1)];
				float3 corner[3];
				Corners(face, corner);
				const float distanceSq = TriangleDistanceSq(p, corner);
				if (distanceSq < best.distanceSq || (distanceSq == best.distanceSq && face < best.face))
					best = {face, distanceSq};
				continue;
			}
			Entry a{children[entry.node].x, boxes[children[entry.node].x].DistanceSq(p)};
			Entry b{children[entry.node].y, boxes[children[entry.node].y].DistanceSq(p)};
			if (b.distanceSq < a.distanceSq) {
				const Entry other = a;
				a = b;
				b = other;
			}
			stack[top++] = b;
			stack[top++] = a;
		}
		return best;
	}
};

class Tree
{
	public:
	// over `size` triangles, which have to outlive it where they are
	void Build(Scratch& scratch, const Triangles& over, size_t size);
	void Free()
	{
		boxes.Free();
		children.Free();
		faces.Free();
	}
	TreeView View() const { return {static_cast<uint32_t>(numFaces), boxes.Data(), children.Data(), faces.Data(), triangles}; }

	private:
	size_t numFaces{0};
	Array<Box> boxes;
	Array<uint2> children;
	Array<uint32_t> faces;
	Triangles triangles{};
};

} // namespace gpu
} // namespace halfmesh
