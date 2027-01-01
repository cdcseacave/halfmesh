/*
* GpuMesh.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Connectivity in device memory: half-edge 3f + c leaves corner c of face f, and
// names its vertex and the half-edge across. Library-internal header, for CUDA
// sources only.
#pragma once

#include "GpuArray.cuh"
#include "GpuGeometry.cuh"

namespace halfmesh {
namespace gpu {

constexpr uint32_t kNone = 0xFFFFFFFFu;
// The most faces at a vertex the kernels hold at a time. An edge whose collapse
// would pass it stays.
constexpr int kMostFaces = 48;

__host__ __device__ inline uint32_t Next(uint32_t h) { return h % 3 == 2 ? h - 2 : h + 1; }
__host__ __device__ inline uint32_t Previous(uint32_t h) { return h % 3 == 0 ? h + 2 : h - 1; }

// the half-edges that leave a vertex, counter-clockwise; of an open fan from its
// open side on
struct Fan
{
	uint32_t out[kMostFaces];
	int size{0};
	bool open{false}, whole{true}; // whole: false when there are more
};

struct Connectivity
{
	uint32_t* vertex; // where each half-edge starts; kNone in a face that is gone
	uint32_t* twin; // kNone: open
	uint32_t* leaving; // per vertex, one that leaves it

	__device__ uint32_t Head(uint32_t h) const { return vertex[Next(h)]; }
	__device__ uint32_t Third(uint32_t h) const { return vertex[Previous(h)]; }
	// the half-edge that stands for an edge
	__device__ uint32_t EdgeOf(uint32_t h) const { return twin[h] < h ? twin[h] : h; }

	__device__ void Gather(uint32_t v, Fan& fan) const { GatherFrom(leaving[v], fan); }
	// the fan a half-edge leaves its vertex in
	__device__ void GatherFrom(uint32_t start, Fan& fan) const
	{
		uint32_t h = start;
		fan.size = 0;
		fan.open = false;
		fan.whole = true;
		for (int turn = 0;; ++turn) {
			const uint32_t across = twin[h];
			if (across == kNone) {
				fan.open = true;
				break;
			}
			h = Next(across);
			if (h == start)
				break;
			if (turn > kMostFaces) {
				fan.whole = false;
				return;
			}
		}
		start = h;
		do {
			if (fan.size == kMostFaces) {
				fan.whole = false;
				return;
			}
			fan.out[fan.size++] = h;
			h = twin[Previous(h)];
		} while (h != kNone && h != start);
	}
	// fn(h) for each half-edge of the fan that `start` leaves its vertex in
	template <typename Fn>
	__device__ void Around(uint32_t start, const Fn& fn) const
	{
		uint32_t h = start;
		do {
			fn(h);
			h = twin[Previous(h)];
		} while (h != kNone && h != start);
		if (h == kNone)
			for (uint32_t across = twin[start]; across != kNone; across = twin[h]) {
				h = Next(across);
				fn(h);
			}
	}
	// the neighbours of the vertex of a fan, one more than faces when it is open
	__device__ int RingSize(const Fan& fan) const { return fan.size + (fan.open ? 1 : 0); }
	__device__ uint32_t Ring(const Fan& fan, int i) const { return i < fan.size ? Head(fan.out[i]) : Third(fan.out[fan.size - 1]); }
};

} // namespace gpu
} // namespace halfmesh
