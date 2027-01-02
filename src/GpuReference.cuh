/*
* GpuReference.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// SimplifyParams::reference on the GPU, and how the mesh lies against it before
// anything is decimated: CallerReference over again. Library-internal header, for
// CUDA sources only.
#pragma once

#include "GpuCollapse.cuh"
#include "GpuSurface.cuh"

namespace halfmesh {
namespace gpu {

class GivenReference
{
	public:
	// Puts what of the reference may be within the tolerance of the mesh on the device.
	void Load(Scratch& scratch, const DecimateInput& input, const Surface& surface);

	// Which face of the reference is under each vertex of the mesh, `home`, and the
	// smaller of the two bounds at each place. Below, each in Pieces:
	void Place(Scratch& scratch, const Surface& surface, uint32_t* home);

	struct Stretches
	{
		Array<uint32_t>&edge, &holder;
		Array<float>&from, &to;
		Array<uint32_t>&before, &after;
	};
	// The stretches of its edges that are within the tolerance of the mesh, and the
	// open edges of the mesh. Returns the number of pieces.
	size_t Hold(Scratch& scratch, const Surface& surface, const uint32_t* home, const Stretches& pieces);

	Reference View() const { return {{vertex.Data(), twin.Data(), nullptr}, at.Data(), tree.View(), reach, true, static_cast<uint32_t>(3 * numFaces)}; }

	private:
	size_t numVertices{0}, numFaces{0}; // the outline of the mesh not counted
	Array<uint32_t> vertex, twin; // vertices at one place are one
	Array<uint32_t> outline; // the open half-edges of the mesh as it came
	Array<float4> at;
	Tree tree;
	float reach{0};
	// the mesh as it came, until Hold() is done
	Tree meshTree;
	Array<uint32_t> holder; // per vertex, the nearest face of the mesh within the tolerance
};

} // namespace gpu
} // namespace halfmesh
