/*
* GpuRun.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The host's side of a run on the GPU: the parameters as a task of GpuDecimator.h, and
// what comes back as a result. Library-internal header, for builds with HALFMESH_CUDA.
#pragma once

#include <halfmesh/Mesh.h>

namespace halfmesh {

namespace gpu {
struct HoleStrip;
} // namespace gpu

namespace detail {

// SimplifyArrays() for SimplifyDevice::Gpu, with an input that has faces.
SimplifyArraysResult SimplifyOnGpu(std::span<const HalfMesh::Vertex> vertices, std::span<const HalfMesh::Face> faces, const SimplifyParams& params);

// Mesh::DecimatePiece on the GPU, a friend of Mesh.
struct GpuRun
{
	// whether the GPU repairs in this way: as PieceParams has it by default
	static bool Repairs(const RepairParams& repair);
	// for a mesh that has faces, with `params` accepted
	static void Decimate(Mesh& mesh, const Mesh::PieceParams& params, Mesh::PieceResult* result);
	// closes the holes of a piece that is there, from the faces around them
	static void FillStrip(gpu::HoleStrip& strip, const Mesh::CloseHolesParams& params);
};

} // namespace detail
} // namespace halfmesh
