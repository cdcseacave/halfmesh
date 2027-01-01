/*
* GpuPiece.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The stages of a piece before its decimation: CloseHoles and RemoveSmallComponents of
// Mesh. Library-internal header, for CUDA sources only.
#pragma once

#include "GpuSurface.cuh"

namespace halfmesh {
namespace gpu {

// Finds the holes that the input asks for, has the host fill them and puts the fills
// into the surface. The number closed.
unsigned CloseHoles(Scratch& scratch, const DecimateInput& input, Surface& surface);

// Drops the components below every limit set. The number dropped.
unsigned RemoveSmallComponents(Scratch& scratch, const DecimateInput& input, Surface& surface);

} // namespace gpu
} // namespace halfmesh
