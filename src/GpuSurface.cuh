/*
* GpuSurface.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The input of a run on the GPU, made fit for it there: RepairArrays(), the locks
// and the tolerances of SimplifyInput. Library-internal header, for CUDA sources
// only.
#pragma once

#include "GpuDecimator.h"
#include "GpuMesh.cuh"

namespace halfmesh {
namespace gpu {

struct Surface
{
	size_t numVertices{0}, numFaces{0};
	Array<uint32_t> vertex, twin, leaving; // Connectivity
	Array<float4> at; // w: DecimatorPart::bound
	Array<float> tolerance; // squared, SimplifyInput::tolerance
	Array<uint32_t> source; // the caller's vertex
	size_t numSplit{0}, numDropped{0}; // vertices

	Connectivity View() const { return {vertex.Data(), twin.Data(), leaving.Data()}; }

	// Puts the input there and pairs its edges. Each fan of faces gets a vertex of
	// its own, and a vertex without a face goes. False when a face repeats a vertex
	// or another face, which is not repaired here.
	bool Load(Scratch& scratch, const DecimateInput& input);
};

// Pairs the half-edges of each edge that two faces have and run along in opposite
// directions. Returns whether all faces have three vertices and no two the same three.
bool Pair(Scratch& scratch, size_t numVertices, size_t numFaces, const Connectivity& mesh);

// SpreadTolerance(); below zero: none of its own.
void Spread(Array<float>& tolerance, const Connectivity& mesh, size_t numVertices, size_t numFaces);

} // namespace gpu
} // namespace halfmesh
