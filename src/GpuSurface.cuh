/*
* GpuSurface.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The input of a run on the GPU, made fit for it there: RepairArrays(), and once its
// holes are closed and its components dropped, the locks and the tolerances of
// SimplifyInput. Library-internal header, for CUDA sources only.
#pragma once

#include "GpuDecimator.h"
#include "GpuMesh.cuh"

namespace halfmesh {
namespace gpu {

struct Surface
{
	size_t numVertices{0}, numFaces{0};
	Array<uint32_t> vertex, twin, leaving; // Connectivity
	Array<float4> at; // w: the caller's bound; DecimatorPart::bound when finished
	Array<float> tolerance; // squared, SimplifyInput::tolerance
	Array<uint32_t> source; // the caller's vertex; kNone: one that closes a hole
	Array<uint32_t> faceSource; // likewise; empty: each is the caller's of its number
	size_t numSplit{0}, numDropped{0}, numDroppedFaces{0}; // as RepairStats

	Connectivity View() const { return {vertex.Data(), twin.Data(), leaving.Data()}; }

	// Puts the input there and pairs its edges. A face that repeats a vertex or
	// another face goes, and each fan of faces gets a vertex of its own. Vertices
	// without a face are still there, and `leaving` is not.
	void Load(Scratch& scratch, const DecimateInput& input);
	// only the faces at these places, in this order
	void TakeFaces(const Array<uint32_t>& places);
	// Drops the vertices without a face and sets the locks and the tolerances.
	void Finish(Scratch& scratch, const DecimateInput& input);

	// a step of Load; public only for its kernels
	void DropFaces(Scratch& scratch);
};

// Pairs the half-edges of each edge that two faces have and run along in opposite
// directions. Returns whether all faces have three vertices and no two the same three.
bool Pair(Scratch& scratch, size_t numVertices, size_t numFaces, const Connectivity& mesh);
// The same for these half-edges among themselves, which have no twin yet; `sides` is
// left sorted by edge. Returns whether no face is there twice.
bool PairSides(Scratch& scratch, size_t numVertices, const Connectivity& mesh, Array<uint32_t>& sides);

// SpreadTolerance(); below zero: none of its own.
void Spread(Array<float>& tolerance, const Connectivity& mesh, size_t numVertices, size_t numFaces);

} // namespace gpu
} // namespace halfmesh
