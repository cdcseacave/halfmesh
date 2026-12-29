/*
* SimplifyInput.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The working input of a bounded decimation, the mesh after its repair with
// its locks, bounds and tolerances, and the mesh a run leaves of it.
// Library-internal header.
#pragma once

#include <halfmesh/Arrays.h>
#include "Decimator.h"

#include <span>
#include <vector>

namespace halfmesh {
namespace detail {

typedef HalfMesh::Type Type;
typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::Face Face;
typedef HalfMesh::VIndex VIndex;
typedef HalfMesh::FIndex FIndex;

struct SimplifyInput
{
	// The caller's arrays, or `repaired` where it changed them. Both, and
	// `params`, must outlive this.
	SimplifyInput(std::span<const Vertex> inVertices, std::span<const Face> inFaces, const RepairResult& repaired, const SimplifyParams& params);

	const SimplifyParams& params;
	const RepairResult& repaired;
	const std::span<const Vertex> vertices;
	const std::span<const Face> faces;
	const bool distance; // the distance bound
	const bool external; // under it, against a reference of the caller's
	const bool wholeFaces; // under it, DecimatorPart::Options::wholeFaces
	std::vector<uint8_t> locked; // by a mask; empty: none
	// the error spent before this run, a distance; empty: none
	std::vector<float> spent;
	// Squared. Distance bound: what the distance around each vertex is held to.
	// With `spent`: what that leaves of each bound, below zero for a vertex its
	// bound locks. Empty: the bound itself, or with `external` what CallerReference
	// has.
	std::vector<float> tolerance;

	// the caller's vertex or face behind one of the working input
	VIndex Source(VIndex v) const { return repaired.unchanged ? v : repaired.vertexOrigins[v]; }
	FIndex FaceSource(FIndex f) const { return repaired.unchanged ? f : repaired.faceOrigins[f]; }
	bool HasBound() const { return !params.vertexMaxError.empty(); }
	float CallerBound(VIndex v) const;
	// as the kernel reads it: zero for a vertex its own bound locks, and below
	// zero for one a mask locks, which then ends at the smallest bound among
	// its own and what merged onto it
	float KernelBound(VIndex v) const;
	// per vertex, whether an open edge ends there
	std::vector<uint8_t> OpenVertices() const;

	void SetOptions(DecimatorPart& part) const;
	// The options, and every row of the vertices that `vertexId` names; not for
	// `external`, where a part is cut from a Stage.
	void SetVertices(DecimatorPart& part) const;
};

// The distance is measured in units of the bound around a point, and that is
// the bound of the nearest vertex that has one. So a vertex locked by its bound
// (below zero here) takes the smallest tolerance next to it, over two rings and
// beyond those the smallest of the mesh, and every vertex then the smallest of
// its own and its neighbors'.
void SpreadTolerance(std::vector<float>& tolerance, std::span<const Face> faces);

// what a run leaves, some of the vertices without a face
struct SimplifiedMesh
{
	std::vector<Vertex> vertices;
	std::vector<Face> faces;
	std::vector<float> bound; // SimplifyInput::KernelBound() of what merged
	std::vector<VIndex> origin; // vertex of the working input, NO_ID once moved
	std::vector<FIndex> faceOrigin;
	std::vector<float> error; // quadric bound: spent at each vertex, a distance
	std::vector<float> faceError; // distance bound: DecimatorPart::faceError
};

} // namespace detail
} // namespace halfmesh
