/*
* EdgeRecordsCheck.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Test builds only: whether the lists the distance bound leaves account for
// every edge of its reference. Library-internal header.
#pragma once

#include "SimplifyInput.h"

namespace halfmesh {
namespace detail {

struct EdgeRecords
{
	std::span<const Vertex> refVertices;
	std::span<const Face> refFaces;
	std::span<const float> refTolerance; // squared
	// what was decimated against it: the reference vertex each vertex sits on
	// (NO_ID: none) and the lists of each face, as DecimatorPart has them
	std::span<const Vertex> vertices;
	std::span<const Face> faces;
	std::span<const VIndex> on;
	std::span<const uint32_t> ownedHead, ownedNext, throughHead;
	std::span<const DecimatorPart::Through> throughPool;
	// Not empty: the mesh as it came, for a reference that goes on beyond it.
	// Neither an edge with an end nothing holds nor a point this mesh was not
	// within the tolerance of is then to be answered for.
	std::span<const Vertex> givenVertices{};
	std::span<const Face> givenFaces{};
};

// SimplifyArraysResult::numEdgePointsAdrift
size_t EdgePointsAdrift(const EdgeRecords& records);

} // namespace detail
} // namespace halfmesh
