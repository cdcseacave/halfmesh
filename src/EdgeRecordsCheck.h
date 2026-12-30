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

#include "HeldOutline.h"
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
	std::span<const uint32_t> ownedHead, ownedNext;
	const EdgeLists& through;
	// for a reference that goes on beyond the mesh: that mesh as it came. A point
	// it was not within the tolerance of is not to be answered for, nor one that
	// what never moves is within the tolerance of.
	const HeldOutline* outline{nullptr};
};

// SimplifyArraysResult::numEdgePointsAdrift
size_t EdgePointsAdrift(const EdgeRecords& records);

} // namespace detail
} // namespace halfmesh
