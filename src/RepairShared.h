/*
* RepairShared.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Helpers shared by Repair.cpp and MeshRepair.cpp. Library-internal header.
#pragma once

#include <halfmesh/HalfMesh.h>

#include <span>
#include <vector>

namespace halfmesh {
namespace detail {

// representative[i] receives the first vertex that vertex i coincides with
// (i itself when none precedes it). epsilon == 0 matches bit-equal positions with
// -0 == +0; epsilon > 0 matches within that distance of a representative.
// Returns the number of vertices that are not their own representative.
HalfMesh::VIndex ComputeWeldRepresentatives(std::span<const HalfMesh::Vertex> vertices, HalfMesh::Type epsilon, std::vector<HalfMesh::VIndex>& representative);

} // namespace detail
} // namespace halfmesh
