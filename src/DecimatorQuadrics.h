/*
* DecimatorQuadrics.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The quadrics of the bounded collapse loop: the planes of the faces, which the
// quadric bound reads, and what orders and places without being part of it.
// Library-internal header.
#pragma once

#include <halfmesh/HalfMesh.h>
#include <halfmesh/Quadric.h>

#include <vector>

namespace halfmesh {
namespace detail {

// The plane of a face, and in `normal` its normal with the length of twice its
// area; a face without area gives nothing.
TQuadric<real> PlaneQuadric(const HalfMesh::Vertex& a, const HalfMesh::Vertex& b, const HalfMesh::Vertex& c, Eigen::Matrix<real, 3, 1>& normal);

// The weighted plane through the open edge tail -> head, perpendicular to its
// face, whose normal is given at any length.
TQuadric<real> OpenEdgeQuadric(const HalfMesh::Vertex& tail, const HalfMesh::Vertex& head, const Eigen::Matrix<real, 3, 1>& faceNormal);

// The regularizer of one vertex: `weight` times the squared distance to the line
// through `position` along the unit vector `normal`.
TQuadric<real> LineQuadric(const HalfMesh::Vertex& position, const Eigen::Matrix<real, 3, 1>& normal, real weight);

// Per vertex, DecimatorPart::quadrics (the sum of the planes of its faces) and
// DecimatorPart::lines (the planes through its open edges and the regularizer).
void BuildQuadrics(const HalfMesh& halfMesh, const std::vector<HalfMesh::Vertex>& vertices, std::vector<TQuadric<real>>& quadrics, std::vector<TQuadric<real>>& lines, float regularize);

} // namespace detail
} // namespace halfmesh
