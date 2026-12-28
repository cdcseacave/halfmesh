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

// The regularizer of one vertex, from its faces.
struct Regularizer
{
	Eigen::Matrix<real, 3, 1> normal{0, 0, 0}; // the sum of theirs, by their area
	uint32_t degree{0};

	void Add(const Eigen::Matrix<real, 3, 1>& faceNormal)
	{
		normal += faceNormal;
		++degree;
	}
	// Adds the squared distance to the line through the vertex along its normal,
	// `weight` times for each face; nothing without a normal.
	void AddTo(TQuadric<real>& lines, const HalfMesh::Vertex& position, float weight) const;
};

// Three places add up what a vertex starts with, each in the order it has the
// faces in, which is part of the result. They have to agree on what goes in:
// BuildQuadrics() here, Decimation::RefreshQuadrics() for one vertex around a
// collapse, and SetBorderQuadrics() for the vertices between two parts.

// Per vertex, DecimatorPart::quadrics (the sum of the planes of its faces) and
// DecimatorPart::lines (the planes through its open edges and the regularizer).
void BuildQuadrics(const HalfMesh& halfMesh, const std::vector<HalfMesh::Vertex>& vertices, std::vector<TQuadric<real>>& quadrics, std::vector<TQuadric<real>>& lines, float regularize);

} // namespace detail
} // namespace halfmesh
