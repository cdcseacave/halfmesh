/*
* DecimatorQuadrics.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The planes are set up in doubles: the offset of a plane is as large as the
// mesh is far from the origin, and squared in the quadric.

#include "DecimatorQuadrics.h"

#include <cmath>

namespace halfmesh {
namespace detail {

namespace {

typedef TQuadric<real> Quadric;
typedef Eigen::Matrix<real, 3, 1> Vector;
typedef HalfMesh::Vertex Vertex;

} // namespace

Quadric PlaneQuadric(const Vertex& a, const Vertex& b, const Vertex& c, Vector& normal)
{
	const Vector origin = a.cast<real>();
	normal = (b.cast<real>() - origin).cross(c.cast<real>() - origin);
	const real lenSq = normal.squaredNorm();
	if (!(lenSq > 0))
		return Quadric(0, 0, 0, 0);
	const Vector unit = normal / std::sqrt(lenSq);
	return Quadric(unit.x(), unit.y(), unit.z(), -unit.dot(origin));
}

Quadric OpenEdgeQuadric(const Vertex& tail, const Vertex& head, const Vector& faceNormal)
{
	// weight of the plane against one face plane, as a factor on its normal
	constexpr real kOpenEdgeMultiplier = 3;
	const Vector at = head.cast<real>();
	const Vector across = (at - tail.cast<real>()).cross(faceNormal);
	const real lenSq = across.squaredNorm();
	if (!(lenSq > 0))
		return Quadric(0, 0, 0, 0);
	const Vector normal = across * (kOpenEdgeMultiplier / std::sqrt(lenSq));
	return Quadric(normal.x(), normal.y(), normal.z(), -normal.dot(at));
}

void Regularizer::AddTo(Quadric& lines, const Vertex& position, float weight) const
{
	const real length = normal.norm();
	if (!(weight > 0 && length > 0))
		return;
	// times (I - n n^T), as the 3x3 block of the quadric; the rest follows
	// from the line passing through the position
	typedef Eigen::Matrix<real, 3, 3> Matrix;
	const Vector n = normal / length, p = position.cast<real>();
	const Matrix a = (Matrix::Identity() - n * n.transpose()) * (real(weight) * degree);
	const Vector b = -(a * p);
	lines += Quadric(a(0, 0), a(0, 1), a(0, 2), b.x(), a(1, 1), a(1, 2), b.y(), a(2, 2), b.z(), p.dot(a * p));
}

// Faces and half-edges are visited in index order: the summation order is part
// of the result.
void BuildQuadrics(const HalfMesh& halfMesh, const std::vector<Vertex>& vertices, std::vector<Quadric>& quadrics, std::vector<Quadric>& lines, float regularize)
{
	quadrics.assign(vertices.size(), Quadric(0, 0, 0, 0));
	lines.assign(vertices.size(), Quadric(0, 0, 0, 0));
	std::vector<Regularizer> regularizers(regularize > 0 ? vertices.size() : 0);
	const HalfMesh::FIndex numFaces = halfMesh.FSize();
	for (HalfMesh::FIndex iF = 0; iF < numFaces; ++iF) {
		const HalfMesh::Face face = halfMesh.F(iF);
		Vector normal;
		const Quadric plane = PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], normal);
		for (const HalfMesh::HIndex iHe : halfMesh.FAdjacentHalfedges(iF)) {
			const HalfMesh::VIndex tail = halfMesh.HeTailVertex(iHe);
			quadrics[tail] += plane;
			if (!regularizers.empty())
				regularizers[tail].Add(normal);
			if (!halfMesh.EHeIsBoundary(iHe))
				continue;
			const HalfMesh::VIndex head = halfMesh.HeHeadVertex(iHe);
			const Quadric open = OpenEdgeQuadric(vertices[tail], vertices[head], normal);
			lines[tail] += open;
			lines[head] += open;
		}
	}
	for (size_t v = 0; v < regularizers.size(); ++v)
		regularizers[v].AddTo(lines[v], vertices[v], regularize);
}

} // namespace detail
} // namespace halfmesh
