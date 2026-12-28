/*
* SurfaceGap.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// See SurfaceGap.h.

#include "SurfaceGap.h"

#include <cmath>

namespace halfmesh {
namespace detail {

typedef HalfMesh::Type Type;
typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::VIndex VIndex;

// The lowest is concave and linear between the lines where two planes meet,
// so it peaks at a corner, where such a line crosses a side, or where all
// three planes meet.
float HighestOfLowest(const float plane[3][3])
{
	// in doubles: the crossings divide by differences of nearly equal values
	const auto Lowest = [&](double w0, double w1, double w2) {
		return std::min({plane[0][0] * w0 + plane[0][1] * w1 + plane[0][2] * w2, plane[1][0] * w0 + plane[1][1] * w1 + plane[1][2] * w2, plane[2][0] * w0 + plane[2][1] * w1 + plane[2][2] * w2});
	};
	double highest = std::max({Lowest(1, 0, 0), Lowest(0, 1, 0), Lowest(0, 0, 1)});
	for (int from = 0; from < 3; ++from) {
		const int to = (from + 1) % 3;
		for (int i = 0; i < 3; ++i) {
			const int j = (i + 1) % 3;
			// planes i and j along the side from -> to
			const double gap = double(plane[j][from]) - plane[i][from];
			const double closing = (double(plane[i][to]) - plane[i][from]) - (double(plane[j][to]) - plane[j][from]);
			const double t = closing != 0 ? gap / closing : -1.0;
			if (!(t > 0 && t < 1))
				continue;
			double weights[3] = {0, 0, 0};
			weights[from] = 1 - t;
			weights[to] = t;
			highest = std::max(highest, Lowest(weights[0], weights[1], weights[2]));
		}
	}
	// all three equal: two equations in the weights of corners 1 and 2
	const auto Rise = [&](int i, int c) { return double(plane[i][c]) - plane[i][0]; };
	const double a1 = Rise(0, 1) - Rise(1, 1), a2 = Rise(0, 2) - Rise(1, 2), a0 = double(plane[1][0]) - plane[0][0];
	const double b1 = Rise(0, 1) - Rise(2, 1), b2 = Rise(0, 2) - Rise(2, 2), b0 = double(plane[2][0]) - plane[0][0];
	const double determinant = a1 * b2 - a2 * b1;
	if (determinant != 0) {
		const double w1 = (a0 * b2 - a2 * b0) / determinant, w2 = (a1 * b0 - a0 * b1) / determinant;
		if (w1 > 0 && w2 > 0 && w1 + w2 < 1)
			highest = std::max(highest, Lowest(1 - w1 - w2, w1, w2));
	}
	return static_cast<float>(highest);
}

namespace {

// twice the signed area of a triangle over the mean plane
Type Area(const Vertex& a, const Vertex& b, const Vertex& c)
{
	return (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
}

} // namespace

float HeightGap::operator()(const HalfMesh& halfMesh, const std::vector<Vertex>& vertices, const Collapse& collapse)
{
	const bool both = collapse.BothMove();
	if (both ? halfMesh.VIsBoundary(collapse.v0) || halfMesh.VIsBoundary(collapse.v1) : halfMesh.VIsBoundary(collapse.removed))
		return kGapOpen;
	const VIndex survivor = collapse.Survivor();
	before.clear();
	after.clear();
	Vertex normal = Vertex::Zero();
	EachChangedFace(halfMesh, collapse, [&](HalfMesh::FIndex, const HalfMesh::Face& face, VIndex mover, bool removed) {
		Flat& old = before.emplace_back();
		for (int c = 0; c < 3; ++c) {
			old.x[c] = vertices[face[c]];
			old.id[c] = face[c];
		}
		normal += (old.x[1] - old.x[0]).cross(old.x[2] - old.x[0]);
		if (removed)
			return true;
		Flat& fresh = after.emplace_back();
		for (int c = 0; c < 3; ++c) {
			fresh.x[c] = face[c] == mover ? collapse.at : vertices[face[c]];
			fresh.id[c] = face[c] == mover ? survivor : face[c];
		}
		normal += (fresh.x[1] - fresh.x[0]).cross(fresh.x[2] - fresh.x[0]);
		return true;
	});
	const Type length = normal.norm();
	if (!(length > 0))
		return -1;
	normal /= length;
	// a frame at the survivor with the normal as its height
	Vertex side = std::abs(normal.x()) < Type(0.7) ? Vertex(1, 0, 0) : Vertex(0, 1, 0);
	side = (side - normal * side.dot(normal)).normalized();
	const Vertex other = normal.cross(side);
	const auto Lay = [&](const Vertex& x) {
		const Vertex offset = x - collapse.at;
		return Vertex(offset.dot(side), offset.dot(other), offset.dot(normal));
	};
	for (Flats* faces : {&before, &after})
		for (Flat& face : *faces) {
			for (int c = 0; c < 3; ++c)
				face.x[c] = Lay(face.x[c]);
			if (!(Area(face.x[0], face.x[1], face.x[2]) > 0))
				return -1;
		}
	if (!TurnsOnce(both ? after : before, both ? survivor : collapse.removed))
		return -1;
	Type gap = 0, height;
	for (const VIndex mover : collapse.Movers()) {
		if (mover == math::NO_ID)
			continue;
		const Vertex q = Lay(vertices[mover]);
		if (!LiesOver(after, q, height))
			return -1;
		gap = std::max(gap, std::abs(q.z() - height));
	}
	if (both) {
		if (!LiesOver(before, Vertex::Zero(), height))
			return -1;
		gap = std::max(gap, std::abs(height));
	}
	return LargestCrossing(collapse, gap);
}

// the height of a set of faces under a point; false outside all of them
bool HeightGap::LiesOver(const Flats& faces, const Vertex& q, Type& height)
{
	// The side of an edge seen from the point. In doubles the products of floats
	// are exact, so the two faces of an edge get opposite values and a point on
	// it, as the middle of a collapsed edge is, falls in one of them.
	const auto Side = [](const Vertex& a, const Vertex& b) { return double(a.x()) * b.y() - double(a.y()) * b.x(); };
	for (const Flat& face : faces) {
		const Vertex x0 = face.x[0] - q, x1 = face.x[1] - q, x2 = face.x[2] - q;
		const double a0 = Side(x1, x2), a1 = Side(x2, x0), a2 = Side(x0, x1);
		if (a0 >= 0 && a1 >= 0 && a2 >= 0 && a0 + a1 + a2 > 0) {
			height = static_cast<Type>((a0 * face.x[0].z() + a1 * face.x[1].z() + a2 * face.x[2].z()) / (a0 + a1 + a2));
			return true;
		}
	}
	return false;
}

// whether the faces around `hub` pass a direction once
bool HeightGap::TurnsOnce(const Flats& faces, VIndex hub)
{
	unsigned turns = 0;
	for (const Flat& face : faces)
		for (int c = 0; c < 3; ++c)
			if (face.id[c] == hub && face.x[(c + 1) % 3].y() <= face.x[c].y() && face.x[(c + 2) % 3].y() > face.x[c].y())
				++turns;
	return turns == 1;
}

// `gap`, or the largest where an edge that goes crosses an edge that comes
float HeightGap::LargestCrossing(const Collapse& collapse, float gap) const
{
	const VIndex survivor = collapse.Survivor();
	const auto Moves = [&](VIndex id) { return collapse.BothMove() ? id == collapse.v0 || id == collapse.v1 : id == collapse.removed; };
	for (const Flat& old : before)
		for (int c = 0; c < 3; ++c) {
			const int d = (c + 1) % 3;
			if (!Moves(old.id[c]) || (Moves(old.id[d]) && old.id[c] > old.id[d]))
				continue;
			const Vertex& a = old.x[c];
			const Vertex& b = old.x[d];
			for (const Flat& fresh : after)
				for (int k = 0; k < 3; ++k) {
					const int l = (k + 1) % 3;
					if (fresh.id[k] != survivor || fresh.id[l] == old.id[d])
						continue;
					const Vertex& g = fresh.x[k];
					const Vertex& h = fresh.x[l];
					const Type d1 = Area(g, h, a), d2 = Area(g, h, b), d3 = Area(a, b, g), d4 = Area(a, b, h);
					if ((d1 > 0) == (d2 > 0) || (d3 > 0) == (d4 > 0) || d1 == d2 || d3 == d4)
						continue;
					const Type s = d1 / (d1 - d2), t = d3 / (d3 - d4);
					gap = std::max(gap, std::abs(a.z() + s * (b.z() - a.z()) - g.z() - t * (h.z() - g.z())));
				}
		}
	return gap;
}

} // namespace detail
} // namespace halfmesh
