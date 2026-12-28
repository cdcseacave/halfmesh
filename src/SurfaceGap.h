/*
* SurfaceGap.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// How far two pieces of surface or two segments are apart, or at most apart,
// in closed form: the geometry of the kernel's tests that needs no record of
// the run. Library-internal header.
#pragma once

#include "Collapse.h"

#include <algorithm>
#include <vector>

namespace halfmesh {
namespace detail {

// Three planes over a triangle, each given by its values at the three corners:
// `plane[i][c]` is plane i at corner c. Returns the largest value the lowest of
// the three takes over the triangle.
float HighestOfLowest(const float plane[3][3]);

// Two lines over [0,1] bound a distance from above: one starts at `from0` and
// rises by `rise0` to the far end, the other starts at the far end at `from1`
// and rises by `rise1` back to the start. Returns the largest value the lower
// of the two takes, and in `at` where.
inline float HighestOfLower(float from0, float rise0, float from1, float rise1, float& at)
{
	at = 0.5f;
	if (rise0 <= 0)
		return from0;
	if (rise1 <= 0)
		return from1;
	at = std::clamp((rise1 + from1 - from0) / (rise0 + rise1), 0.f, 1.f);
	return std::min(from0 + rise0 * at, from1 + rise1 * (1 - at));
}

// The points where two segments come closest: `s` along a0 -> a1 and `t` along
// b0 -> b1, each in [0,1]. Inline: the innermost step of following an edge.
inline void ClosestOnSegments(const HalfMesh::Vertex& a0, const HalfMesh::Vertex& a1, const HalfMesh::Vertex& b0, const HalfMesh::Vertex& b1, HalfMesh::Type& s, HalfMesh::Type& t)
{
	typedef HalfMesh::Type Type;
	typedef HalfMesh::Vertex Vertex;
	const Vertex d1 = a1 - a0, d2 = b1 - b0, r = a0 - b0;
	const Type a = d1.squaredNorm(), e = d2.squaredNorm(), f = d2.dot(r);
	if (!(a > 0) && !(e > 0)) {
		s = t = 0;
		return;
	}
	if (!(a > 0)) {
		s = 0;
		t = std::clamp(f / e, Type(0), Type(1));
		return;
	}
	const Type c = d1.dot(r);
	if (!(e > 0)) {
		t = 0;
		s = std::clamp(-c / a, Type(0), Type(1));
		return;
	}
	const Type b = d1.dot(d2), denominator = a * e - b * b;
	s = denominator > 0 ? std::clamp((b * f - c * e) / denominator, Type(0), Type(1)) : Type(0);
	t = (b * s + f) / e;
	if (t < 0) {
		t = 0;
		s = std::clamp(-c / a, Type(0), Type(1));
	} else if (t > 1) {
		t = 1;
		s = std::clamp((b - c) / a, Type(0), Type(1));
	}
}

// HeightGap of a collapse that moves a vertex on an open edge
constexpr float kGapOpen = -2.f;

// The largest gap between the faces before a collapse and the faces after it,
// measured along their mean normal; below zero when it does not bound their
// distance: kGapOpen when a vertex that moves is on an open edge, else -1. It
// does when no face of either set is turned away from that normal and one of the
// two is a single turn of faces around a vertex inside: both are then height
// fields over the outline they share. Their difference is linear between the
// vertices of either and the points where an edge of one crosses an edge of
// the other, so it is largest at one of those.
class HeightGap
{
	public:
	float operator()(const HalfMesh& halfMesh, const std::vector<HalfMesh::Vertex>& vertices, const Collapse& collapse);

	private:
	struct Flat
	{
		HalfMesh::Vertex x[3]; // the height over the mean plane is the third coordinate
		HalfMesh::VIndex id[3];
	};
	typedef std::vector<Flat> Flats;
	static bool LiesOver(const Flats& faces, const HalfMesh::Vertex& q, HalfMesh::Type& height);
	static bool TurnsOnce(const Flats& faces, HalfMesh::VIndex hub);
	float LargestCrossing(const Collapse& collapse, float gap) const;

	Flats before, after;
};

} // namespace detail
} // namespace halfmesh
