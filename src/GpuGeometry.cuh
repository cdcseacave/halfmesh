/*
* GpuGeometry.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Where a segment is within a distance of a triangle. The points that near to a
// triangle are a convex set, so the segment is in it over one span, in closed
// form: no sampling and no cutting. A segment is within the distance of a surface
// all along when the spans of some of its triangles cover it.
// Library-internal header, for CUDA sources only.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace halfmesh {
namespace gpu {

__host__ __device__ inline float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ inline float3 operator*(float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ inline float Dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float3 Cross(float3 a, float3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__host__ __device__ inline float LengthSq(float3 a) { return Dot(a, a); }

// shares of the way along a segment; nothing when `from` is above `to`
struct Span
{
	float from, to;
	__device__ bool Empty() const { return !(from <= to); }
};
__device__ inline Span Nothing() { return {FLT_MAX, -FLT_MAX}; }
__device__ inline Span Both(Span a, Span b) { return {fmaxf(a.from, b.from), fminf(a.to, b.to)}; }
// of two that are parts of one span
__device__ inline Span Join(Span a, Span b) { return a.Empty() ? b : b.Empty() ? a
	                                                                           : Span{fminf(a.from, b.from), fmaxf(a.to, b.to)}; }

// where low <= at + t * slope
__device__ inline Span Above(float at, float slope, float low)
{
	if (slope > 0)
		return {(low - at) / slope, FLT_MAX};
	if (slope < 0)
		return {-FLT_MAX, (low - at) / slope};
	return at >= low ? Span{-FLT_MAX, FLT_MAX} : Nothing();
}

// where |w + t d|^2 <= radiusSq
__device__ inline Span WithinRadius(float3 w, float3 d, float radiusSq)
{
	const float a = LengthSq(d), b = Dot(w, d), c = LengthSq(w) - radiusSq;
	if (!(a > 0))
		return c <= 0 ? Span{-FLT_MAX, FLT_MAX} : Nothing();
	// b * b - a * c, which would lose a radius that is short next to w
	const float disc = a * radiusSq - LengthSq(Cross(w, d));
	if (disc < 0)
		return Nothing();
	const float q = -(b + copysignf(sqrtf(disc), b));
	const float t0 = q / a, t1 = q != 0 ? c / q : t0;
	return {fminf(t0, t1), fmaxf(t0, t1)};
}

// where the segment p + t d, t in [0, 1], is within `radius` of the edge a -> b
__device__ inline Span NearEdge(float3 p, float3 d, float3 a, float3 b, float radius)
{
	const float radiusSq = radius * radius;
	const Span whole{0, 1};
	Span span = Join(Both(WithinRadius(p - a, d, radiusSq), whole), Both(WithinRadius(p - b, d, radiusSq), whole));
	const float3 along = b - a;
	const float length = sqrtf(LengthSq(along));
	if (!(length > 0))
		return span;
	const float3 u = along * (1 / length), w = p - a;
	const float at = Dot(w, u), slope = Dot(d, u);
	Span side = Both(WithinRadius(w - u * at, d - u * slope, radiusSq), whole);
	side = Both(side, Both(Above(at, slope, 0), Above(-at, -slope, -length)));
	return Join(span, side);
}

// the same for the triangle
__device__ inline Span NearTriangle(float3 p, float3 d, const float3 corner[3], float radius)
{
	const float3 normal = Cross(corner[1] - corner[0], corner[2] - corner[0]);
	const float length = sqrtf(LengthSq(normal));
	Span inner{0, 1};
	if (length > 0) {
		const float3 n = normal * (1 / length);
		const float at = Dot(p - corner[0], n), slope = Dot(d, n);
		inner = Both(inner, Both(Above(at, slope, -radius), Above(-at, -slope, -radius)));
		if (inner.Empty())
			return Nothing();
		Span outer = inner;
		for (int c = 0; c < 3; ++c) {
			const float3 along = corner[(c + 1) % 3] - corner[c];
			const float3 inward = Cross(n, along);
			const float scale = sqrtf(LengthSq(along));
			const float in = Dot(p - corner[c], inward), rise = Dot(d, inward);
			inner = Both(inner, Above(in, rise, 0));
			outer = Both(outer, Above(in, rise, -radius * scale));
		}
		if (outer.Empty())
			return Nothing();
		if (!inner.Empty() && inner.from <= outer.from && inner.to >= outer.to)
			return inner;
	} else {
		inner = Nothing();
	}
	for (int c = 0; c < 3; ++c)
		inner = Join(inner, NearEdge(p, d, corner[c], corner[(c + 1) % 3], radius));
	return inner;
}

__device__ inline float EdgeDistanceSq(float3 p, float3 a, float3 b)
{
	const float3 ab = b - a, ap = p - a;
	const float lengthSq = LengthSq(ab);
	const float t = lengthSq > 0 ? fminf(fmaxf(Dot(ap, ab) / lengthSq, 0.f), 1.f) : 0.f;
	return LengthSq(ap - ab * t);
}

__device__ inline float TriangleDistanceSq(float3 p, const float3 corner[3])
{
	const float3 normal = Cross(corner[1] - corner[0], corner[2] - corner[0]);
	const float lengthSq = LengthSq(normal);
	if (lengthSq > 0) {
		bool inside = true;
		for (int c = 0; c < 3 && inside; ++c)
			inside = Dot(p - corner[c], Cross(normal, corner[(c + 1) % 3] - corner[c])) >= 0;
		if (inside) {
			const float height = Dot(p - corner[0], normal);
			return height * height / lengthSq;
		}
	}
	return fminf(EdgeDistanceSq(p, corner[0], corner[1]), fminf(EdgeDistanceSq(p, corner[1], corner[2]), EdgeDistanceSq(p, corner[2], corner[0])));
}

// a symmetric 3x3 matrix: the squared distance to planes through one point, as a
// form in the offset from it
struct Form
{
	float xx{0}, xy{0}, xz{0}, yy{0}, yz{0}, zz{0};

	__device__ void AddPlane(float3 n, float weight)
	{
		xx += weight * n.x * n.x;
		xy += weight * n.x * n.y;
		xz += weight * n.x * n.z;
		yy += weight * n.y * n.y;
		yz += weight * n.y * n.z;
		zz += weight * n.z * n.z;
	}
	__device__ void AddUnit(float weight)
	{
		xx += weight;
		yy += weight;
		zz += weight;
	}
	__device__ Form operator+(const Form& o) const { return {xx + o.xx, xy + o.xy, xz + o.xz, yy + o.yy, yz + o.yz, zz + o.zz}; }
	__device__ float3 operator*(float3 v) const { return {xx * v.x + xy * v.y + xz * v.z, xy * v.x + yy * v.y + yz * v.z, xz * v.x + yz * v.y + zz * v.z}; }
	// (no number where the form has none)
	__device__ float At(float3 v) const
	{
		const float value = Dot(v, *this * v);
		return value < 0 ? 0.f : value;
	}
	__device__ float Trace() const { return xx + yy + zz; }
};

// TQuadric::ComputeOptimalPoint() for the sum of a form about p0 and one about p1,
// as an offset from p0; the edge is the offset of p1.
__device__ inline float3 OptimalOffset(const Form& q0, const Form& q1, float3 edge)
{
	constexpr float kMaxCondition = 1e4f;
	const Form q = q0 + q1;
	const float3 right = q1 * edge;
	const float3 c0{q.yy * q.zz - q.yz * q.yz, q.xz * q.yz - q.xy * q.zz, q.xy * q.yz - q.xz * q.yy};
	const float det = q.xx * c0.x + q.xy * c0.y + q.xz * c0.z;
	const float minors = c0.x + (q.xx * q.zz - q.xz * q.xz) + (q.xx * q.yy - q.xy * q.xy);
	if (det > 0 && q.Trace() * minors < kMaxCondition * det) {
		const float3 c1{c0.y, q.xx * q.zz - q.xz * q.xz, q.xy * q.xz - q.xx * q.yz};
		const float3 c2{c0.z, c1.z, q.xx * q.yy - q.xy * q.xy};
		return float3{Dot(c0, right), Dot(c1, right), Dot(c2, right)} * (1 / det);
	}
	const float a = Dot(edge, q * edge), b = Dot(edge, right);
	return edge * (a > 0 ? fminf(fmaxf(b / a, 0.f), 1.f) : .5f);
}

// faces over vertices that carry a number each in w
struct Triangles
{
	const uint32_t* vertex; // three per face
	const float4* at;

	// returns the smallest number of the three
	__device__ float Corners(uint32_t face, float3 corner[3]) const
	{
		float least = FLT_MAX;
		for (int c = 0; c < 3; ++c) {
			const float4 p = at[vertex[3 * face + c]];
			corner[c] = {p.x, p.y, p.z};
			least = fminf(least, p.w);
		}
		return least;
	}
};

} // namespace gpu
} // namespace halfmesh
