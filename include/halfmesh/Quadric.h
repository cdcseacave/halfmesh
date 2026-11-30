/*
* Quadric.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#pragma once

#include <halfmesh/Types.h>
#include <halfmesh/Util/Maths.h>

namespace halfmesh {

// Store and use a quadric as half symmetric 4x4 matrix.
template <typename Scalar>
class TQuadric
{
	public:
	typedef Eigen::Matrix<Scalar, 4, 4> Matrix4;
	typedef Eigen::Matrix<Scalar, 4, 1> Point4;
	typedef Eigen::Matrix<Scalar, 3, 1> Point3;

	public:
	TQuadric() { Clear(); }

	// construct quadric from upper triangle of symmetric 4x4 matrix
	TQuadric(Scalar a, Scalar b, Scalar c, Scalar d,
	         Scalar e, Scalar f, Scalar g,
	         Scalar h, Scalar i,
	         Scalar j) :
	    m{a, b, c, d, e, f, g, h, i, j}
	{
	}

	// construct quadric from a plane equation: ax+by+cz+d=0
	TQuadric(Scalar a, Scalar b, Scalar c, Scalar d) :
	    m{a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d}
	{
	}

	// construct from a normal and point defining the plane
	TQuadric(const Point3& n, const Point3& p) :
	    TQuadric(n.x(), n.y(), n.z(), -n.dot(p))
	{
	}

	// set matrix to zero
	void Clear()
	{
		for (Scalar& v : m)
			v = 0;
	}

	// add two quadrics
	TQuadric operator+(const TQuadric& q) const
	{
		TQuadric out(*this);
		out += q;
		return out;
	}
	TQuadric& operator+=(const TQuadric& q)
	{
		for (int k = 0; k < 10; ++k)
			m[k] += q.m[k];
		return *this;
	}

	// multiply quadric by a scalar
	TQuadric& operator*=(Scalar s)
	{
		for (Scalar& v : m)
			v *= s;
		return *this;
	}

	// evaluate quadric Q at position p by computing (p^T * Q * p)
	Scalar operator*(const Point3& p) const
	{
		const Scalar x(p(0)), y(p(1)), z(p(2));
		return m[0] * x * x + 2 * m[1] * x * y + 2 * m[2] * x * z + 2 * m[3] * x
		       + m[4] * y * y + 2 * m[5] * y * z + 2 * m[6] * y
		       + m[7] * z * z + 2 * m[8] * z + m[9];
	}

	// estimate the best point p replacing the given edge (p0, p1)
	// such that it minimizes p' Q p
	Point3 ComputeOptimalPoint(const Point3& p0, const Point3& p1) const
	{
		const Scalar det = Determinant<0, 1, 2, 1, 4, 5, 2, 5, 7>();
		// Trust Cramer's rule only on a well-conditioned 3x3 block A: a near-singular one
		// leaves the point free along a near-flat error valley (a flat patch, or a crease
		// whose third eigenvalue is float noise), so its solution lies arbitrarily far
		// from the edge (spike vertices); those fall through to the segment parabola
		// below, which is inherently edge-bounded. For a PSD A, trace * e2 / det (e2 = sum
		// of the principal 2x2 minors) is within 9x of the condition number: the trace is
		// within 3x of the largest eigenvalue, det/e2 = 1/sum(1/lambda) of the smallest.
		// A det-vs-||A||^3 test is no substitute: its implied cap moves by orders of
		// magnitude between flat patches (two small eigenvalues) and creases (one).
		// The cap asks the unit plane normals to lean ~1e-2 rad (rms) into every direction,
		// far above the tilt noise of planes built from float vertices.
		constexpr Scalar maxConditionNumber = 1e4;
		const Scalar trace = m[0] + m[4] + m[7];
		const Scalar minors = m[0] * m[4] - m[1] * m[1] + m[0] * m[7] - m[2] * m[2] + m[4] * m[7] - m[5] * m[5];
		if (det > 0 && trace * minors < maxConditionNumber * det) {
			// invertible (and well-conditioned)
			return Point3(
			    -Determinant<1, 2, 3, 4, 5, 6, 5, 7, 8>() / det,
			    Determinant<0, 2, 3, 1, 5, 6, 2, 7, 8>() / det,
			    -Determinant<0, 1, 3, 1, 4, 6, 2, 5, 8>() / det);
		}
		// not invertible: minimize E(t) = (p0 + t*dir)^T Q (p0 + t*dir) along the
		// segment; the direction is homogenized with w=0 (a vector, not a point)
		const Matrix4 q = *this;
		const Point3 dir = p1 - p0;
		const Point4 dirH(dir.x(), dir.y(), dir.z(), Scalar(0));
		const Point4 qDir = q * dirH;
		const Scalar a = dirH.dot(qDir);
		const Scalar b = p0.homogeneous().dot(qDir) * 2;
		if (a == 0) {
			if (b < 0)
				return p1;
			if (b == 0)
				return (p0 + p1) * Scalar(0.5);
			return p0;
		}
		const Scalar extreme = -b / (2 * a);
		if (extreme < 0 || extreme > 1 || a < 0) {
			// the end-points with minimum error
			const Scalar p0Cost = p0.homogeneous().dot(q * p0.homogeneous());
			const Scalar p1Cost = p1.homogeneous().dot(q * p1.homogeneous());
			return (p0Cost > p1Cost ? p1 : p0);
		}
		// parabola extreme
		return p0 + dir * extreme;
	}

	// compute the error introduced by replacing the given edge (p0, p1) with
	// the best point p, where p minimizes p' Q p
	Scalar ComputeError(const Point3& p0, const Point3& p1) const
	{
		return operator*(ComputeOptimalPoint(p0, p1));
	}

	operator Matrix4() const
	{
		Matrix4 m4;
		m4 << m[0], m[1], m[2], m[3],
		    m[1], m[4], m[5], m[6],
		    m[2], m[5], m[7], m[8],
		    m[3], m[6], m[8], m[9];
		return m4;
	}
	Scalar operator[](int c) const { return m[c]; }

	// the accumulated plane weight: the sum of the squared normal lengths of every plane added
	// (the trace of the 3x3 block), one per unit-normal plane; the error divided by it is the
	// mean squared distance to those planes, a size independent of how many planes accumulated
	Scalar Weight() const { return m[0] + m[4] + m[7]; }

	private:
	// compose axis determinant
	template <
	    int a11, int a12, int a13,
	    int a21, int a22, int a23,
	    int a31, int a32, int a33>
	Scalar Determinant() const
	{
		return m[a11] * m[a22] * m[a33] + m[a13] * m[a21] * m[a32] + m[a12] * m[a23] * m[a31]
		       - m[a13] * m[a22] * m[a31] - m[a11] * m[a23] * m[a32] - m[a12] * m[a21] * m[a33];
	}

	private:
	Scalar m[10];
};

// Convenience alias using the project-wide real scalar.
using Quadric = TQuadric<real>;

} // namespace halfmesh
