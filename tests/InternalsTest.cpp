/*
* InternalsTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for src/-internal units (halfmesh::detail) that public headers do not
// expose: FairMesh (MeshRemeshShared.h) and ParallelForPool (ParallelFor.h).
// The target gets src/ + the BS thread-pool dir on its include path — see
// tests/CMakeLists.txt (internals_test).
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "MeshRemeshShared.h"
#include "ParallelFor.h"

namespace {

// FairMesh must never write a non-finite solve back into the caller's points:
// LDLT reports Success for NaN-contaminated inputs, and before this guard the
// solution was committed unchecked — the hole-filler's default doFair path
// baked NaN into the mesh permanently. Contract under test is FairMesh's own
// doc: "Returns false
// (positions left unchanged)".
TEST(InternalsTest, FairMeshRejectsNonFiniteSolve)
{
	const double quietNaN = std::numeric_limits<double>::quiet_NaN();
	// 4-vertex ring around one free centre vertex; one locked ring vertex is NaN.
	std::vector<Eigen::Matrix<double, 3, 1>> points = {
	    {0.0, 0.0, 0.0},
	    {1.0, 0.0, 0.0},
	    {1.0, 1.0, 0.0},
	    {quietNaN, quietNaN, quietNaN}, // locked, poisons the rhs
	    {0.5, 0.5, 1.0}, // free centre (index 4)
	};
	const std::vector<Eigen::Matrix<int, 3, 1>> tris = {
	    {4, 0, 1}, {4, 1, 2}, {4, 2, 3}, {4, 3, 0}};
	std::vector<bool> locked = {true, true, true, true, false};
	const Eigen::Matrix<double, 3, 1> centreBefore = points[4];
	const bool ok = halfmesh::detail::FairMesh(points, tris, locked, /*k=*/1);
	EXPECT_FALSE(ok) << "a non-finite solve must be reported as failure";
	EXPECT_TRUE(points[4].allFinite()) << "failed solve must not touch points";
	// (Eigen operator== is coefficient-wise — compare via norm, not EXPECT_EQ)
	EXPECT_EQ((points[4] - centreBefore).norm(), 0.0);
}

// Reproduces the needle-rim fairing explosion: a flat square hole around one
// free centre vertex with a needle triangle on the locked outer ring. An
// unbounded cotangent (~1/theta) on the needle injects a huge force on the rhs
// while A_ff stays O(1), launching the free vertex thousands of units away
// even though SimplicialLDLT reports Success.
TEST(InternalsTest, FairMeshBoundedOnNeedleRim)
{
	std::vector<Eigen::Matrix<double, 3, 1>> points = {
	    {1.0, 0.0, 0.0}, // 0: hole rim
	    {0.0, 1.0, 0.0}, // 1: hole rim
	    {-1.0, 0.0, 0.0}, // 2: hole rim
	    {0.0, -1.0, 0.0}, // 3: hole rim
	    {0.0, 0.0, 0.0}, // 4: free interior vertex
	    {2.0, 0.0, 0.0}, // 5: outer locked ring
	    {3.0, 1e-5, 0.0}, // 6: outer locked ring forming a needle with (0, 5)
	    {1.0, 1.0, 0.0}, // 7: outer locked ring
	    {-1.0, 1.0, 0.0}, // 8: outer locked ring
	    {-1.0, -1.0, 0.0}, // 9: outer locked ring
	    {1.0, -1.0, 0.0}, // 10: outer locked ring
	};
	const std::vector<Eigen::Matrix<int, 3, 1>> tris = {
	    {4, 0, 1},
	    {4, 1, 2},
	    {4, 2, 3},
	    {4, 3, 0},
	    {0, 5, 6},
	    {0, 6, 7},
	    {0, 7, 1},
	    {1, 7, 8},
	    {1, 8, 2},
	    {2, 8, 9},
	    {2, 9, 3},
	    {3, 9, 10},
	    {3, 10, 0},
	};
	const std::vector<bool> locked = {
	    true, true, true, true, false,
	    true, true, true, true, true, true};
	ASSERT_TRUE(halfmesh::detail::FairMesh(points, tris, locked, /*k=*/2, /*cotangent=*/true));
	EXPECT_TRUE(points[4].allFinite());
	EXPECT_LT(points[4].norm(), 2.0) << "free vertex catapulted to " << points[4].transpose();
}

// A thin-plate fill must reproduce a quadratic surface (zero bi-Laplacian),
// here the parabolic cylinder z = y^2, on an irregular fan: a small rim around
// one free vertex inside a large, uneven locked ring (all cotangents well
// inside the clamp). With the unnormalised A = L^T L the heavy ring rows
// dominate the free vertex's two-ring and pull it ~1.2 units off the surface;
// the row-normalised operator weights every row alike and stays on it.
TEST(InternalsTest, FairMeshThinPlateFollowsQuadricOnIrregularFan)
{
	const auto surface = [](double x, double y) { return Eigen::Matrix<double, 3, 1>(x, y, y * y); };
	const double rimXY[][2] = {{0.92, 0.10}, {-0.10, 0.51}, {-0.37, 0.64}, {-0.94, -0.56}, {0.69, -0.67}};
	const double ringXY[][2] = {{2.49, 0.84}, {-0.51, 2.10}, {-0.72, 2.41}, {-1.57, -1.13}, {1.54, -1.64}};
	const int m = 5; // rim 0..m-1, free centre m, ring m+1..2m
	std::vector<Eigen::Matrix<double, 3, 1>> points;
	std::vector<bool> locked;
	std::vector<Eigen::Matrix<int, 3, 1>> tris;
	Eigen::AlignedBox3d rimBox;
	Eigen::Matrix<double, 3, 1> centre = Eigen::Matrix<double, 3, 1>::Zero();
	for (const auto& xy : rimXY) {
		points.push_back(surface(xy[0], xy[1]));
		locked.push_back(true);
		rimBox.extend(points.back());
		centre += points.back() / m;
	}
	points.push_back(centre); // the membrane (rim-average) start the hole filler hands over
	locked.push_back(false);
	for (const auto& xy : ringXY) {
		points.push_back(surface(xy[0], xy[1]));
		locked.push_back(true);
	}
	for (int i = 0; i < m; ++i) {
		const int j = (i + 1) % m;
		tris.emplace_back(m, i, j);
		tris.emplace_back(i, m + 1 + i, m + 1 + j);
		tris.emplace_back(i, m + 1 + j, j);
	}
	ASSERT_TRUE(halfmesh::detail::FairMesh(points, tris, locked, /*k=*/2, /*cotangent=*/true));
	const Eigen::Matrix<double, 3, 1>& p = points[m];
	ASSERT_TRUE(p.allFinite());
	EXPECT_LT(std::abs(p.z() - p.y() * p.y()), 0.05 * rimBox.diagonal().norm())
	    << "free vertex left the surface: " << p.transpose();
}

// Solving in world coordinates scales the solve's rounding error by the
// distance from the origin (times cond(A_ff)); centring on the locked centroid
// makes the result translation invariant to the final rounding, for every k.
// The shifted and local copies hold bit-identical geometry ((p + o) - o is
// exact), so any difference is solver error.
TEST(InternalsTest, FairMeshTranslationInvariantFarFromOrigin)
{
	const int n = 17; // n x n grid, outer two rings locked
	std::vector<Eigen::Matrix<double, 3, 1>> grid;
	std::vector<bool> locked;
	std::vector<Eigen::Matrix<int, 3, 1>> tris;
	const double h = 1.0 / (n - 1);
	for (int y = 0; y < n; ++y)
		for (int x = 0; x < n; ++x) {
			const bool lk = x < 2 || y < 2 || x >= n - 2 || y >= n - 2;
			const double u = x * h, v = y * h;
			grid.emplace_back(u + 0.1 * h * std::sin(7.0 * v), v, lk ? 0.3 * std::sin(3.0 * u) * std::cos(2.0 * v) : 0.0);
			locked.push_back(lk);
		}
	for (int y = 0; y + 1 < n; ++y)
		for (int x = 0; x + 1 < n; ++x) {
			const int a = y * n + x, b = a + 1, c = a + n, d = c + 1;
			tris.emplace_back(a, b, d);
			tris.emplace_back(a, d, c);
		}
	const Eigen::Matrix<double, 3, 1> offset(1e5, -2e5, 3e5);
	const double tol = 4.0 * std::numeric_limits<double>::epsilon() * offset.norm();
	const struct
	{
		unsigned k;
		bool cotangent;
	} cases[] = {{1, false}, {2, true}};
	for (const auto& c : cases) {
		SCOPED_TRACE(testing::Message() << "k=" << c.k << " cotangent=" << c.cotangent);
		std::vector<Eigen::Matrix<double, 3, 1>> shifted = grid, local;
		for (auto& p : shifted)
			p += offset;
		for (const auto& p : shifted)
			local.push_back(p - offset);
		ASSERT_TRUE(halfmesh::detail::FairMesh(local, tris, locked, c.k, c.cotangent));
		ASSERT_TRUE(halfmesh::detail::FairMesh(shifted, tris, locked, c.k, c.cotangent));
		double err = 0.0;
		for (std::size_t i = 0; i < grid.size(); ++i)
			err = std::max(err, (shifted[i] - offset - local[i]).norm());
		EXPECT_LE(err, tol);
	}
}

// A worker exception must reach the ParallelForPool caller: the vendored
// BS::light_thread_pool swallows task exceptions (empty catch(...)), so
// before this guard a throwing fn silently dropped the rest of its block's
// indices and wait() returned as if complete — silent partial results
TEST(InternalsTest, ParallelForPoolRethrowsWorkerException)
{
	BS::light_thread_pool pool;
	std::atomic<int> ran{0};
	EXPECT_THROW(
	    halfmesh::detail::ParallelForPool(pool, std::size_t(100), [&](std::size_t i) {
		    if (i == 50)
			    throw std::runtime_error("worker failure");
		    ran.fetch_add(1, std::memory_order_relaxed);
	    }),
	    std::runtime_error);
	// the pool must be reusable and complete after a failed region
	std::atomic<int> ran2{0};
	halfmesh::detail::ParallelForPool(pool, std::size_t(100), [&](std::size_t) {
		ran2.fetch_add(1, std::memory_order_relaxed);
	});
	EXPECT_EQ(ran2.load(), 100);
}

} // namespace
