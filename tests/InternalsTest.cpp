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
// free centre vertex with a needle triangle on the locked outer ring. Unbounded
// cotangents (and asymmetric clamping of the obtuse corner to wMin) inject a
// huge O(1/theta) force on the rhs while A_ff stays O(1), launching the free
// vertex thousands of units away even though SimplicialLDLT reports Success.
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
	const bool ok = halfmesh::detail::FairMesh(points, tris, locked, /*k=*/2, /*cotangent=*/true);
	if (ok) {
		EXPECT_TRUE(points[4].allFinite());
		EXPECT_LT(points[4].norm(), 2.0) << "free vertex catapulted to " << points[4].transpose();
	}
}

// Even when per-corner cotangents are clamped (e.g. cot(3 deg) ~ 19.08),
// an unnormalized A = L^2 system has w_rim / w_patch ~ 1e6 whenever the free
// vertex's own patch edges clamp to wMin = 1e-6 (obtuse patch triangles) next
// to a slightly curved rim with O(1) weights, still launching the fill vertex
// tens of thousands of units outside the mesh. Row-normalizing L removes the
// weight-ratio blow-up at the root.
TEST(InternalsTest, FairMeshBoundedOnObtusePatchWithNormalRim)
{
	// Skinny hole with ~O(0.05) patch weights next to a ~3 deg rim triangle
	// (near cot(3 deg) ~ 19.08) and O(1) rim faces. Row-normalizing L keeps the
	// solve bounded regardless of rim-to-patch weight ratio.
	std::vector<Eigen::Matrix<double, 3, 1>> points = {
	    {1.0, 0.0, 0.0}, // 0: hole rim
	    {0.0, 0.05, 0.0}, // 1: hole rim
	    {-1.0, 0.0, 0.0}, // 2: hole rim
	    {0.0, -0.05, 0.0}, // 3: hole rim
	    {0.0, 0.0, 0.0}, // 4: free interior vertex
	    {2.0, 0.0, 0.0}, // 5: outer locked ring
	    {3.0, 0.05, 0.0}, // 6: outer locked ring (~3 deg rim triangle)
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
	const bool ok = halfmesh::detail::FairMesh(points, tris, locked, /*k=*/2, /*cotangent=*/true);
	if (ok) {
		EXPECT_TRUE(points[4].allFinite());
		EXPECT_LT(points[4].norm(), 2.0) << "free vertex catapulted to " << points[4].transpose();
	}
}

TEST(InternalsTest, FairMeshTranslationInvariantFarFromOrigin)
{
	const Eigen::Matrix<double, 3, 1> offset(1e6, -2e6, 3e6);
	std::vector<Eigen::Matrix<double, 3, 1>> localPts = {
	    {1.0, 0.0, 0.0},
	    {0.0, 1.0, 0.0},
	    {-1.0, 0.0, 0.0},
	    {0.0, -1.0, 0.0},
	    {0.2, -0.3, 0.5}, // free centre starting perturbed off-plane
	    {2.0, 0.0, 0.0},
	    {0.0, 2.0, 0.0},
	    {-2.0, 0.0, 0.0},
	    {0.0, -2.0, 0.0},
	};
	const std::vector<Eigen::Matrix<int, 3, 1>> tris = {
	    {4, 0, 1},
	    {4, 1, 2},
	    {4, 2, 3},
	    {4, 3, 0},
	    {0, 5, 6},
	    {0, 6, 1},
	    {1, 6, 7},
	    {1, 7, 2},
	    {2, 7, 8},
	    {2, 8, 3},
	    {3, 8, 5},
	    {3, 5, 0},
	};
	const std::vector<bool> locked = {true, true, true, true, false, true, true, true, true};

	std::vector<Eigen::Matrix<double, 3, 1>> shiftedPts = localPts;
	for (auto& p : shiftedPts)
		p += offset;

	ASSERT_TRUE(halfmesh::detail::FairMesh(localPts, tris, locked, /*k=*/2, /*cotangent=*/true));
	ASSERT_TRUE(halfmesh::detail::FairMesh(shiftedPts, tris, locked, /*k=*/2, /*cotangent=*/true));
	EXPECT_NEAR((shiftedPts[4] - offset - localPts[4]).norm(), 0.0, 1e-6);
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
