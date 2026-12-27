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
#include <numeric>
#include <stdexcept>
#include <vector>

#include "Decimator.h"
#include "MeshRemeshShared.h"
#include "ParallelFor.h"

#include <halfmesh/TriangleBVH.h>

#include <random>

using halfmesh::Mesh;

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

TEST(InternalsTest, HighestOfLowestMatchesAScanOfTheTriangle)
{
	// one plane: its highest corner
	const float one[3][3] = {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}};
	EXPECT_FLOAT_EQ(halfmesh::detail::HighestOfLowest(one), 3.f);
	// each plane low at its own corner: they meet in the middle
	const float tent[3][3] = {{0, 3, 3}, {3, 0, 3}, {3, 3, 0}};
	EXPECT_FLOAT_EQ(halfmesh::detail::HighestOfLowest(tent), 2.f);
	// at any size: where the three meet is a quotient of products of the values
	for (const float scale : {1e-25f, 1e25f}) {
		float scaled[3][3];
		for (int i = 0; i < 3; ++i)
			for (int c = 0; c < 3; ++c)
				scaled[i][c] = tent[i][c] * scale;
		EXPECT_FLOAT_EQ(halfmesh::detail::HighestOfLowest(scaled), 2.f * scale);
	}
	std::mt19937 rng(5);
	std::uniform_real_distribution<float> value(0.f, 1.f);
	const int steps = 200;
	for (int trial = 0; trial < 200; ++trial) {
		float plane[3][3];
		for (auto& row : plane)
			for (float& entry : row)
				entry = value(rng);
		float scanned = 0;
		for (int i = 0; i <= steps; ++i)
			for (int j = 0; i + j <= steps; ++j) {
				const float w1 = float(i) / steps, w2 = float(j) / steps, w0 = 1 - w1 - w2;
				float lowest = std::numeric_limits<float>::max();
				for (const auto& row : plane)
					lowest = std::min(lowest, row[0] * w0 + row[1] * w1 + row[2] * w2);
				scanned = std::max(scanned, lowest);
			}
		const float highest = halfmesh::detail::HighestOfLowest(plane);
		EXPECT_GE(highest, scanned - 1e-5f) << "trial " << trial;
		EXPECT_LE(highest, scanned + 2.f / steps) << "trial " << trial; // no plane is steeper than 1 a side
	}
}

// The edges of a face that spans a gap of the reference say nothing about its
// middle: the face is measured whole. At any size: the sides of a piece are
// multiplied three at a time on the way.
TEST(InternalsTest, AFaceOverAGapIsNotWithinTheReference)
{
	for (const float scale : {1.f, 1e-8f, 1e7f}) {
		SCOPED_TRACE(scale);
		// a flat 12 x 12 sheet of cells without the 2 x 2 cells at its middle
		Mesh sheet;
		const int n = 12;
		for (int y = 0; y <= n; ++y)
			for (int x = 0; x <= n; ++x)
				sheet.vertices.emplace_back(scale * float(x), scale * float(y), 0.f);
		for (int y = 0; y < n; ++y)
			for (int x = 0; x < n; ++x) {
				if (x >= 5 && x < 7 && y >= 5 && y < 7)
					continue;
				const Mesh::VIndex a = y * (n + 1) + x, b = a + 1, c = a + n + 1, d = c + 1;
				sheet.faces.emplace_back(a, b, d);
				sheet.faces.emplace_back(a, d, c);
			}
		sheet.RemoveUnreferencedVertices();
		const auto Within = [&](float tolerance, const Mesh::Vertex& a, const Mesh::Vertex& b, const Mesh::Vertex& c) {
			const Mesh::Vertex corners[3] = {a * scale, b * scale, c * scale};
			return halfmesh::detail::TriangleWithinForTest(sheet.vertices, sheet.faces, tolerance * scale, corners);
		};
		// over many faces of the sheet, a little above it
		EXPECT_TRUE(Within(0.5f, {0.2f, 0.2f, 0.1f}, {4.6f, 0.3f, 0.1f}, {0.3f, 4.7f, 0.1f}));
		EXPECT_FALSE(Within(0.5f, {0.2f, 0.2f, 0.6f}, {4.6f, 0.3f, 0.6f}, {0.3f, 4.7f, 0.6f}));
		// one corner tilted away
		EXPECT_FALSE(Within(0.5f, {0.2f, 0.2f, 0.1f}, {4.6f, 0.3f, 0.1f}, {0.3f, 4.7f, 0.7f}));
		// around the gap: the three edges lie on the sheet, the middle of the
		// gap is one cell from it
		const Mesh::Vertex around[3] = {{2.f, 3.f, 0.f}, {10.f, 3.f, 0.f}, {6.f, 10.5f, 0.f}};
		const halfmesh::TriangleBVH bvh(sheet);
		for (int k = 0; k < 3; ++k)
			for (int i = 0; i <= 64; ++i)
				EXPECT_LT(bvh.NearestPoint((around[k] + (around[(k + 1) % 3] - around[k]) * (i / 64.f)) * scale).dist, 1e-5f * scale);
		EXPECT_FALSE(Within(0.5f, around[0], around[1], around[2]));
		EXPECT_FALSE(Within(0.95f, around[0], around[1], around[2]));
		EXPECT_TRUE(Within(1.5f, around[0], around[1], around[2]));
		// over the open edge of the sheet by less than the tolerance, and by more
		EXPECT_TRUE(Within(0.5f, {1.f, -0.3f, 0.f}, {5.f, -0.3f, 0.f}, {3.f, 3.f, 0.f}));
		EXPECT_FALSE(Within(0.5f, {1.f, -0.8f, 0.f}, {5.f, -0.8f, 0.f}, {3.f, 3.f, 0.f}));
	}
}

namespace {

// a flat grid of unit cells as a part of the kernel, every vertex with `bound`
halfmesh::detail::DecimatorPart GridPart(int n, float bound)
{
	halfmesh::detail::DecimatorPart part;
	for (int y = 0; y <= n; ++y)
		for (int x = 0; x <= n; ++x)
			part.vertices.emplace_back(float(x), float(y), 0.f);
	for (int y = 0; y < n; ++y)
		for (int x = 0; x < n; ++x) {
			const Mesh::VIndex a = y * (n + 1) + x, b = a + 1, c = a + n + 1, d = c + 1;
			part.faces.emplace_back(a, b, d);
			part.faces.emplace_back(a, d, c);
		}
	part.bound.assign(part.vertices.size(), bound);
	part.vertexId.resize(part.vertices.size());
	std::iota(part.vertexId.begin(), part.vertexId.end(), 0u);
	part.faceId.resize(part.faces.size());
	std::iota(part.faceId.begin(), part.faceId.end(), 0u);
	return part;
}

} // namespace

// The bound is the mean over the planes of the faces. The plane of an open
// edge weighs several faces: it orders and places, and stays out of the mean.
TEST(InternalsTest, OpenEdgePlanesStayOutOfTheBound)
{
	const int n = 4;
	halfmesh::detail::DecimatorPart part = GridPart(n, 0.f); // all locked: the quadrics are those of the input
	const std::vector<Mesh::Face> faces = part.faces;
	ASSERT_TRUE(halfmesh::detail::Decimate(part));
	ASSERT_EQ(part.quadrics.size(), size_t((n + 1) * (n + 1)));
	ASSERT_EQ(part.lines.size(), part.quadrics.size());
	std::vector<int> degree(part.quadrics.size(), 0);
	for (const Mesh::Face& face : faces)
		for (int c = 0; c < 3; ++c)
			++degree[face[c]];
	for (int y = 0; y <= n; ++y)
		for (int x = 0; x <= n; ++x) {
			const size_t v = size_t(y) * (n + 1) + x;
			const bool open = x == 0 || y == 0 || x == n || y == n;
			EXPECT_NEAR(part.quadrics[v].Weight(), degree[v], 1e-9) << v;
			if (open)
				EXPECT_GT(part.lines[v].Weight(), 1.0) << v;
			else
				EXPECT_EQ(part.lines[v].Weight(), 0.0) << v;
		}
}

// A run that continues another is told which vertices have moved already.
TEST(InternalsTest, AVertexGivenAsMovedStaysMoved)
{
	halfmesh::detail::DecimatorPart part = GridPart(6, 1e-2f);
	part.moved.assign(part.vertices.size(), 1);
	ASSERT_TRUE(halfmesh::detail::Decimate(part));
	EXPECT_LT(part.faces.size(), size_t(72));
	for (const uint8_t moved : part.moved)
		EXPECT_EQ(moved, 1);
}

// The copies a piece holds of one vertex of its outline are one vertex where
// the piece goes back: no vertex ends up next to two of them.
TEST(InternalsTest, NoCollapseJoinsTwoCopiesOfAVertex)
{
	const int n = 8;
	const uint32_t copies[2] = {4 * (n + 1) + 2, 4 * (n + 1) + 6};
	for (const bool named : {false, true}) {
		SCOPED_TRACE(named);
		halfmesh::detail::DecimatorPart part = GridPart(n, 1e-2f);
		part.frozen.assign(part.vertices.size(), 0);
		part.frozen[copies[0]] = part.frozen[copies[1]] = 1;
		if (named) {
			part.copyOf.assign(part.vertices.size(), math::NO_ID);
			part.copyOf[copies[0]] = part.copyOf[copies[1]] = 0;
		}
		ASSERT_TRUE(halfmesh::detail::Decimate(part));
		EXPECT_LT(part.faces.size(), size_t(2 * n * n) / 2);
		std::vector<uint8_t> next[2];
		for (std::vector<uint8_t>& marks : next)
			marks.assign(part.vertices.size(), 0);
		for (const Mesh::Face& face : part.faces)
			for (int c = 0; c < 3; ++c)
				for (int k = 0; k < 2; ++k)
					if (part.vertexId[face[c]] == copies[k])
						next[k][face[(c + 1) % 3]] = next[k][face[(c + 2) % 3]] = 1;
		size_t shared = 0;
		for (size_t v = 0; v < part.vertices.size(); ++v)
			shared += next[0][v] && next[1][v];
		// (without the names the run does join them: the grid is flat)
		EXPECT_EQ(shared > 0, !named);
	}
}

// The quadric bound is a mean over planes: it lets a lone raised vertex go.
// With `leaveWithin` a vertex leaves its input place only while that place
// stays within the tolerance of the new faces.
TEST(InternalsTest, AVertexLeavesItsPlaceOnlyWithinTheTolerance)
{
	const int n = 8;
	const uint32_t lifted = 4 * (n + 1) + 4;
	const float height = 0.2f;
	for (const bool limited : {false, true}) {
		SCOPED_TRACE(limited);
		halfmesh::detail::DecimatorPart part = GridPart(n, height * height);
		part.vertices[lifted].z() = height;
		part.leaveWithin = limited ? 0.25f : 0.f;
		ASSERT_TRUE(halfmesh::detail::Decimate(part));
		EXPECT_LT(part.faces.size(), size_t(2 * n * n) / 2);
		bool inPlace = false;
		for (size_t v = 0; v < part.vertices.size(); ++v)
			inPlace = inPlace || (part.vertexId[v] == lifted && !part.moved[v] && part.vertices[v].z() == height);
		EXPECT_EQ(inPlace, limited);
	}
}

// The far steps are those of the collapses near the bound: with `stepAbove`
// a collapse within that share of the bound goes without the step test.
TEST(InternalsTest, TheStepIsTestedOnlyBeyondAShareOfTheBound)
{
	const auto Run = [](float maxStep, float stepAbove) {
		halfmesh::detail::DecimatorPart part = GridPart(24, 1e-2f);
		for (Mesh::Vertex& v : part.vertices)
			v.z() = 0.15f * std::sin(1.7f * v.x()) * std::cos(1.3f * v.y());
		part.maxStep = maxStep;
		part.stepAbove = stepAbove;
		EXPECT_TRUE(halfmesh::detail::Decimate(part));
		return part;
	};
	const halfmesh::detail::DecimatorPart plain = Run(0, 0), every = Run(0.5f, 0), beyond = Run(0.5f, 0.25f), none = Run(0.5f, 1);
	EXPECT_GT(every.faces.size(), plain.faces.size());
	EXPECT_LT(beyond.faces.size(), every.faces.size());
	EXPECT_GT(beyond.faces.size(), plain.faces.size());
	// (every collapse the bound takes is within the whole of it)
	ASSERT_EQ(none.faces.size(), plain.faces.size());
	ASSERT_EQ(none.vertices.size(), plain.vertices.size());
	for (size_t f = 0; f < plain.faces.size(); ++f)
		EXPECT_TRUE(none.faces[f] == plain.faces[f]) << f;
	for (size_t v = 0; v < plain.vertices.size(); ++v)
		EXPECT_TRUE(none.vertices[v] == plain.vertices[v]) << v;
}

// A part that comes with a reference and no record of how it lies against it
// is measured whole before any collapse: within the tolerance it goes on from
// what it measured, and else names the reference vertices of the place.
TEST(InternalsTest, AnUnmeasuredPartIsMeasuredAgainstItsReference)
{
	const int n = 8;
	const uint32_t lifted = 4 * (n + 1) + 4;
	const float tolerance = 0.05f;
	for (const float height : {0.5f * tolerance, 2 * tolerance}) {
		SCOPED_TRACE(height);
		halfmesh::detail::DecimatorPart part = GridPart(n, tolerance * tolerance);
		part.distance = true;
		part.unmeasured = true;
		part.refVertices = part.vertices;
		part.refVertices[lifted].z() = height;
		part.refFaces = part.faces;
		part.refId = part.vertexId;
		part.refTolerance.assign(part.vertices.size(), tolerance * tolerance);
		part.refIndex = part.vertexId;
		part.refIndex[lifted] = math::NO_ID;
		part.moved.assign(part.vertices.size(), 0);
		part.moved[lifted] = 1;
		const size_t numFaces = part.faces.size();
		const bool within = height <= tolerance;
		ASSERT_EQ(halfmesh::detail::Decimate(part), within);
		if (within) {
			EXPECT_TRUE(part.offending.empty());
			EXPECT_LT(part.faces.size(), numFaces);
			ASSERT_EQ(part.faceError.size(), part.faces.size());
			// the lifted vertex is held by a face, which says how far it is
			const float most = *std::max_element(part.faceError.begin(), part.faceError.end());
			EXPECT_GE(most, height * 0.999f);
			EXPECT_LE(most, tolerance * 1.001f);
		} else {
			EXPECT_NE(std::find(part.offending.begin(), part.offending.end(), lifted), part.offending.end());
		}
	}
}

// Under the distance bound the quadrics are those of the faces as they are. A
// candidate whose best point is a tolerance off them in the mean is left out
// before the measured test, which a gentler surface still gets.
TEST(InternalsTest, ACandidateFarFromItsPlanesIsNotMeasured)
{
	const int n = 12;
	const float tolerance = 0.05f;
	// (the two ends of every edge, the diagonals too, at different heights)
	const float levels[2][2] = {{1.f, -1.f}, {-1.f / 3, 1.f / 3}};
	const auto Run = [&](float height) {
		halfmesh::detail::DecimatorPart part = GridPart(n, tolerance * tolerance);
		for (int y = 0; y <= n; ++y)
			for (int x = 0; x <= n; ++x)
				part.vertices[y * (n + 1) + x].z() = height * levels[y % 2][x % 2];
		part.distance = true;
		part.unmeasured = true;
		part.refVertices = part.vertices;
		part.refFaces = part.faces;
		part.refId = part.vertexId;
		part.refTolerance.assign(part.vertices.size(), tolerance * tolerance);
		part.refIndex = part.vertexId;
		part.moved.assign(part.vertices.size(), 0);
		EXPECT_TRUE(halfmesh::detail::Decimate(part));
		return part;
	};
	const size_t numFaces = size_t(2) * n * n;
	const halfmesh::detail::DecimatorPart rough = Run(10 * tolerance), gentle = Run(tolerance / 8);
	EXPECT_EQ(rough.numMeasured, 0u);
	EXPECT_EQ(rough.faces.size(), numFaces);
	EXPECT_GT(gentle.numMeasured, 0u);
	EXPECT_LT(gentle.faces.size(), numFaces);
}

TEST(InternalsTest, ParallelForEachRunsEveryIndexOnce)
{
	BS::light_thread_pool pool(4);
	std::vector<std::atomic<int>> seen(1000);
	halfmesh::detail::ParallelForEach(pool, seen.size(), [&](size_t i) { ++seen[i]; });
	for (const std::atomic<int>& count : seen)
		EXPECT_EQ(count.load(), 1);
	EXPECT_THROW(halfmesh::detail::ParallelForEach(pool, size_t(100), [](size_t i) {
		             if (i == 37)
			             throw std::runtime_error("37");
	             }),
	             std::runtime_error);
	// and the pool is as good as before
	std::atomic<int> sum{0};
	halfmesh::detail::ParallelForEach(pool, size_t(10), [&](size_t i) { sum += static_cast<int>(i); });
	EXPECT_EQ(sum.load(), 45);
}
