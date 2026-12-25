/*
* MeshHolesTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for MeshHoles.cpp:
//   Mesh::CloseHoles — Liepa minimum-weight hole filling (+ refine + fairing).
//
// Tests:
//   1. Synthetic hexagonal hole: a planar ring of triangles with the centre
//      missing -> exactly one boundary loop; CloseHoles closes it, mesh becomes
//      watertight (no boundary loops), face count grows, holesFaces reports the
//      new faces, filled patch stays near the hole plane.
//   2. mesh.ply with a contiguous patch of faces removed (vertices kept) -> one
//      new hole; CloseHoles closes it; boundary-loop count drops back; result is
//      a valid manifold (ListHalfEdges rebuilds, no degenerate faces, returned
//      count matches), face count increases.
//   3. Watertight mesh has no holes: CloseHoles returns 0, mesh unchanged.
//   4. maxHoleEdges cap: only holes at or below the requested size are closed.
//   5. A loop that outlines its own component (an isolated or pinched triangle,
//      a small flat fragment, the rim of a small grid) is left open; a small
//      hole in a closed surface is still filled.
//   6. CloseHolesParams: each physical and edge limit, the exclude / only masks
//      (following the implicit repair), the fill modes, the returned faces and
//      rims, and agreement with the edge-limit overload.

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/TriangleKDTree.h>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace halfmesh {
namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static std::string TestMeshPath()
{
	return (std::filesystem::path(__FILE__).parent_path()
	        / "data" / "mesh.ply")
	    .string();
}

// Count boundary loops (holes) via the library's own hole enumeration. Force a
// rebuild for measurements made after direct face edits.
static unsigned CountBoundaryLoops(Mesh& m)
{
	m.halfMesh.Clear();
	m.ListHalfEdges();
	if (m.halfMesh.Empty())
		return 0;
	std::vector<std::vector<Mesh::VIndex>> holes;
	m.halfMesh.EnumerateHoles(holes);
	return static_cast<unsigned>(holes.size());
}

// Size (in edges) of the smallest boundary loop: the CloseHoles cap that fills
// exactly that hole and leaves every larger one open.
static unsigned SmallestHoleEdges(Mesh& m)
{
	m.halfMesh.Clear();
	m.ListHalfEdges();
	std::vector<std::vector<Mesh::VIndex>> holes;
	m.halfMesh.EnumerateHoles(holes);
	unsigned smallest = 0;
	for (const auto& hole : holes)
		if (smallest == 0 || hole.size() < smallest)
			smallest = static_cast<unsigned>(hole.size());
	return smallest;
}

// Number of duplicate faces (winding-agnostic: sorted vertex triple).
static unsigned CountDuplicateFaces(const Mesh& m)
{
	std::map<std::array<Mesh::VIndex, 3>, int> seen;
	for (const auto& f : m.faces) {
		std::array<Mesh::VIndex, 3> key{f[0], f[1], f[2]};
		std::sort(key.begin(), key.end());
		++seen[key];
	}
	unsigned dup = 0;
	for (const auto& kv : seen)
		if (kv.second > 1)
			dup += static_cast<unsigned>(kv.second - 1);
	return dup;
}

// Number of faces whose three vertex POSITIONS repeat another face's: a cap laid
// back to back on a fragment the build has split off by vertex duplication shares
// no vertex index with it.
static unsigned CountCoincidentFaces(const Mesh& m)
{
	std::map<std::array<std::array<float, 3>, 3>, int> seen;
	for (const auto& f : m.faces) {
		std::array<std::array<float, 3>, 3> key;
		for (int k = 0; k < 3; ++k)
			key[k] = {m.vertices[f[k]].x(), m.vertices[f[k]].y(), m.vertices[f[k]].z()};
		std::sort(key.begin(), key.end());
		++seen[key];
	}
	unsigned dup = 0;
	for (const auto& kv : seen)
		if (kv.second > 1)
			dup += static_cast<unsigned>(kv.second - 1);
	return dup;
}

// Number of faces with a repeated or NaN vertex (should be zero).
static unsigned CountDegenerateFaces(const Mesh& m)
{
	unsigned bad = 0;
	for (const auto& f : m.faces) {
		if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) {
			++bad;
			continue;
		}
		const Mesh::Vertex& a = m.vertices[f[0]];
		const Mesh::Vertex& b = m.vertices[f[1]];
		const Mesh::Vertex& c = m.vertices[f[2]];
		if ((b - a).cross(c - a).norm() <= 0.f)
			++bad;
	}
	return bad;
}

// Build a flat (z=0) triangulated grid of (W x H) quads, each split into two
// triangles with consistent +z winding, then remove the faces touching the
// single interior vertex nearest the centre to carve an interior polygonal hole
// surrounded entirely by mesh (so the hole is a separate boundary loop, in
// addition to the outer rim).  Returns the holed mesh.
static Mesh MakeGridWithInteriorHole(int W = 4, int H = 4)
{
	Mesh m;
	const int nx = W + 1, ny = H + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y < ny; ++y)
		for (int x = 0; x < nx; ++x)
			m.vertices.emplace_back(static_cast<float>(x),
			                        static_cast<float>(y), 0.f);
	for (int y = 0; y < H; ++y) {
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			// two triangles, CCW from +z
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	}
	// carve a hole around an interior vertex (not on the outer rim)
	const int cx = W / 2, cy = H / 2;
	const int center = vid(cx, cy);
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f) {
		const auto& fc = m.faces[f];
		if (fc[0] == center || fc[1] == center || fc[2] == center)
			rm.push_back(f);
	}
	m.RemoveFaces(rm); // keep vertices -> interior hole
	m.RemoveUnreferencedVertices(); // drop the now-isolated centre vertex
	return m;
}

// ---------------------------------------------------------------------------
// 1. Synthetic hexagonal hole
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, FillsSyntheticPolygonHole)
{
	Mesh m = MakeGridWithInteriorHole(4, 4);

	// The holed grid has exactly TWO boundary loops: the interior hole and the
	// outer rim. We want CloseHoles to fill the smaller (interior) one.
	const unsigned loopsBefore = CountBoundaryLoops(m);
	ASSERT_EQ(loopsBefore, 2u);

	const size_t facesBefore = m.faces.size();

	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	const unsigned closed = m.CloseHoles(SmallestHoleEdges(m), &holesFaces);

	EXPECT_EQ(closed, 1u);
	ASSERT_EQ(holesFaces.size(), 1u);
	EXPECT_FALSE(holesFaces[0].empty());
	EXPECT_GT(m.faces.size(), facesBefore);

	// Exactly one boundary loop should remain (the outer rim).
	const unsigned loopsAfter = CountBoundaryLoops(m);
	EXPECT_EQ(loopsAfter, 1u);

	// No degenerate faces introduced.
	EXPECT_EQ(CountDegenerateFaces(m), 0u);

	// Geometric sanity: every patch vertex lies near the z=0 hole plane.
	std::set<Mesh::VIndex> patchVerts;
	for (Mesh::FIndex f : holesFaces[0])
		for (int e = 0; e < 3; ++e)
			patchVerts.insert(m.faces[f][e]);
	for (Mesh::VIndex v : patchVerts)
		EXPECT_NEAR(m.vertices[v].z(), 0.f, 1e-3f);
}

// vertexColors is a per-vertex array that must stay parallel to `vertices`
// (Mesh::vertexColors). Hole filling appends interior patch vertices, so it has
// to append colors too -- pre-fix it grew `vertices` alone, leaving the colors
// array short and every later index-based per-vertex op reading out of bounds.
TEST(MeshHolesTest, CloseHolesKeepsVertexColorsInLockstep)
{
	Mesh m = MakeGridWithInteriorHole(6, 6);
	for (size_t i = 0; i < m.vertices.size(); ++i)
		m.vertexColors.emplace_back(uint8_t(7), uint8_t(9), uint8_t(11));
	const size_t vertsBefore = m.vertices.size();

	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m)), 1u);

	ASSERT_GT(m.vertices.size(), vertsBefore) << "fill must have added interior vertices";
	ASSERT_EQ(m.vertexColors.size(), m.vertices.size());
	EXPECT_TRUE(m.ValidateInvariants());
	// pre-existing colors survive untouched; the patch takes the loop's mean
	for (size_t i = 0; i < m.vertexColors.size(); ++i) {
		EXPECT_EQ(static_cast<int>(m.vertexColors[i].x()), 7) << "at slot " << i;
		EXPECT_EQ(static_cast<int>(m.vertexColors[i].y()), 9) << "at slot " << i;
		EXPECT_EQ(static_cast<int>(m.vertexColors[i].z()), 11) << "at slot " << i;
	}
}

TEST(MeshHolesTest, RemoveVerticesAndFillLeavesPreExistingHoles)
{
	Mesh m;
	// Closed octahedron: removing vertex 0 exposes a four-edge loop.
	m.vertices = {
	    {0.f, 0.f, 1.f}, {0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, -1.f, 0.f},
	    // Separate tetrahedron with its base intentionally left open.
	    {5.f, 0.f, 0.f},
	    {6.f, 0.f, 0.f},
	    {5.f, 1.f, 0.f},
	    {5.f, 0.f, 1.f}};
	m.faces = {
	    {0, 2, 3}, {0, 3, 4}, {0, 4, 5}, {0, 5, 2}, {1, 3, 2}, {1, 4, 3}, {1, 5, 4}, {1, 2, 5}, {6, 7, 9}, {7, 8, 9}, {8, 6, 9}};
	ASSERT_EQ(CountBoundaryLoops(m), 1u);

	EXPECT_EQ(m.RemoveVerticesAndFill({0}), 1u);
	ASSERT_EQ(CountBoundaryLoops(m), 1u);

	std::vector<std::vector<Mesh::VIndex>> holes;
	m.halfMesh.EnumerateHoles(holes);
	ASSERT_EQ(holes.size(), 1u);
	for (Mesh::VIndex vertex : holes.front())
		EXPECT_GE(m.vertices[vertex].x(), 5.f)
		    << "selected-vertex fill closed the unrelated smaller hole";
}

// Classification and removal both read the half-edge only, so the call needs no
// face snapshot on entry and produces none inside a pipeline scope.
TEST(MeshHolesTest, RemoveVerticesAndFillNeedsNoFaceSnapshot)
{
	Mesh m;
	// Closed octahedron: removing vertex 0 exposes a four-edge loop.
	m.vertices = {
	    {0.f, 0.f, 1.f}, {0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}};
	m.faces = {
	    {0, 2, 3}, {0, 3, 4}, {0, 4, 5}, {0, 5, 2}, {1, 3, 2}, {1, 4, 3}, {1, 5, 4}, {1, 2, 5}};
	m.BeginHalfEdgePipeline();
	ASSERT_TRUE(m.faces.empty());

	HalfMesh::ResetBuildCount();
	HalfMesh::ResetFFacesCount();
	EXPECT_EQ(m.RemoveVerticesAndFill({0}), 1u);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_EQ(HalfMesh::FFacesCount(), 0u);
	EXPECT_TRUE(m.faces.empty());

	m.EndHalfEdgePipeline();
	EXPECT_TRUE(m.ValidateHalfMesh());
	EXPECT_EQ(CountBoundaryLoops(m), 0u);
}

TEST(MeshHolesTest, RemoveVerticesAndFillLeavesTrimmedBoundaryOpen)
{
	constexpr unsigned radialSegments = 8;
	constexpr unsigned heightSegments = 2;
	Mesh mesh;
	for (unsigned height = 0; height <= heightSegments; ++height) {
		for (unsigned radial = 0; radial < radialSegments; ++radial) {
			const float angle = 6.283185307179586f * radial / radialSegments;
			mesh.vertices.emplace_back(std::cos(angle), static_cast<float>(height), std::sin(angle));
		}
	}
	for (unsigned height = 0; height < heightSegments; ++height) {
		for (unsigned radial = 0; radial < radialSegments; ++radial) {
			const unsigned next = (radial + 1) % radialSegments;
			const Mesh::VIndex a = height * radialSegments + radial;
			const Mesh::VIndex b = height * radialSegments + next;
			const Mesh::VIndex c = (height + 1) * radialSegments + radial;
			const Mesh::VIndex d = (height + 1) * radialSegments + next;
			mesh.faces.emplace_back(a, b, d);
			mesh.faces.emplace_back(a, d, c);
		}
	}
	std::vector<Mesh::VIndex> topRing;
	for (unsigned radial = 0; radial < radialSegments; ++radial)
		topRing.emplace_back(heightSegments * radialSegments + radial);
	ASSERT_EQ(CountBoundaryLoops(mesh), 2u);

	EXPECT_EQ(mesh.RemoveVerticesAndFill(topRing), 0u);
	EXPECT_EQ(CountBoundaryLoops(mesh), 2u);
}

// ---------------------------------------------------------------------------
// 1b. Wavy (non-planar) hole: the refine-stage valence/cap flips act on
// non-planar quads, where a flip can fold a patch triangle over. After
// filling, no two edge-adjacent faces touching the patch may have opposing
// normals (a fold shows up as adjacent unit-normal dot ≈ -1).
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, WavyHolePatchKeepsOrientation)
{
	const int W = 10, H = 10;
	Mesh m;
	const int nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			m.vertices.emplace_back(
			    static_cast<float>(x), static_cast<float>(y),
			    0.8f * std::sin(1.7f * static_cast<float>(x)) * std::cos(1.3f * static_cast<float>(y)));
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	// carve a 3x3-vertex hole in the middle -> jagged non-planar boundary
	std::vector<Mesh::FIndex> rm;
	auto inHole = [&](int v) {
		const int x = v % nx, y = v / nx;
		return x >= 4 && x <= 6 && y >= 4 && y <= 6;
	};
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inHole(m.faces[f][0]) || inHole(m.faces[f][1]) || inHole(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();
	ASSERT_EQ(CountBoundaryLoops(m), 2u);

	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m), &holesFaces), 1u);
	ASSERT_EQ(CountBoundaryLoops(m), 1u);
	EXPECT_EQ(CountDegenerateFaces(m), 0u);

	// Orientation consistency around the patch: for every mesh edge shared by
	// two faces of which at least one belongs to the patch, the unit normals
	// must not oppose each other.
	std::set<Mesh::FIndex> patch(holesFaces[0].begin(), holesFaces[0].end());
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, std::vector<Mesh::FIndex>> emap;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = m.faces[f][e], b = m.faces[f][(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			emap[{a, b}].push_back(f);
		}
	auto unitNormal = [&](Mesh::FIndex f) {
		const auto& fc = m.faces[f];
		return Eigen::Vector3f((m.vertices[fc[1]] - m.vertices[fc[0]])
		                           .cross(m.vertices[fc[2]] - m.vertices[fc[0]])
		                           .normalized());
	};
	for (const auto& kv : emap) {
		if (kv.second.size() != 2)
			continue;
		const Mesh::FIndex f0 = kv.second[0], f1 = kv.second[1];
		if (!patch.count(f0) && !patch.count(f1))
			continue;
		EXPECT_GT(unitNormal(f0).dot(unitNormal(f1)), -0.5f)
		    << "folded patch triangle: faces " << f0 << " and " << f1
		    << " have opposing normals";
	}
}

// ---------------------------------------------------------------------------
// 1c. Denser wavy hole that triggers refine collapses. A hole-patch edge
// collapse must not fold a surviving triangle over (orientation gate) nor
// create a duplicate face (link condition) — the same guards flips already had.
// The larger hole + short mean boundary edge exercises CollapseShortEdges hard.
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, DenseWavyHolePatchCollapsesStayValid)
{
	const int W = 14, H = 14;
	Mesh m;
	const int nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			m.vertices.emplace_back(
			    static_cast<float>(x), static_cast<float>(y),
			    0.35f * std::sin(0.8f * static_cast<float>(x)) * std::cos(0.8f * static_cast<float>(y)));
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	// carve a 5x5-vertex hole in the middle -> non-planar patch that refine must
	// remesh (split/collapse ops), mild enough that a correct fill has no folds.
	auto inHole = [&](int v) {
		const int x = v % nx, y = v / nx;
		return x >= 5 && x <= 9 && y >= 5 && y <= 9;
	};
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inHole(m.faces[f][0]) || inHole(m.faces[f][1]) || inHole(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();
	ASSERT_EQ(CountBoundaryLoops(m), 2u);

	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m), &holesFaces), 1u);
	ASSERT_EQ(CountBoundaryLoops(m), 1u);
	EXPECT_EQ(CountDegenerateFaces(m), 0u);
	// Link condition: a collapse must never emit a face duplicating another.
	EXPECT_EQ(CountDuplicateFaces(m), 0u);

	// Orientation: no edge-adjacent pair touching the patch may have opposing
	// (folded) normals.
	std::set<Mesh::FIndex> patch(holesFaces[0].begin(), holesFaces[0].end());
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, std::vector<Mesh::FIndex>> emap;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = m.faces[f][e], b = m.faces[f][(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			emap[{a, b}].push_back(f);
		}
	auto unitNormal = [&](Mesh::FIndex f) {
		const auto& fc = m.faces[f];
		return Eigen::Vector3f((m.vertices[fc[1]] - m.vertices[fc[0]])
		                           .cross(m.vertices[fc[2]] - m.vertices[fc[0]])
		                           .normalized());
	};
	for (const auto& kv : emap) {
		if (kv.second.size() != 2)
			continue;
		const Mesh::FIndex f0 = kv.second[0], f1 = kv.second[1];
		if (!patch.count(f0) && !patch.count(f1))
			continue;
		EXPECT_GT(unitNormal(f0).dot(unitNormal(f1)), -0.5f)
		    << "folded patch triangle: faces " << f0 << " and " << f1;
	}
}

// ---------------------------------------------------------------------------
// 1d. Analytic sphere (dome) hole: thin-plate fairing must keep the filled
// patch ON the surrounding surface. A patch-only bi-Laplacian is blind to the
// surrounding tangent and sags the fill toward the chord; augmenting the solve
// with the parent one-ring around the boundary makes the patch follow the
// sphere. Every dome vertex sits at distance R from the origin, so patch
// vertices (incl. refine/fairing interior ones) must stay near radius R.
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, DomeHolePatchFollowsSphereCurvature)
{
	const int W = 16, H = 16;
	const float R = 10.f, span = 10.f;
	Mesh m;
	const int nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x) {
			const float fx = span * (static_cast<float>(x) / W - 0.5f);
			const float fy = span * (static_cast<float>(y) / H - 0.5f);
			const float z = std::sqrt(std::max(0.f, R * R - fx * fx - fy * fy));
			m.vertices.emplace_back(fx, fy, z); // exactly on the sphere of radius R
		}
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	auto inHole = [&](int v) { const int x = v % nx, y = v / nx; return x >= 5 && x <= 11 && y >= 5 && y <= 11; };
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inHole(m.faces[f][0]) || inHole(m.faces[f][1]) || inHole(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();
	ASSERT_EQ(CountBoundaryLoops(m), 2u);

	const size_t vBefore = m.vertices.size();
	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m), &holesFaces), 1u);
	EXPECT_EQ(CountDegenerateFaces(m), 0u);

	std::set<Mesh::VIndex> patchVerts;
	for (const auto& hf : holesFaces)
		for (Mesh::FIndex f : hf)
			for (int e = 0; e < 3; ++e)
				patchVerts.insert(m.faces[f][e]);
	// refine must have added interior vertices (else fairing never runs and the
	// test is vacuous).
	bool hasInterior = false;
	float maxDev = 0.f;
	for (Mesh::VIndex v : patchVerts) {
		if (v >= vBefore)
			hasInterior = true;
		maxDev = std::max(maxDev, std::fabs(m.vertices[v].norm() - R));
	}
	EXPECT_TRUE(hasInterior) << "refine added no interior vertices";
	// Ring-supported fairing follows the sphere (< ~0.5% of R here); a patch-only
	// bi-Laplacian sags the fill (> 3% of R).
	EXPECT_LT(maxDev, 0.015f * R)
	    << "patch drifted off the sphere: max radial deviation " << maxDev;
}

// ---------------------------------------------------------------------------
// 1e. Valence-driven flips must score hole-boundary vertices at their full-mesh
// (post-fill) valence, not their patch-only edge count. Counting only patch
// edges makes a boundary vertex look under-connected (2-3 vs target), so flips
// pile diagonals onto vertices already crowded by the surrounding mesh. Seeding
// with the parent one-ring degree keeps the closed-mesh valence near ideal (6)
// around the seam.
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, HolePatchFlipsUseFullMeshValence)
{
	const int W = 14, H = 14;
	Mesh m;
	const int nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			m.vertices.emplace_back(
			    static_cast<float>(x), static_cast<float>(y),
			    0.35f * std::sin(0.8f * static_cast<float>(x)) * std::cos(0.8f * static_cast<float>(y)));
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	auto inHole = [&](int v) { const int x = v % nx, y = v / nx; return x >= 5 && x <= 9 && y >= 5 && y <= 9; };
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inHole(m.faces[f][0]) || inHole(m.faces[f][1]) || inHole(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();

	const size_t vBefore = m.vertices.size();
	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m), &holesFaces), 1u);

	// original vertices that end up in the patch = the hole boundary loop; each
	// becomes fully interior, so ideal valence is 6.
	std::set<Mesh::VIndex> loopVerts;
	for (const auto& hf : holesFaces)
		for (Mesh::FIndex f : hf)
			for (int e = 0; e < 3; ++e)
				if (m.faces[f][e] < vBefore)
					loopVerts.insert(m.faces[f][e]);
	ASSERT_FALSE(loopVerts.empty());

	std::map<Mesh::VIndex, int> degree;
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> edges;
	for (const auto& f : m.faces)
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = f[e], b = f[(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			edges.insert({a, b});
		}
	for (const auto& pr : edges) {
		++degree[pr.first];
		++degree[pr.second];
	}
	int maxValence = 0;
	long energy = 0;
	for (Mesh::VIndex v : loopVerts) {
		const int d = degree[v];
		maxValence = std::max(maxValence, d);
		energy += static_cast<long>(d - 6) * (d - 6);
	}
	// Patch-local valence over-connects the seam (a valence-8 vertex, energy ~11);
	// full-mesh seeding keeps it near ideal (max 7, energy ~2).
	EXPECT_LE(maxValence, 7) << "hole-boundary vertex over-connected";
	EXPECT_LT(energy, 7) << "seam valence-deviation energy too high: " << energy;
}

// ---------------------------------------------------------------------------
// 1f. Refine must apply ALL non-conflicting short-edge collapses per snapshot,
// not one-per-rebuild. The old cap (10 collapses per refine iteration) starved
// collapses on larger patches, leaving many interior edges below the 0.7*mean
// floor; batching drives almost all patch edges above it.
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, HolePatchCollapsesReachEdgeLengthFloor)
{
	const int W = 14, H = 14;
	Mesh m;
	const int nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			m.vertices.emplace_back(
			    static_cast<float>(x), static_cast<float>(y),
			    0.35f * std::sin(0.8f * static_cast<float>(x)) * std::cos(0.8f * static_cast<float>(y)));
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	auto inHole = [&](int v) { const int x = v % nx, y = v / nx; return x >= 5 && x <= 9 && y >= 5 && y <= 9; };
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inHole(m.faces[f][0]) || inHole(m.faces[f][1]) || inHole(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();

	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	ASSERT_EQ(m.CloseHoles(SmallestHoleEdges(m), &holesFaces), 1u);

	// collect the patch's undirected edges and their lengths
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> pedges;
	for (Mesh::FIndex f : holesFaces[0])
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = m.faces[f][e], b = m.faces[f][(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			pedges.insert({a, b});
		}
	ASSERT_GT(pedges.size(), 40u) << "patch too small to exercise collapse batching";
	double sum = 0.0;
	for (const auto& pr : pedges)
		sum += (m.vertices[pr.first] - m.vertices[pr.second]).norm();
	const double mean = sum / static_cast<double>(pedges.size());
	unsigned shortEdges = 0;
	for (const auto& pr : pedges)
		if ((m.vertices[pr.first] - m.vertices[pr.second]).norm() < 0.7 * mean)
			++shortEdges;
	// Batched collapses leave < ~5% of patch edges below the floor; the old
	// one-collapse-per-rebuild cap leaves ~30% on this patch.
	EXPECT_LT(shortEdges, pedges.size() / 10)
	    << shortEdges << " of " << pedges.size() << " patch edges below 0.7*mean";
}

// ---------------------------------------------------------------------------
// 2. mesh.ply with a removed contiguous patch
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, FillsHoleInRealMesh)
{
	Mesh m;
	ASSERT_TRUE(m.Load(TestMeshPath())) << "could not load " << TestMeshPath();

	// Clean the mesh to a manifold so a single-face removal carves a clean hole.
	m.RemoveDuplicateFaces();
	m.RemoveUnreferencedVertices();
	m.RemoveDegenerateFaces();
	m.RemoveUnreferencedVertices();
	m.ListVertexFaces();
	m.FixNonManifold();

	const unsigned loopsBefore = CountBoundaryLoops(m);

	// Build a clean half-edge view to identify strictly-interior vertices.
	m.ListHalfEdges();
	ASSERT_FALSE(m.halfMesh.Empty());
	const HalfMesh& hm = m.halfMesh;

	// edge -> incidence count, from m.faces (independent of half-edge state).
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, int> edgeCount;
	auto ekey = [](Mesh::VIndex a, Mesh::VIndex b) {
		return std::make_pair(std::min(a, b), std::max(a, b));
	};
	for (const auto& f : m.faces)
		for (int e = 0; e < 3; ++e)
			++edgeCount[ekey(f[e], f[(e + 1) % 3])];

	// Pick a face whose three edges are each shared by exactly two faces AND
	// whose three vertices are all strictly interior (on no existing boundary
	// loop). Removing it then carves a clean, isolated triangular hole that adds
	// exactly one new boundary loop (it cannot merge with an existing one).
	Mesh::FIndex seed = math::NO_ID;
	for (Mesh::FIndex f = 0; f < m.faces.size() && seed == math::NO_ID; ++f) {
		const Mesh::Face& fc = m.faces[f];
		if (hm.VIsBoundary(fc[0]) || hm.VIsBoundary(fc[1]) || hm.VIsBoundary(fc[2]))
			continue;
		bool clean = true;
		for (int e = 0; e < 3; ++e)
			if (edgeCount[ekey(fc[e], fc[(e + 1) % 3])] != 2) {
				clean = false;
				break;
			}
		if (clean)
			seed = f;
	}
	ASSERT_NE(seed, math::NO_ID) << "no clean strictly-interior face found";

	std::vector<Mesh::FIndex> removes{seed};
	const size_t patchSize = removes.size();
	m.RemoveFaces(removes); // keeps vertices -> creates a triangular hole

	const unsigned loopsHoled = CountBoundaryLoops(m);
	ASSERT_GT(loopsHoled, loopsBefore)
	    << "removing the patch should have created a new boundary loop";

	const size_t facesAfterRemove = m.faces.size();

	// snapshot the holed surface for a one-sided surface-fidelity check
	const Mesh holedSnapshot = m;
	const float bboxDiag = holedSnapshot.ComputeAABBox().diagonal().norm();

	// Fill every hole no larger than the triangular one we just carved. This real
	// mesh has a handful of equally small pre-existing loops, so the assertion is
	// on the bookkeeping (loops closed == loops that disappeared), not on a
	// hard-coded count.
	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	const unsigned closed = m.CloseHoles(SmallestHoleEdges(m), &holesFaces);

	EXPECT_GE(closed, 1u);
	EXPECT_EQ(closed, holesFaces.size());
	EXPECT_GT(m.faces.size(), facesAfterRemove);

	EXPECT_EQ(loopsHoled, loopsBefore + 1u);
	const unsigned loopsClosed = CountBoundaryLoops(m);
	EXPECT_EQ(loopsClosed, loopsHoled - closed);

	// Result is a valid manifold: half-edge rebuild succeeds, no degenerates.
	m.ListHalfEdges();
	EXPECT_FALSE(m.halfMesh.Empty());
	EXPECT_EQ(CountDegenerateFaces(m), 0u);

	// Filled at least as many triangles as we removed (a hole needs covering).
	size_t added = 0;
	for (const auto& hf : holesFaces)
		added += hf.size();
	EXPECT_GE(added, patchSize > 0 ? 1u : 0u);

	// Surface fidelity: every vertex of every patch face stays close to the
	// surrounding (holed) surface — a one-sided distance check that also covers
	// any interior (refine/fairing) vertices added by the patch.
	{
		TriangleKdTree kdtree(holedSnapshot);
		std::set<Mesh::VIndex> patchVerts;
		for (const auto& hf : holesFaces)
			for (Mesh::FIndex f : hf)
				for (int e = 0; e < 3; ++e)
					patchVerts.insert(m.faces[f][e]);
		ASSERT_FALSE(patchVerts.empty());
		for (Mesh::VIndex v : patchVerts) {
			const auto nn = kdtree.NearestPoint(m.vertices[v]);
			ASSERT_TRUE(nn.IsValid());
			EXPECT_LT(nn.dist, 0.05f * bboxDiag)
			    << "patch vertex " << v << " drifted from the surface";
		}
	}
}

// ---------------------------------------------------------------------------
// 3. Watertight mesh -> nothing to close
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, NoHolesReturnsZero)
{
	// A closed tetrahedron.
	Mesh m;
	m.vertices = {
	    Mesh::Vertex(0, 0, 0),
	    Mesh::Vertex(1, 0, 0),
	    Mesh::Vertex(0, 1, 0),
	    Mesh::Vertex(0, 0, 1),
	};
	m.faces = {
	    Mesh::Face(0, 2, 1),
	    Mesh::Face(0, 1, 3),
	    Mesh::Face(0, 3, 2),
	    Mesh::Face(1, 2, 3),
	};
	ASSERT_EQ(CountBoundaryLoops(m), 0u);

	const size_t facesBefore = m.faces.size();
	const unsigned closed = m.CloseHoles();
	EXPECT_EQ(closed, 0u);
	EXPECT_EQ(m.faces.size(), facesBefore);
}

// ---------------------------------------------------------------------------
// 4. maxHoleEdges cap respected
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, RespectsHoleSizeLimit)
{
	// Two independent holed grids, each with its own interior hole + outer rim.
	Mesh a = MakeGridWithInteriorHole(4, 4);
	Mesh m = a;
	// offset and append a second holed grid
	const Mesh::VIndex voff = static_cast<Mesh::VIndex>(m.vertices.size());
	for (const auto& v : a.vertices)
		m.vertices.emplace_back(v + Mesh::Vertex(100, 0, 0));
	for (const auto& f : a.faces)
		m.faces.emplace_back(Mesh::Face(f[0] + voff, f[1] + voff, f[2] + voff));

	// 2 interior holes + 2 outer rims = 4 boundary loops.
	ASSERT_EQ(CountBoundaryLoops(m), 4u);

	// A cap below the interior holes fills nothing.
	const unsigned holeEdges = SmallestHoleEdges(m);
	ASSERT_GT(holeEdges, 1u);
	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	EXPECT_EQ(m.CloseHoles(holeEdges - 1, &holesFaces), 0u);
	EXPECT_TRUE(holesFaces.empty());
	EXPECT_EQ(CountBoundaryLoops(m), 4u);

	// At the interior-hole size both are filled and only the two rims remain.
	EXPECT_EQ(m.CloseHoles(holeEdges, &holesFaces), 2u);
	EXPECT_EQ(holesFaces.size(), 2u);
	EXPECT_EQ(CountBoundaryLoops(m), 2u);
}

// ---------------------------------------------------------------------------
// 5. Outlines are not holes
// ---------------------------------------------------------------------------
// Append a separate triangle fan: positions `fragment`, faces indexing into them.
static void AppendFragment(Mesh& m, const std::vector<Mesh::Vertex>& fragment,
                           const std::vector<Mesh::Face>& faces)
{
	const Mesh::VIndex offset = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.insert(m.vertices.end(), fragment.begin(), fragment.end());
	for (const Mesh::Face& f : faces)
		m.faces.emplace_back(f[0] + offset, f[1] + offset, f[2] + offset);
}

// An isolated triangle's three edges are boundary edges, so the Liepa fill of its
// 3-loop is the triangle reversed; the grid's 16-edge rim would get a coincident
// cap. Only the interior hole is a hole.
TEST(MeshHolesTest, CloseHolesLeavesIsolatedTriangleOpen)
{
	Mesh m = MakeGridWithInteriorHole(4, 4);
	AppendFragment(m, {Mesh::Vertex(10, 0, 0), Mesh::Vertex(11, 0, 0), Mesh::Vertex(10, 1, 0)}, {Mesh::Face(0, 1, 2)});
	ASSERT_EQ(CountBoundaryLoops(m), 3u);

	EXPECT_EQ(m.CloseHoles(30), 1u);
	EXPECT_EQ(CountBoundaryLoops(m), 2u);
	EXPECT_EQ(CountCoincidentFaces(m), 0u);
	EXPECT_TRUE(m.ValidateHalfMesh());
}

// A triangle sharing one vertex with the grid's rim is a non-manifold pinch; the
// half-edge build splits the vertex, which leaves the triangle an isolated 3-loop.
TEST(MeshHolesTest, CloseHolesLeavesPinchedTriangleOpen)
{
	Mesh m = MakeGridWithInteriorHole(4, 4);
	const Mesh::VIndex corner = 0; // (0, 0, 0), on the outer rim
	ASSERT_EQ(m.vertices[corner], Mesh::Vertex(0, 0, 0));
	const Mesh::VIndex a = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.emplace_back(0.f, -1.f, 0.f);
	m.vertices.emplace_back(-1.f, 0.f, 0.f);
	m.faces.emplace_back(corner, a + 1, a);

	EXPECT_EQ(m.CloseHoles(30), 1u);
	EXPECT_EQ(CountCoincidentFaces(m), 0u);
	EXPECT_TRUE(m.ValidateHalfMesh());
}

// A 2x2 flat patch: an 8-edge outline whose Liepa fill re-triangulates the patch
// on top of itself with different diagonals, which an index check would miss.
TEST(MeshHolesTest, CloseHolesLeavesFlatFragmentOpen)
{
	Mesh m;
	AppendFragment(m, {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(2, 0, 0), Mesh::Vertex(0, 1, 0), Mesh::Vertex(1, 1, 0), Mesh::Vertex(2, 1, 0), Mesh::Vertex(0, 2, 0), Mesh::Vertex(1, 2, 0), Mesh::Vertex(2, 2, 0)},
	               {Mesh::Face(0, 1, 4), Mesh::Face(0, 4, 3), Mesh::Face(1, 2, 5), Mesh::Face(1, 5, 4), Mesh::Face(3, 4, 7), Mesh::Face(3, 7, 6), Mesh::Face(4, 5, 8), Mesh::Face(4, 8, 7)});
	const size_t facesBefore = m.faces.size();

	EXPECT_EQ(m.CloseHoles(30), 0u);
	EXPECT_EQ(m.faces.size(), facesBefore);
}

// The other side of the rule: a closed surface missing one face has a 3-loop
// that spans a small share of what is left, so it is a hole and gets its face back.
TEST(MeshHolesTest, CloseHolesFillsSmallHoleInClosedSurface)
{
	Mesh m;
	m.vertices = {
	    Mesh::Vertex(0, 0, 0),
	    Mesh::Vertex(1, 0, 0),
	    Mesh::Vertex(0, 1, 0),
	    Mesh::Vertex(0, 0, 1),
	};
	m.faces = {
	    Mesh::Face(0, 1, 3),
	    Mesh::Face(0, 3, 2),
	    Mesh::Face(1, 2, 3),
	};
	ASSERT_EQ(CountBoundaryLoops(m), 1u);

	EXPECT_EQ(m.CloseHoles(30), 1u);
	EXPECT_EQ(CountBoundaryLoops(m), 0u);
	EXPECT_EQ(CountDuplicateFaces(m), 0u);
	EXPECT_TRUE(m.ValidateHalfMesh());
}

// A planar annulus of `segments` sides, outer radius 1: its inner loop spans
// inner^2 / (1 - inner^2) of the surface.
static Mesh MakeAnnulus(unsigned segments, float inner)
{
	Mesh m;
	for (unsigned i = 0; i < segments; ++i) {
		const float angle = 2.f * 3.14159265f * static_cast<float>(i) / static_cast<float>(segments);
		m.vertices.emplace_back(std::cos(angle), std::sin(angle), 0.f);
		m.vertices.emplace_back(inner * std::cos(angle), inner * std::sin(angle), 0.f);
	}
	for (unsigned i = 0; i < segments; ++i) {
		const Mesh::VIndex o0 = 2 * i, i0 = 2 * i + 1, o1 = 2 * ((i + 1) % segments), i1 = o1 + 1;
		m.faces.emplace_back(o0, o1, i1);
		m.faces.emplace_back(o0, i1, i0);
	}
	return m;
}

// A tetrahedron of apex height h missing its base, the side of the triangle under
// the apex: the base spans 0.82 of the rest at h = 0.2, 0.28 at h = 1.
static Mesh MakeOpenTetrahedron(float h)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(0, 1, 0), Mesh::Vertex(0.25f, 0.25f, h)};
	m.faces = {Mesh::Face(0, 1, 3), Mesh::Face(0, 3, 2), Mesh::Face(1, 2, 3)};
	return m;
}

// Both sides of the 3/4 area share, independent of where the surface lies and of
// its scale: a washer's inner hole is filled up to 0.65 of its outer radius, and
// the missing side of a shallow shell is taken for an outline (the documented
// trade-off).
TEST(MeshHolesTest, CloseHolesOutlineThreshold)
{
	const auto closes = [](Mesh m, float scale, const Mesh::Vertex& offset) {
		for (Mesh::Vertex& v : m.vertices)
			v = v * scale + offset;
		const unsigned closed = m.CloseHoles(30);
		EXPECT_TRUE(m.ValidateHalfMesh());
		return closed;
	};
	for (const auto& [scale, offset] : {std::pair<float, Mesh::Vertex>(1.f, Mesh::Vertex::Zero()), std::pair<float, Mesh::Vertex>(1000.f, Mesh::Vertex(1e4f, -2e4f, 3e4f))}) {
		EXPECT_EQ(closes(MakeAnnulus(16, 0.65f), scale, offset), 1u) << scale; // share 0.73
		EXPECT_EQ(closes(MakeAnnulus(16, 0.66f), scale, offset), 0u) << scale; // share 0.77
		EXPECT_EQ(closes(MakeOpenTetrahedron(1.f), scale, offset), 1u) << scale; // share 0.28
		EXPECT_EQ(closes(MakeOpenTetrahedron(0.2f), scale, offset), 0u) << scale; // share 0.82
	}
}

// RemoveVerticesAndFill judges the loops its removal opens by the same rule:
// taking a tetrahedron's apex leaves the base triangle outlined by its own loop,
// and a pole of a squat octahedron a near-flat pyramid (share 0.99), while a
// regular octahedron's pole opens a hole (share 0.58). Loops opened in one call
// are judged each against its own component.
TEST(MeshHolesTest, RemoveVerticesAndFillLeavesOutlinesOpen)
{
	const auto octahedron = [](float bottom) {
		Mesh m;
		m.vertices = {{0.f, 0.f, 1.f}, {0.f, 0.f, -bottom}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}};
		m.faces = {{0, 2, 3}, {0, 3, 4}, {0, 4, 5}, {0, 5, 2}, {1, 3, 2}, {1, 4, 3}, {1, 5, 4}, {1, 2, 5}};
		return m;
	};
	Mesh tetrahedron;
	tetrahedron.vertices = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
	tetrahedron.faces = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
	Mesh both = octahedron(1.f);
	AppendFragment(both, tetrahedron.vertices, tetrahedron.faces);

	struct Case
	{
		const char* name;
		Mesh mesh;
		std::vector<Mesh::VIndex> removes;
		unsigned filled;
		size_t faces;
	};
	const Case cases[] = {
	    {"tetrahedron apex", tetrahedron, {3}, 0u, 1u},
	    {"octahedron pole", octahedron(1.f), {0}, 1u, 6u},
	    {"squat octahedron pole", octahedron(0.1f), {0}, 0u, 4u},
	    {"both apexes in one call", both, {0, 9}, 1u, 7u},
	};
	for (const Case& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh m = c.mesh;
		EXPECT_EQ(m.RemoveVerticesAndFill(c.removes), c.filled);
		EXPECT_EQ(m.faces.size(), c.faces);
		EXPECT_EQ(CountCoincidentFaces(m), 0u);
		EXPECT_TRUE(m.ValidateHalfMesh());
	}
}

// ---------------------------------------------------------------------------
// 4b. Parallel fill determinism: closing many holes in one call runs the fills
// on a thread pool and harvests them in a fixed order, so two runs of the same
// input must produce byte-identical output (no unordered-container / thread
// scheduling leakage).
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, ParallelCloseHolesDeterministic)
{
	// Tile a 3x3 grid of holed patches so CloseHoles has many independent holes.
	Mesh tile = MakeGridWithInteriorHole(4, 4);
	Mesh m;
	for (int gx = 0; gx < 3; ++gx)
		for (int gy = 0; gy < 3; ++gy) {
			const Mesh::VIndex voff = static_cast<Mesh::VIndex>(m.vertices.size());
			for (const auto& v : tile.vertices)
				m.vertices.emplace_back(v + Mesh::Vertex(gx * 20.f, gy * 20.f, 0.f));
			for (const auto& f : tile.faces)
				m.faces.emplace_back(Mesh::Face(f[0] + voff, f[1] + voff, f[2] + voff));
		}

	Mesh a = m, b = m;
	const unsigned maxHoleEdges = SmallestHoleEdges(a);
	const unsigned ca = a.CloseHoles(maxHoleEdges);
	const unsigned cb = b.CloseHoles(maxHoleEdges);
	ASSERT_EQ(ca, cb);
	ASSERT_GE(ca, 2u) << "expected several holes filled";
	ASSERT_EQ(a.vertices.size(), b.vertices.size());
	ASSERT_EQ(a.faces.size(), b.faces.size());
	for (size_t i = 0; i < a.vertices.size(); ++i)
		EXPECT_TRUE(a.vertices[i] == b.vertices[i]) << "vertex " << i << " differs between runs";
	for (size_t i = 0; i < a.faces.size(); ++i)
		EXPECT_TRUE(a.faces[i] == b.faces[i]) << "face " << i << " differs between runs";
}

TEST(MeshHolesTest, PrebuiltCloseHolesPerformsZeroBuilds)
{
	Mesh mesh = MakeGridWithInteriorHole(8, 8);
	mesh.ListHalfEdges();
	std::vector<std::vector<Mesh::VIndex>> holes;
	mesh.halfMesh.EnumerateHoles(holes);
	unsigned smallest = 0;
	for (const auto& hole : holes)
		if (smallest == 0 || hole.size() < smallest)
			smallest = static_cast<unsigned>(hole.size());
	ASSERT_GT(smallest, 0u);

	HalfMesh::ResetBuildCount();
	EXPECT_EQ(mesh.CloseHoles(smallest), 1u);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

TEST(MeshHolesTest, CloseHolesAfterSimplifyKeepsMutatedHalfMesh)
{
	Mesh mesh = MakeGridWithInteriorHole(12, 12);
	mesh.ListHalfEdges();
	mesh.Simplify(0.85f);
	ASSERT_FALSE(mesh.halfMesh.Empty());
	std::vector<std::vector<Mesh::VIndex>> holes;
	mesh.halfMesh.EnumerateHoles(holes);
	unsigned smallest = 0;
	for (const auto& hole : holes)
		if (smallest == 0 || hole.size() < smallest)
			smallest = static_cast<unsigned>(hole.size());
	ASSERT_GT(smallest, 0u);

	HalfMesh::ResetBuildCount();
	EXPECT_GE(mesh.CloseHoles(smallest), 1u);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

// Deterministic irregular NON-planar hole: perturb a grid (fixed seed) in x,y,z
// and carve a hole around the central block of vertices, so both the hole
// boundary and its surrounding surface are non-planar (a saddle-like patch).
static Mesh MakeIrregularHole(int W, int H, unsigned seed, int block)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> d(-0.45f, 0.45f);
	std::uniform_real_distribution<float> dz(-1.2f, 1.2f);
	Mesh m;
	const int nx = W + 1, ny = H + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y < ny; ++y)
		for (int x = 0; x < nx; ++x)
			m.vertices.emplace_back(x + d(rng), y + d(rng), dz(rng));
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			m.faces.emplace_back(Mesh::Face(v00, v10, v11));
			m.faces.emplace_back(Mesh::Face(v00, v11, v01));
		}
	const int cx = W / 2, cy = H / 2;
	auto inBlock = [&](int v) {
		const int x = v % nx, y = v / nx;
		return x >= cx && x < cx + block && y >= cy && y < cy + block;
	};
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < m.faces.size(); ++f)
		if (inBlock(m.faces[f][0]) || inBlock(m.faces[f][1]) || inBlock(m.faces[f][2]))
			rm.push_back(f);
	m.RemoveFaces(rm);
	m.RemoveUnreferencedVertices();
	return m;
}

// Fill the smallest hole of m via the raw Liepa DP (HalfMesh::TriangulateHole,
// no refine/fairing) and return the summed area of the fill triangles.
static double FillDPArea(const Mesh& m)
{
	HalfMesh hm(m);
	std::vector<std::vector<HalfMesh::VIndex>> holes;
	hm.EnumerateHoles(holes);
	EXPECT_FALSE(holes.empty());
	if (holes.empty())
		return -1.0;
	size_t smallest = 0;
	for (size_t i = 1; i < holes.size(); ++i)
		if (holes[i].size() < holes[smallest].size())
			smallest = i;
	const HalfMesh::HIndex iHeStart = hm.HeTwin(hm.VHalfedge(holes[smallest][0]));
	const HalfMesh::FIndex before = hm.FSize();
	hm.TriangulateHole(iHeStart, m.vertices);
	std::vector<HalfMesh::Face> faces;
	hm.FFaces(faces);
	double area = 0.0;
	for (size_t f = before; f < faces.size(); ++f) {
		const auto& fc = faces[f];
		const Eigen::Vector3d a = m.vertices[fc[0]].cast<double>();
		const Eigen::Vector3d b = m.vertices[fc[1]].cast<double>();
		const Eigen::Vector3d c = m.vertices[fc[2]].cast<double>();
		area += 0.5 * (b - a).cross(c - a).norm();
	}
	return area;
}

// Independent oracle for LiepaMinimizesSummedAreaNotSquared. Reimplements the
// Klincsek min-weight hole-triangulation DP FROM SCRATCH (it does NOT call the
// production HalfMesh::TriangulateHole) with the SQUARED-area term |cross|^2 as
// the lexicographic tie-break after the max-dihedral angle — i.e. the metric the
// DP used before the Liepa summed-area fix. It returns the SUMMED REAL area of
// the triangulation that criterion selects on m's smallest hole. The DP mirrors
// the production weight structure exactly (same dihedral-angle term, same
// interior-edge guard, same boundary enumeration) so only the area metric
// differs; it runs in double for stability across build flags.
static double SquaredCriterionFillArea(const Mesh& m)
{
	HalfMesh hm(m);
	std::vector<std::vector<HalfMesh::VIndex>> holes;
	hm.EnumerateHoles(holes);
	EXPECT_FALSE(holes.empty());
	if (holes.empty())
		return -1.0;
	size_t smallest = 0;
	for (size_t i = 1; i < holes.size(); ++i)
		if (holes[i].size() < holes[smallest].size())
			smallest = i;
	// Enumerate the hole boundary in the SAME order production's TriangulateHole
	// does (so the DP triangulates the identical indexed polygon).
	const HalfMesh::HIndex iHeStart = hm.HeTwin(hm.VHalfedge(holes[smallest][0]));
	std::vector<HalfMesh::VIndex> hv;
	HalfMesh::HIndex iHe = iHeStart;
	do {
		hv.emplace_back(hm.HeVertex(iHe));
	} while ((iHe = hm.HeNext(iHe)) != iHeStart);
	const int n = static_cast<int>(hv.size());
	if (n < 3)
		return -1.0;

	const auto pos = [&](HalfMesh::VIndex v) -> Eigen::Vector3d {
		return m.vertices[v].cast<double>();
	};
	const auto normalOf = [&](HalfMesh::VIndex a, HalfMesh::VIndex b,
	                          HalfMesh::VIndex c) -> Eigen::Vector3d {
		return (pos(b) - pos(a)).cross(pos(c) - pos(a)).normalized();
	};
	// opposite vertex across the boundary edge at hole vertex i (production VOpposite)
	const auto vOpp = [&](int i) -> HalfMesh::VIndex {
		return hm.HeHeadVertex(hm.HeNext(hm.VHalfedge(hv[i])));
	};
	const auto eIsInterior = [&](HalfMesh::VIndex v0, HalfMesh::VIndex v1) -> bool {
		const HalfMesh::EIndex e = hm.EEdge(v0, v1);
		return e != math::NO_ID ? !hm.EIsBoundary(e) : false;
	};

	struct W
	{
		double angle = std::numeric_limits<double>::max();
		double area = std::numeric_limits<double>::max();
		W() = default;
		W(double a, double ar) :
		    angle(a), area(ar) {}
		W operator+(const W& r) const { return W(std::max(angle, r.angle), area + r.area); }
		bool operator<(const W& r) const
		{
			return angle < r.angle || (angle == r.angle && area < r.area);
		}
	};
	std::vector<std::vector<W>> weight(n, std::vector<W>(n));
	std::vector<std::vector<int>> index(n, std::vector<int>(n, -1));

	const auto computeWeight = [&](int i, int j, int k) -> W {
		const HalfMesh::VIndex a = hv[i], b = hv[j], c = hv[k];
		if (eIsInterior(a, b) || eIsInterior(b, c) || eIsInterior(c, a))
			return W(); // would duplicate an existing edge -> infinite weight
		const Eigen::Vector3d nScaled = (pos(b) - pos(a)).cross(pos(c) - pos(a));
		const Eigen::Vector3d nrm = nScaled.normalized();
		HalfMesh::VIndex d = (i + 1 == j) ? vOpp(j) : hv[index[i][j]];
		double angle = std::max(0.0, 1.0 - nrm.dot(normalOf(a, d, b)));
		d = (j + 1 == k) ? vOpp(k) : hv[index[j][k]];
		angle = std::max(angle, 1.0 - nrm.dot(normalOf(b, d, c)));
		if (i == 0 && k + 1 == n) {
			d = vOpp(0);
			angle = std::max(angle, 1.0 - nrm.dot(normalOf(c, d, a)));
		}
		return W(angle, nScaled.squaredNorm()); // SQUARED-area tie-break
	};

	for (int i = 0; i < n - 1; ++i) {
		weight[i][i + 1] = W(0.0, 0.0);
		index[i][i + 1] = -1;
	}
	for (int j = 2; j < n; ++j)
		for (int i = 0; i < n - j; ++i) {
			const int k = i + j;
			W wmin;
			int mmin = -1;
			for (int mm = i + 1; mm < k; ++mm) {
				const W w = weight[i][mm] + computeWeight(i, mm, k) + weight[mm][k];
				if (w < wmin) {
					wmin = w;
					mmin = mm;
				}
			}
			weight[i][k] = wmin;
			index[i][k] = mmin;
		}

	// Reconstruct the chosen triangulation and sum its REAL (0.5*|cross|) areas.
	double area = 0.0;
	std::vector<std::pair<int, int>> stack;
	stack.reserve(n * 2);
	stack.emplace_back(0, n - 1);
	while (!stack.empty()) {
		const std::pair<int, int> r = stack.back();
		stack.pop_back();
		if (r.second - r.first < 2)
			continue;
		const int split = index[r.first][r.second];
		if (split < 0)
			return -1.0; // no valid triangulation
		const Eigen::Vector3d A = pos(hv[r.first]);
		const Eigen::Vector3d B = pos(hv[split]);
		const Eigen::Vector3d C = pos(hv[r.second]);
		area += 0.5 * (B - A).cross(C - A).norm();
		stack.emplace_back(r.first, split);
		stack.emplace_back(split, r.second);
	}
	return area;
}

// Liepa 2003 minimizes SUMMED triangle area after the max-dihedral term. The DP
// stored |cross|^2 (= 4*area^2) as the tie-break, so it minimized the sum of
// SQUARED areas, which can pick a different (larger-surface) triangulation on
// non-planar holes. The test searches a fixed family of irregular saddles for a
// case where SquaredCriterionFillArea independently selects that different
// family. This stays comparative rather than pinning platform-sensitive area
// values or relying on one seed's floating-point tie-breaking.
TEST(MeshHolesTest, LiepaMinimizesSummedAreaNotSquared)
{
	// Some seeds pick the same triangulation under either tie-break because their
	// max-dihedral objective has one clear winner. Search a fixed, small family
	// of irregular saddles for a genuine tie-break case; this keeps the test
	// discriminating without depending on one platform's floating-point ties.
	bool foundDifference = false;
	for (unsigned seed = 1; seed <= 64; ++seed) {
		const Mesh m = MakeIrregularHole(8, 8, seed, /*block=*/2);
		const double fillArea = FillDPArea(m);
		const double squaredArea = SquaredCriterionFillArea(m);
		ASSERT_GT(fillArea, 0.0) << "hole was not filled (seed=" << seed << ")";
		ASSERT_GT(squaredArea, 0.0) << "squared-criterion oracle failed to triangulate (seed=" << seed << ")";
		if (squaredArea - fillArea > 0.01 * fillArea) {
			foundDifference = true;
			break;
		}
	}
	EXPECT_TRUE(foundDifference) << "summed-area and squared-area criteria selected no distinct triangulations";
}

// ---------------------------------------------------------------------------
// 5. Collinear-only hole: must be refused, not filled with zero-area garbage
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, CloseHolesRefusesCollinearOnlyHole)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0.f, 0.f, 0.f), Mesh::Vertex(1.f, 0.f, 0.f),
	              Mesh::Vertex(2.f, 0.f, 0.f), Mesh::Vertex(1.f, 1.f, 1.f)};
	m.faces = {Mesh::Face(1, 0, 3), Mesh::Face(2, 1, 3), Mesh::Face(0, 2, 3)};
	const unsigned closed = m.CloseHoles();
	EXPECT_EQ(closed, 0u) << "a hole with only a zero-area triangulation must stay open";
	EXPECT_EQ(m.faces.size(), 3u) << "no zero-area fill face may be appended";
}

// ---------------------------------------------------------------------------
// 5b. Tiny-scale hole: the degenerate-triangle guard must reject by SHAPE, not
// size. At mesh scale 1e-4 every candidate triangle's squared cross norm
// (~1e-16, length^4 units) sat below the old absolute 1e-12 threshold, so the
// DP refused perfectly healthy holes (safe failure: the hole stayed open).
// The scale-relative guard fills it.
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, CloseHolesFillsTinyScaleHole)
{
	const float s = 1e-4f;
	Mesh m;
	m.vertices = {
	    Mesh::Vertex(0, 0, 0),
	    Mesh::Vertex(s, 0, 0),
	    Mesh::Vertex(0, s, 0),
	    Mesh::Vertex(0, 0, s),
	};
	// tetrahedron with face (1,2,3) missing -> one triangular hole
	m.faces = {
	    Mesh::Face(0, 2, 1),
	    Mesh::Face(0, 1, 3),
	    Mesh::Face(0, 3, 2),
	};
	ASSERT_EQ(CountBoundaryLoops(m), 1u);
	const unsigned closed = m.CloseHoles();
	EXPECT_EQ(closed, 1u) << "healthy tiny-scale hole must fill";
	EXPECT_GT(m.faces.size(), 3u) << "the fill must append at least one face";
	EXPECT_EQ(CountBoundaryLoops(m), 0u) << "mesh must be watertight after fill";
	EXPECT_EQ(CountDegenerateFaces(m), 0u);
}

// ---------------------------------------------------------------------------
// 5c. HalfMesh::TriangulateHole (the raw DP oracle, no refine/fairing) repeated
// the HOLES-3 NaN-swallow: a zero-area candidate's normalized() NaN was
// discarded by std::max(0, NaN), so the degenerate triangle scored as perfect
// and won the DP -- appending a zero-area face for a collinear-only hole. It
// must refuse instead (and the reconstruction must tolerate the all-forbidden
// span rather than indexing holeVertices[NO_ID]).
// ---------------------------------------------------------------------------
TEST(MeshHolesTest, TriangulateHoleOracleRefusesCollinearOnlyHole)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0.f, 0.f, 0.f), Mesh::Vertex(1.f, 0.f, 0.f),
	              Mesh::Vertex(2.f, 0.f, 0.f), Mesh::Vertex(1.f, 1.f, 1.f)};
	m.faces = {Mesh::Face(1, 0, 3), Mesh::Face(2, 1, 3), Mesh::Face(0, 2, 3)};
	HalfMesh hm(m);
	std::vector<std::vector<HalfMesh::VIndex>> holes;
	hm.EnumerateHoles(holes);
	ASSERT_EQ(holes.size(), 1u);
	const HalfMesh::HIndex iHeStart = hm.HeTwin(hm.VHalfedge(holes[0][0]));
	const HalfMesh::FIndex facesBefore = hm.FSize();
	hm.TriangulateHole(iHeStart, m.vertices);
	EXPECT_EQ(hm.FSize(), facesBefore)
	    << "a hole with only a zero-area triangulation must stay open";
}

// ---------------------------------------------------------------------------
// Large-area hole with a fine boundary: patch refinement is budgeted
// ---------------------------------------------------------------------------
// Refine matches the patch density to the hole BOUNDARY's mean edge length;
// nothing ties that target to the patch's area. A hemisphere whose 800-vertex
// rim bounds the whole equatorial disk used to refine its ~798 Liepa triangles
// toward ~52,000 (the challenge fixture's 2,739-edge outer boundary went
// 2,737 -> 701,000+ and ground for >15 minutes in the O(T log T) refine
// passes). The budget floors the target edge length so the patch stays within
// max(16384, 8*nb) triangles; disk-like holes, which density-match to ~nb^2/5
// triangles, are untouched up to nb ~ 280.
TEST(MeshHolesTest, LargeHoleRefinementIsBudgeted)
{
	// Open hemisphere: latitude rings from the pole to the equator; the
	// equator rim (800 fine edges) is the single boundary loop. Interior
	// spacing is ~30x the rim edge length, mirroring a scan whose outer
	// boundary is far finer than its interior density.
	constexpr int S = 800; // rim segments
	constexpr int R = 6; // latitude rings pole->equator
	Mesh m;
	m.vertices.emplace_back(0.f, 0.f, 1.f); // pole
	for (int r = 1; r <= R; ++r) {
		const double phi = (M_PI / 2.0) * r / R; // 0 = pole .. pi/2 = equator
		for (int s = 0; s < S; ++s) {
			const double th = 2.0 * M_PI * s / S;
			m.vertices.emplace_back(static_cast<float>(std::sin(phi) * std::cos(th)),
			                        static_cast<float>(std::sin(phi) * std::sin(th)),
			                        static_cast<float>(std::cos(phi)));
		}
	}
	const auto ring = [&](int r, int s) -> Mesh::VIndex { // r >= 1
		return static_cast<Mesh::VIndex>(1 + (r - 1) * S + (s % S));
	};
	for (int s = 0; s < S; ++s) // pole fan
		m.faces.emplace_back(Mesh::Face(0, ring(1, s), ring(1, s + 1)));
	for (int r = 1; r < R; ++r)
		for (int s = 0; s < S; ++s) {
			m.faces.emplace_back(Mesh::Face(ring(r, s), ring(r + 1, s), ring(r + 1, s + 1)));
			m.faces.emplace_back(Mesh::Face(ring(r, s), ring(r + 1, s + 1), ring(r, s + 1)));
		}

	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	const unsigned closed = m.CloseHoles(SmallestHoleEdges(m), &holesFaces);
	ASSERT_EQ(closed, 1u);
	ASSERT_EQ(holesFaces.size(), 1u);
	EXPECT_LE(holesFaces[0].size(), 24000u)
	    << "patch refinement escaped the max(16384, 8*nb) triangle budget";

	// The filled mesh is a valid watertight manifold.
	m.ListHalfEdges();
	ASSERT_FALSE(m.halfMesh.Empty());
	std::vector<std::vector<HalfMesh::VIndex>> holes;
	m.halfMesh.EnumerateHoles(holes);
	EXPECT_TRUE(holes.empty());
}

// RemoveVerticesAndFill spans the holes its removal opens through the same fill
// as CloseHoles, but reaches it directly rather than through CloseHoles -- so the
// per-vertex normal drop has to live in the shared fill, or the appended interior
// vertices leave vertexNormals short of `vertices` and break the invariant.
TEST(MeshHolesTest, RemoveVerticesAndFillDropsVertexNormals)
{
	Mesh m = MakeGridWithInteriorHole(6, 6);
	ASSERT_GT(m.CloseHoles(30), 0u); // close the interior hole; the rim stays open
	m.vertexNormals.assign(m.vertices.size(), Mesh::Normal(0.f, 0.f, 1.f));

	// remove a vertex whose one-ring stays clear of the rim (a removal reaching
	// the rim widens it instead of opening a hole) and span what its removal opens
	std::vector<Mesh::VIndex> remove;
	for (Mesh::VIndex v = 0; v < m.vertices.size() && remove.empty(); ++v)
		if (m.vertices[v] == Mesh::Vertex(2, 2, 0))
			remove.push_back(v);
	ASSERT_FALSE(remove.empty());
	ASSERT_GT(m.RemoveVerticesAndFill(remove), 0u);

	EXPECT_TRUE(m.vertexNormals.empty());
	EXPECT_TRUE(m.ValidateInvariants());
}

// The fill appends interior vertices that no authored normal covers, so
// CloseHoles drops the array -- but only when it is actually going to fill
// something: a mesh with nothing to close keeps its normals.
TEST(MeshHolesTest, DropsVertexNormalsOnlyWhenFilling)
{
	Mesh holed = MakeGridWithInteriorHole();
	holed.vertexNormals.assign(holed.vertices.size(), Mesh::Normal(0.f, 0.f, 1.f));
	ASSERT_GT(holed.CloseHoles(30), 0u);
	EXPECT_TRUE(holed.vertexNormals.empty());
	EXPECT_TRUE(holed.ValidateInvariants());

	// same mesh, but the hole is larger than the cap: nothing is filled, so the
	// authored normals must still be there
	Mesh capped = MakeGridWithInteriorHole();
	capped.vertexNormals.assign(capped.vertices.size(), Mesh::Normal(0.f, 0.f, 1.f));
	const size_t numVertices = capped.vertices.size();
	EXPECT_EQ(capped.CloseHoles(3), 0u);
	ASSERT_EQ(capped.vertices.size(), numVertices);
	EXPECT_EQ(capped.vertexNormals.size(), numVertices);
	EXPECT_TRUE(capped.ValidateInvariants());
}

// Reproduces CloseHoles catapulting fill vertices when a hole's rim carries
// needle and zero-area triangles (e.g. raw marching-tetrahedra extractions).
TEST(MeshHolesTest, CloseHolesBoundedOnNeedleAndZeroAreaRim)
{
	Mesh needle;
	const int W = 10, H = 10, nx = W + 1;
	auto vid = [nx](int x, int y) { return y * nx + x; };
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			needle.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y),
			                             0.2f * static_cast<float>(x * x));
	for (int y = 0; y < H; ++y) {
		for (int x = 0; x < W; ++x) {
			const int v00 = vid(x, y), v10 = vid(x + 1, y);
			const int v01 = vid(x, y + 1), v11 = vid(x + 1, y + 1);
			needle.faces.emplace_back(v00, v10, v11);
			needle.faces.emplace_back(v00, v11, v01);
		}
	}
	// Carve a 3x3-vertex hole in the center so Refine inserts interior vertices
	// and Fairing() runs.
	auto inHole = [&](int v) {
		const int x = v % nx, y = v / nx;
		return x >= 4 && x <= 6 && y >= 4 && y <= 6;
	};
	std::vector<Mesh::FIndex> rm;
	for (Mesh::FIndex f = 0; f < needle.faces.size(); ++f) {
		const auto& fc = needle.faces[f];
		if (inHole(fc[0]) || inHole(fc[1]) || inHole(fc[2]))
			rm.push_back(f);
	}
	// Perturb (5, 2) (adjacent to mid-rim vertex (5, 3)) almost onto the segment
	// (4, 2)-(5, 3) so a rim-adjacent triangle in ringFaces is an extreme needle.
	needle.vertices[vid(5, 2)] =
	    0.5f * (needle.vertices[vid(4, 2)] + needle.vertices[vid(5, 3)]) + Mesh::Vertex(0.f, 1e-5f, 0.f);
	needle.RemoveFaces(rm);
	needle.RemoveUnreferencedVertices();

	const size_t vertsBefore = needle.vertices.size();
	const Eigen::AlignedBox<float, 3> boxBefore = needle.ComputeAABBox();
	std::vector<std::vector<Mesh::FIndex>> holesFaces;
	const unsigned closed = needle.CloseHoles(SmallestHoleEdges(needle), &holesFaces);
	ASSERT_EQ(closed, 1u);
	ASSERT_EQ(holesFaces.size(), 1u);
	ASSERT_GT(needle.vertices.size(), vertsBefore) << "Refine must add interior vertices so Fairing runs";

	const Eigen::AlignedBox<float, 3> expanded(
	    boxBefore.min() - Mesh::Vertex::Constant(0.5f),
	    boxBefore.max() + Mesh::Vertex::Constant(0.5f));
	for (Mesh::FIndex f : holesFaces[0]) {
		for (int k = 0; k < 3; ++k) {
			const Mesh::Vertex& v = needle.vertices[needle.faces[f][k]];
			EXPECT_TRUE(v.allFinite());
			EXPECT_TRUE(expanded.contains(v))
			    << "fill vertex escaped mesh bounds: " << v.transpose();
		}
	}
}

// Smoke: a 2x2-cell hole in a bumpy grid fills to a valid half-edge mesh while
// the grid's own outline stays open.
TEST(MeshHolesTest, CloseHolesSmallGridHoleStaysManifold)
{
	Mesh grid;
	const int N = 5;
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x)
			grid.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.1f * ((x + y) % 2));
	for (int y = 0; y < N - 1; ++y)
		for (int x = 0; x < N - 1; ++x) {
			if (x >= 1 && x <= 2 && y >= 1 && y <= 2)
				continue;
			const int v00 = y * N + x, v10 = v00 + 1, v01 = v00 + N, v11 = v01 + 1;
			grid.faces.emplace_back(v00, v10, v11);
			grid.faces.emplace_back(v00, v11, v01);
		}
	grid.RemoveUnreferencedVertices();
	EXPECT_EQ(grid.CloseHoles(20), 1u);
	EXPECT_TRUE(grid.ValidateHalfMesh());
}

// RemoveVerticesAndFill leaves a loop that outlines its own component open, as
// CloseHoles does: removing the top interior of a closed two-sided sheet leaves
// the bottom sheet, whose border spans its whole area. Filling it would just
// re-cap the sheet with a flat copy of itself.
TEST(MeshHolesTest, RemoveVerticesAndFillLeavesSheetOutlineOpen)
{
	const int N = 5; // N x N vertices per side; the sides share the border ring
	Mesh sheet;
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x)
			sheet.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.f);
	std::vector<int> top(N * N);
	std::vector<Mesh::VIndex> topInterior;
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x) {
			if (x == 0 || y == 0 || x == N - 1 || y == N - 1) {
				top[y * N + x] = y * N + x;
				continue;
			}
			top[y * N + x] = static_cast<int>(sheet.vertices.size());
			topInterior.push_back(static_cast<Mesh::VIndex>(sheet.vertices.size()));
			sheet.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.5f);
		}
	for (int y = 0; y + 1 < N; ++y)
		for (int x = 0; x + 1 < N; ++x) {
			const int a = y * N + x, b = a + 1, c = a + N, d = c + 1;
			sheet.faces.emplace_back(a, d, b); // bottom, facing -z
			sheet.faces.emplace_back(a, c, d);
			sheet.faces.emplace_back(top[a], top[b], top[c]); // top, facing +z; the other
			sheet.faces.emplace_back(top[b], top[d], top[c]); // diagonal, so no face repeats
		}
	ASSERT_TRUE(sheet.IsWatertight());
	EXPECT_EQ(sheet.RemoveVerticesAndFill(topInterior), 0u);
	EXPECT_FALSE(sheet.IsWatertight());
	EXPECT_TRUE(sheet.ValidateHalfMesh());
}

// Each refine flip sweep tests the edge a flip adds against its start-of-sweep
// edge table, which cannot see the edges earlier flips of the sweep added: two
// triangle-disjoint flips sharing both opposite corners both added the same
// edge, leaving it on four patch triangles, and the patch was rejected (the hole
// stayed open). Fixture: the faces around the rim of a 35-edge hole in a real
// scan (every one is needed to reproduce); the band's other border is 14 edges.
TEST(MeshHolesTest, HolePatchFlipsNeverAddAnEdgeTwice)
{
	// clang-format off: fixture tables, three vertices / eight faces per line
	static constexpr float P[][3] = {
	    {-95.2089767f, -17.7637081f, -42.0586853f}, {-95.2414246f, -17.7059803f, -42.1078491f}, {-94.9588928f, -17.7576809f, -41.9422226f},
	    {-95.8582764f, -17.264122f, -42.208313f}, {-95.8052826f, -17.4785805f, -42.2423973f}, {-96.2833862f, -17.3138695f, -42.5843964f},
	    {-97.644165f, -16.7008858f, -42.4971504f}, {-97.5613556f, -16.8190556f, -42.7766418f}, {-97.6506577f, -16.8105812f, -42.916687f},
	    {-97.3491135f, -17.2267189f, -43.5500908f}, {-97.3888092f, -17.2176971f, -43.5612869f}, {-97.3815079f, -17.1425438f, -43.5308304f},
	    {-97.5191269f, -16.8844604f, -43.0585175f}, {-95.2217102f, -17.6491508f, -42.105732f}, {-97.5171204f, -16.6631489f, -40.3585129f},
	    {-97.6869659f, -16.6644974f, -42.0967102f}, {-97.8083267f, -16.6195698f, -40.4496841f}, {-96.9903412f, -16.7822227f, -40.5183792f},
	    {-97.0183411f, -16.6958199f, -39.648716f}, {-95.7013931f, -17.3787537f, -42.0977173f}, {-95.4978867f, -17.4279137f, -42.0679321f},
	    {-95.712616f, -17.3991566f, -42.1088104f}, {-97.4274445f, -16.731451f, -40.701355f}, {-97.0567551f, -16.7761116f, -40.8067551f},
	    {-97.1515503f, -17.2162247f, -43.3546371f}, {-96.4431763f, -17.1766109f, -42.3091812f}, {-95.7739716f, -17.2353668f, -42.0833855f},
	    {-97.7759705f, -16.5466423f, -42.4946899f}, {-97.484024f, -17.0782661f, -43.4590759f}, {-97.4956894f, -17.1800156f, -43.6237793f},
	    {-97.6593246f, -17.1444607f, -43.7043152f}, {-96.602356f, -17.1854401f, -42.3738937f}, {-96.5857544f, -17.1632385f, -42.3597565f},
	    {-97.6534576f, -17.1173019f, -43.6359863f}, {-97.5875168f, -16.7008972f, -42.3964806f}, {-96.9952927f, -16.8695126f, -42.2123413f},
	    {-97.4760132f, -17.748148f, -44.4852486f}, {-97.6890106f, -16.5114899f, -42.2429848f}, {-95.3572083f, -17.531868f, -42.1459351f},
	    {-96.5861511f, -17.1582241f, -42.3429642f}, {-96.3395996f, -17.1280251f, -42.0880547f}, {-96.4664917f, -17.0337467f, -42.1248016f},
	    {-94.9688187f, -17.4938812f, -41.9871101f}, {-97.7476807f, -16.4243507f, -40.6087494f}, {-97.6863022f, -16.5110493f, -42.235878f},
	    {-96.1142426f, -16.3026047f, -41.397789f}, {-97.4954071f, -16.4865265f, -42.0349884f}, {-96.7534943f, -17.0691338f, -42.3462677f},
	    {-96.6577759f, -17.1881332f, -42.3977242f}, {-96.3247299f, -17.3000565f, -42.6397896f}, {-96.6510849f, -17.4349442f, -42.612606f},
	    {-96.9313354f, -17.4490471f, -42.9800034f}, {-95.6045227f, -17.2825451f, -42.0368156f},
	};
	static constexpr Mesh::VIndex F[][3] = {
	    {0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {8, 7, 12}, {13, 2, 1}, {14, 15, 16}, {17, 14, 18},
	    {19, 20, 21}, {15, 14, 22}, {3, 21, 4}, {14, 23, 22}, {24, 9, 11}, {25, 26, 3}, {8, 27, 6}, {28, 29, 30},
	    {23, 15, 22}, {17, 23, 14}, {31, 32, 25}, {28, 8, 12}, {28, 33, 8}, {21, 26, 19}, {21, 3, 26}, {34, 23, 35},
	    {34, 15, 23}, {36, 10, 9}, {15, 34, 37}, {20, 1, 38}, {20, 13, 1}, {29, 11, 10}, {29, 28, 11}, {27, 34, 6},
	    {27, 37, 34}, {39, 40, 32}, {39, 41, 40}, {42, 13, 20}, {42, 2, 13}, {35, 43, 44}, {35, 23, 43}, {40, 25, 32},
	    {45, 43, 23}, {46, 35, 44}, {46, 41, 35}, {47, 35, 41}, {39, 47, 41}, {38, 21, 20}, {30, 33, 28}, {5, 48, 31},
	    {5, 49, 48}, {50, 49, 5}, {50, 51, 49}, {49, 9, 24}, {49, 51, 9}, {25, 5, 31}, {25, 3, 5}, {19, 52, 20},
	    {19, 26, 52},
	};
	// clang-format on
	Mesh m;
	for (const auto& p : P)
		m.vertices.emplace_back(p[0], p[1], p[2]);
	for (const auto& f : F)
		m.faces.emplace_back(f[0], f[1], f[2]);
	ASSERT_EQ(CountBoundaryLoops(m), 2u);

	EXPECT_EQ(m.CloseHoles(35), 2u);
	EXPECT_TRUE(m.ValidateHalfMesh());
	EXPECT_TRUE(m.IsWatertight());
}

// A refine collapse must not join two rim vertices that the parent mesh already
// joins through its interior: that edge would sit on three faces and the patch
// would be rejected. Six holes of the challenge fixture (64 to 96 edges) stay
// open without that guard; every loop left open within the size cap outlines an
// isolated fragment of at most three faces, or is a slit of zero area.
TEST(MeshHolesTest, RealMeshHolesUpToCapAllClose)
{
	Mesh m;
	ASSERT_TRUE(m.Load(TestMeshPath())) << "could not load " << TestMeshPath();
	const unsigned maxEdges = 100;
	m.CloseHoles(maxEdges);
	EXPECT_TRUE(m.ValidateHalfMesh());

	std::vector<std::vector<Mesh::VIndex>> holes;
	m.halfMesh.EnumerateHoles(holes);
	std::vector<Mesh::FIndex> component;
	m.halfMesh.ConnectedComponents(component);
	std::map<Mesh::FIndex, unsigned> componentFaces;
	for (const Mesh::FIndex c : component)
		++componentFaces[c];
	unsigned numSlits = 0;
	for (const auto& hole : holes) {
		if (hole.size() > maxEdges)
			continue;
		Mesh::FIndex face = math::NO_ID;
		for (const Mesh::FIndex f : m.halfMesh.VAdjacentFaces(hole[0]))
			face = f;
		ASSERT_NE(face, math::NO_ID);
		// The implicit repair leaves the copies of a split vertex where the vertex
		// was, so a loop can pass twice through one point with only two edges in
		// between: a slit of zero area, which no face can fill. Three 4-edge loops
		// of the fixture are such slits.
		bool slit = false;
		for (size_t i = 0; i < hole.size() && !slit; ++i)
			slit = m.vertices[hole[i]] == m.vertices[hole[(i + 2) % hole.size()]];
		if (componentFaces[component[face]] <= 3u)
			continue;
		EXPECT_TRUE(slit) << "a " << hole.size() << "-edge hole stayed open";
		++numSlits;
	}
	EXPECT_EQ(numSlits, 3u);
}

// A flat W x H grid of unit cells (two +z triangles each) without the listed cells.
static Mesh MakeGridWithoutCells(int W, int H, const std::vector<std::pair<int, int>>& removed)
{
	Mesh m;
	for (int y = 0; y <= H; ++y)
		for (int x = 0; x <= W; ++x)
			m.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.f);
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			if (std::find(removed.begin(), removed.end(), std::make_pair(x, y)) != removed.end())
				continue;
			const Mesh::VIndex v00 = y * (W + 1) + x, v10 = v00 + 1, v01 = v00 + W + 1, v11 = v01 + 1;
			m.faces.emplace_back(v00, v10, v11);
			m.faces.emplace_back(v00, v11, v01);
		}
	return m;
}

// Two sheets, each a ring of eight triangles around a quad hole u-a-v-b, that
// share only u and v: the second is the first turned a quarter about the u-v
// axis. Lifting a and b makes u-v the cheaper diagonal of both holes, so on the
// shared indices both patches would add the edge u-v.
static Mesh MakeSheetsSharingTwoRimVertices()
{
	const std::array<Mesh::Vertex, 4> inner{Mesh::Vertex(-0.5f, 0, 0), Mesh::Vertex(0, -1, 0.3f), Mesh::Vertex(0.5f, 0, 0), Mesh::Vertex(0, 1, 0.3f)};
	Mesh m;
	m.vertices = {inner[0], inner[2]}; // u, v: shared by both sheets
	for (int sheet = 0; sheet < 2; ++sheet) {
		const auto place = [sheet](const Mesh::Vertex& p) { return sheet == 0 ? p : Mesh::Vertex(p.x(), -p.z(), p.y()); };
		std::array<Mesh::VIndex, 4> in, out;
		for (int k = 0; k < 4; ++k) {
			if (k % 2 == 0)
				in[k] = static_cast<Mesh::VIndex>(k / 2);
			else {
				in[k] = static_cast<Mesh::VIndex>(m.vertices.size());
				m.vertices.emplace_back(place(inner[k]));
			}
			out[k] = static_cast<Mesh::VIndex>(m.vertices.size());
			m.vertices.emplace_back(place((sheet == 0 ? 3.f : 2.5f) * inner[k]));
		}
		for (int k = 0; k < 4; ++k) {
			const int n = (k + 1) % 4;
			m.faces.emplace_back(in[k], out[k], out[n]);
			m.faces.emplace_back(in[k], out[n], in[n]);
		}
	}
	return m;
}

// Holes are filled in parallel, each patch checked only against its own loop and
// the parent mesh, then stitched one after another; that is complete only if no
// two patches can add the same edge. They cannot: the half-edge mesh is
// vertex-manifold (the build splits a vertex where boundary loops touch, and the
// native mutators keep it so), so every boundary vertex lies on exactly one loop
// and patches of distinct loops share no vertex. Loops touching on one surface
// thereby merge into a single loop through the split copies; loops on two sheets
// that share rim vertices part, and each patch then spans its own copy of u-v.
TEST(MeshHolesTest, HolePatchesOfTouchingLoopsShareNoEdge)
{
	struct Case
	{
		const char* name;
		Mesh mesh;
		std::vector<std::pair<int, int>> cut; // 5x5-grid cells removed through the live half-edge mesh
		unsigned holes;
		bool spanUV; // every patch joins (copies of) u and v
	};
	std::vector<Case> cases;
	cases.push_back({"cells touching at a corner", MakeGridWithoutCells(5, 5, {{1, 1}, {2, 2}}), {}, 1, false});
	cases.push_back({"chain of cells touching at corners", MakeGridWithoutCells(5, 5, {{1, 1}, {2, 2}, {3, 3}}), {}, 1, false});
	cases.push_back({"corner-touching cells cut natively", MakeGridWithoutCells(5, 5, {}), {{1, 1}, {2, 2}}, 1, false});
	cases.push_back({"sheets sharing two rim vertices", MakeSheetsSharingTwoRimVertices(), {}, 2, true});
	for (Case& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh& m = c.mesh;
		if (!c.cut.empty()) {
			m.ListHalfEdges();
			std::vector<Mesh::FIndex> cut;
			for (const auto& [x, y] : c.cut) {
				const Mesh::FIndex f = 2 * static_cast<Mesh::FIndex>(y * 5 + x);
				cut.insert(cut.end(), {f, f + 1});
			}
			m.RemoveFacesHalfEdge(cut);
			ASSERT_FALSE(m.halfMesh.Empty());
		}
		std::vector<std::vector<Mesh::FIndex>> patches;
		EXPECT_EQ(m.CloseHoles(12, &patches), c.holes);
		EXPECT_TRUE(m.ValidateHalfMesh());

		std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, int> edgeFaces;
		for (const Mesh::Face& f : m.faces)
			for (int k = 0; k < 3; ++k)
				++edgeFaces[std::minmax(f[k], f[(k + 1) % 3])];
		for (const auto& [edge, count] : edgeFaces)
			EXPECT_LE(count, 2) << "edge " << edge.first << "-" << edge.second;

		const auto near = [](const Mesh::Vertex& p, const Mesh::Vertex& q) { return (p - q).norm() < 0.01f; };
		std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, std::size_t> patchOf;
		for (std::size_t p = 0; p < patches.size(); ++p) {
			bool spansUV = false;
			for (const Mesh::FIndex f : patches[p])
				for (int k = 0; k < 3; ++k) {
					const Mesh::VIndex a = m.faces[f][k], b = m.faces[f][(k + 1) % 3];
					const auto [it, fresh] = patchOf.emplace(std::minmax(a, b), p);
					EXPECT_TRUE(fresh || it->second == p) << "patches " << it->second << " and " << p << " both add edge " << a << "-" << b;
					spansUV |= near(m.vertices[a], Mesh::Vertex(-0.5f, 0, 0)) && near(m.vertices[b], Mesh::Vertex(0.5f, 0, 0));
				}
			EXPECT_EQ(spansUV, c.spanUV) << "patch " << p;
		}
		EXPECT_EQ(CountCoincidentFaces(m), 0u);
		EXPECT_EQ(CountDegenerateFaces(m), 0u);
	}
}

// Number of vertices sharing their exact position with another one.
static unsigned CountCoincidentVertices(const Mesh& m)
{
	std::map<std::array<float, 3>, int> seen;
	for (const Mesh::Vertex& p : m.vertices)
		++seen[{p.x(), p.y(), p.z()}];
	unsigned dup = 0;
	for (const auto& kv : seen)
		dup += static_cast<unsigned>(kv.second - 1);
	return dup;
}

// The native removal splits a pinched vertex into coincident copies, so the holes
// meeting there merge into one loop passing twice through the same point. Bridging
// the copies would lay a triangle back to back on its mirror image; instead each
// lobe is filled on its own and the copies are welded back into one vertex.
TEST(MeshHolesTest, FilledPinchWeldsItsCopies)
{
	constexpr int W = 6;
	const auto cell = [](int x, int y) { return std::vector<Mesh::FIndex>{Mesh::FIndex(2 * (y * W + x)), Mesh::FIndex(2 * (y * W + x) + 1)}; };
	const auto cells = [&](std::initializer_list<std::pair<int, int>> xys) {
		std::vector<Mesh::FIndex> faces;
		for (const auto& [x, y] : xys)
			for (const Mesh::FIndex f : cell(x, y))
				faces.emplace_back(f);
		return faces;
	};
	const auto vertex = [](int x, int y) { return Mesh::VIndex(y * (W + 1) + x); };
	struct Case
	{
		const char* name;
		std::vector<Mesh::FIndex> cutFaces; // removed natively, then CloseHoles
		std::vector<Mesh::VIndex> removeVertices; // RemoveVerticesAndFill instead
	};
	const std::vector<Case> cases{
	    {"two cells touching at a corner", cells({{1, 1}, {2, 2}}), {}},
	    {"chain of three cells", cells({{1, 1}, {2, 2}, {3, 3}}), {}},
	    // every other face around (3,3): three wedges survive, three copies
	    {"three faces around one vertex", {cell(2, 2)[0], cell(3, 3)[0], cell(2, 3)[0]}, {}},
	    // the stars of (2,2) and (4,4) meet only at (3,3)
	    {"removed vertices with touching stars", {}, {vertex(2, 2), vertex(4, 4)}},
	};
	for (const Case& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh m = MakeGridWithoutCells(W, W, {});
		const std::size_t numVertices = m.vertices.size();
		m.ListHalfEdges();
		if (c.removeVertices.empty()) {
			std::vector<Mesh::FIndex> cut = c.cutFaces;
			m.RemoveFacesHalfEdge(cut);
			ASSERT_GT(CountCoincidentVertices(m), 0u); // the cut pinches
			const Mesh::FIndex facesBefore = static_cast<Mesh::FIndex>(m.faces.size());
			std::vector<std::vector<Mesh::FIndex>> patches;
			EXPECT_EQ(m.CloseHoles(30, &patches), 1u);
			// the welds drop needles from the patch's own append range, which stays whole
			std::vector<Mesh::FIndex> appended(m.faces.size() - facesBefore);
			std::iota(appended.begin(), appended.end(), facesBefore);
			ASSERT_EQ(patches.size(), 1u);
			EXPECT_EQ(patches[0], appended);
		} else {
			EXPECT_EQ(m.RemoveVerticesAndFill(c.removeVertices), 1u);
			EXPECT_EQ(m.vertices.size(), numVertices - c.removeVertices.size());
		}
		EXPECT_TRUE(m.ValidateHalfMesh());
		EXPECT_EQ(CountBoundaryLoops(m), 1u); // the outer rim only
		EXPECT_EQ(CountCoincidentVertices(m), 0u);
		EXPECT_EQ(CountCoincidentFaces(m), 0u);
		EXPECT_EQ(CountDegenerateFaces(m), 0u);
		for (const Mesh::Face& f : m.faces) {
			const Mesh::Normal n = (m.vertices[f[1]] - m.vertices[f[0]]).cross(m.vertices[f[2]] - m.vertices[f[0]]);
			EXPECT_GT(n.z(), 0.f) << "face " << f.transpose();
		}
	}
}

// Two pinch points on one loop, P0 -> Q0 -> a -> b -> Q1 -> c -> f -> P1 -> d -> e,
// with an ear fan (Q1, c, f, P1) whose edge P1-Q1 mirrors the boundary edge P0-Q0:
// each weld alone keeps disjoint one-rings, but welding Q makes it a third common
// neighbour of P0 and P1. The lobe holding P0 -> Q0 sees P1-Q1 through its aliases
// as an existing interior edge, so it cannot be triangulated and the loop stays
// open before any weld runs.
TEST(MeshHolesTest, PinchWithMirroredEdgeStaysOpen)
{
	Mesh m;
	m.vertices = {{0, 0, 0}, {2, 0, 0}, {3, 1, 0}, {3, -1, 0}, {2, 0, 0}, {1.5f, -1, 0}, {0.5f, -1, 0}, {0, 0, 0}, {-1, -1, 0}, {-1, 1, 0}, // hole loop
	              {-3, -3, 0},
	              {5, -3, 0},
	              {5, 3, 0},
	              {-3, 3, 0}}; // rim
	const std::vector<Mesh::VIndex> inner{0, 1, 2, 3, 4, 7, 8, 9}; // the loop without the ear's c, f
	for (std::size_t k = 0, j = 0; k < inner.size(); ++k) {
		const Mesh::VIndex o = Mesh::VIndex(10 + j % 4);
		m.faces.emplace_back(inner[(k + 1) % inner.size()], inner[k], o);
		if (k % 2 == 1) {
			++j;
			m.faces.emplace_back(inner[(k + 1) % inner.size()], o, Mesh::VIndex(10 + j % 4));
		}
	}
	m.faces.emplace_back(4, 7, 6); // the ear
	m.faces.emplace_back(4, 6, 5);
	m.ListHalfEdges();
	ASSERT_TRUE(m.ValidateHalfMesh());
	ASSERT_EQ(CountBoundaryLoops(m), 2u);
	EXPECT_EQ(m.CloseHoles(30), 0u); // the rim outlines the component
	EXPECT_TRUE(m.ValidateHalfMesh());
	EXPECT_EQ(CountBoundaryLoops(m), 2u);
}

// ---------------------------------------------------------------------------
// CloseHolesParams / CloseHolesResult
// ---------------------------------------------------------------------------
using Params = Mesh::CloseHolesParams;

// A 12 x 6 grid with three holes, told apart by every limit: A, one cell (4
// edges, perimeter 4, diameter 1.41); B, two by two cells (8, 8, 2.83); C, a
// slot of one by three cells (8, 8, 3.16). B leaves its centre vertex
// unreferenced, so the half-edge build repairs the mesh and renumbers the
// vertices behind it; masks still speak of the vertices as built here.
static Mesh MakeThreeHoles()
{
	return MakeGridWithoutCells(12, 6, {{1, 1}, {3, 1}, {4, 1}, {3, 2}, {4, 2}, {8, 1}, {8, 2}, {8, 3}});
}

// which of the holes A, B, C a fill closed, by the x of its rim
static std::string ClosedHoles(const Mesh& m, const Mesh::CloseHolesResult& result)
{
	std::string closed;
	for (const std::vector<Mesh::VIndex>& rim : result.rims) {
		float x = 0;
		for (const Mesh::VIndex v : rim)
			x += m.vertices[v].x();
		x /= static_cast<float>(rim.size());
		closed += x < 2.5f ? 'A' : x < 6.f ? 'B'
		                                   : 'C';
	}
	std::sort(closed.begin(), closed.end());
	return closed;
}

static std::string CloseThreeHoles(const Params& params)
{
	Mesh m = MakeThreeHoles();
	Mesh::CloseHolesResult result;
	const unsigned closed = m.CloseHoles(params, &result);
	EXPECT_EQ(closed, result.faces.size());
	EXPECT_EQ(closed, result.rims.size());
	EXPECT_TRUE(m.ValidateHalfMesh());
	return ClosedHoles(m, result);
}

TEST(MeshHolesTest, EachLimitAlone)
{
	EXPECT_EQ(CloseThreeHoles({}), "ABC"); // none set; the grid's rim is its outline
	EXPECT_EQ(CloseThreeHoles({.maxHoleEdges = 4}), "A");
	EXPECT_EQ(CloseThreeHoles({.maxHoleEdges = 8}), "ABC");
	EXPECT_EQ(CloseThreeHoles({.maxPerimeter = 7.9f}), "A");
	EXPECT_EQ(CloseThreeHoles({.maxPerimeter = 8.f}), "ABC"); // a limit met is not exceeded
	EXPECT_EQ(CloseThreeHoles({.maxDiameter = 3.f}), "AB");
	EXPECT_EQ(CloseThreeHoles({.maxDiameter = 1.f}), "");
}

// The diameter is that of the rim, not of its box: turning the mesh closes
// the same holes.
TEST(MeshHolesTest, TheDiameterLimitDoesNotDependOnTheOrientation)
{
	const Eigen::Vector3f axes[] = {{0, 0, 1}, {1, 1, 0}, {1, 2, 3}};
	for (const Eigen::Vector3f& axis : axes)
		for (const float angle : {0.f, 0.4f, 0.785398f, 2.f}) {
			SCOPED_TRACE(angle);
			const Eigen::Matrix3f turn = Eigen::AngleAxisf(angle, axis.normalized()).toRotationMatrix();
			// the diameters are 1.41, 2.83 and 3.16
			const std::pair<float, unsigned> limits[] = {{1.f, 0u}, {1.5f, 1u}, {2.9f, 2u}, {3.1f, 2u}, {3.2f, 3u}};
			for (const auto& [limit, expected] : limits) {
				Mesh m = MakeThreeHoles();
				for (Mesh::Vertex& vertex : m.vertices)
					vertex = turn * vertex;
				EXPECT_EQ(m.CloseHoles({.maxDiameter = limit}), expected) << limit;
				EXPECT_TRUE(m.ValidateHalfMesh());
			}
		}
}

TEST(MeshHolesTest, AnyExceededLimitKeepsAHoleOpen)
{
	EXPECT_EQ(CloseThreeHoles({.maxHoleEdges = 4, .maxPerimeter = 100.f, .maxDiameter = 100.f}), "A");
	EXPECT_EQ(CloseThreeHoles({.maxHoleEdges = 100, .maxPerimeter = 5.f, .maxDiameter = 100.f}), "A");
	EXPECT_EQ(CloseThreeHoles({.maxHoleEdges = 100, .maxPerimeter = 100.f, .maxDiameter = 3.f}), "AB");
}

TEST(MeshHolesTest, ExcludeAndOnlySelectLoops)
{
	const Mesh input = MakeThreeHoles();
	// vertex (x, y) of the grid is y * 13 + x
	const auto at = [](int x, int y) { return static_cast<std::size_t>(y * 13 + x); };
	std::vector<uint8_t> mask(input.vertices.size(), 0);
	mask[at(5, 3)] = 1; // one rim vertex of B, numbered after its dropped centre
	EXPECT_EQ(CloseThreeHoles({.exclude = mask}), "AC");

	mask.assign(mask.size(), 0);
	for (const std::size_t v : {at(8, 1), at(9, 1), at(8, 2), at(9, 2), at(8, 3), at(9, 3), at(8, 4), at(9, 4)})
		mask[v] = 1; // the whole rim of C
	EXPECT_EQ(CloseThreeHoles({.only = mask}), "C");
	EXPECT_EQ(CloseThreeHoles({.exclude = mask, .only = mask}), "");
	mask[at(9, 4)] = 0;
	EXPECT_EQ(CloseThreeHoles({.only = mask}), "");
}

TEST(MeshHolesTest, MasksFollowASplitVertex)
{
	// two cells touching at a corner: the build splits it, and the two holes
	// become one loop through both copies
	const Mesh grid = MakeGridWithoutCells(6, 6, {{1, 1}, {2, 2}});
	std::vector<uint8_t> mask(grid.vertices.size(), 0);
	mask[2 * 7 + 2] = 1;
	Mesh excluded = grid;
	EXPECT_EQ(excluded.CloseHoles(Params{.exclude = mask}), 0u);
	EXPECT_TRUE(excluded.ValidateHalfMesh());

	Mesh m = grid;
	Mesh::CloseHolesResult result;
	ASSERT_EQ(m.CloseHoles(Params{}, &result), 1u);
	EXPECT_TRUE(m.ValidateHalfMesh());
	// the copies are welded back, and the rim lists that point at both passes
	ASSERT_EQ(result.rims.size(), 1u);
	EXPECT_EQ(m.vertices.size(), grid.vertices.size());
	unsigned passes = 0;
	for (const Mesh::VIndex v : result.rims[0]) {
		ASSERT_LT(v, m.vertices.size());
		passes += m.vertices[v] == Mesh::Vertex(2, 2, 0);
	}
	EXPECT_EQ(passes, 2u);
}

TEST(MeshHolesTest, WrongSizedMaskIsRefused)
{
	Mesh m = MakeThreeHoles();
	const std::size_t numFaces = m.faces.size();
	const std::vector<uint8_t> mask(3, 0);
	Mesh::CloseHolesResult result;
	EXPECT_EQ(m.CloseHoles(Params{.exclude = mask}, &result), 0u);
	EXPECT_EQ(m.CloseHoles(Params{.only = mask}, &result), 0u);
	EXPECT_EQ(m.faces.size(), numFaces);
	EXPECT_TRUE(result.faces.empty() && result.rims.empty());
}

TEST(MeshHolesTest, FillModes)
{
	// a curved sheet with a 4 x 4 block of cells missing
	std::vector<std::pair<int, int>> block;
	for (int y = 2; y < 6; ++y)
		for (int x = 2; x < 6; ++x)
			block.emplace_back(x, y);
	Mesh sheet = MakeGridWithoutCells(8, 8, block);
	sheet.RemoveUnreferencedVertices();
	for (Mesh::Vertex& p : sheet.vertices)
		p.z() = 0.1f * p.x() * p.x();

	const auto fill = [&sheet](Params::Fill mode) {
		Mesh m = sheet;
		EXPECT_EQ(m.CloseHoles(Params{.fill = mode}), 1u);
		EXPECT_TRUE(m.ValidateHalfMesh());
		return m;
	};
	const Mesh triangulated = fill(Params::Fill::Triangulate);
	const Mesh refined = fill(Params::Fill::Refine);
	const Mesh faired = fill(Params::Fill::RefineAndFair);
	EXPECT_EQ(triangulated.vertices.size(), sheet.vertices.size());
	EXPECT_EQ(triangulated.faces.size(), sheet.faces.size() + 14); // a 16-gon
	EXPECT_GT(refined.vertices.size(), sheet.vertices.size());
	EXPECT_GT(refined.faces.size(), triangulated.faces.size());
	EXPECT_EQ(faired.faces.size(), refined.faces.size());
	EXPECT_NE(faired.vertices, refined.vertices);
}

TEST(MeshHolesTest, ResultListsTheAddedFacesAndRims)
{
	Mesh m = MakeThreeHoles();
	m.TrackOrigins();
	m.ListHalfEdges();
	const Mesh before = m;
	Mesh::CloseHolesResult result;
	ASSERT_EQ(m.CloseHoles(Params{}, &result), 3u);
	EXPECT_TRUE(m.ValidateHalfMesh());

	std::vector<char> listed(m.faces.size(), 0);
	for (std::size_t i = 0; i < result.faces.size(); ++i) {
		std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> directed;
		for (const Mesh::FIndex f : result.faces[i]) {
			ASSERT_GE(f, before.faces.size());
			ASSERT_LT(f, m.faces.size());
			EXPECT_EQ(listed[f]++, 0);
			EXPECT_EQ(m.faceOrigins[f], math::NO_ID);
			for (int k = 0; k < 3; ++k)
				directed.emplace(m.faces[f][k], m.faces[f][(k + 1) % 3]);
		}
		const std::vector<Mesh::VIndex>& rim = result.rims[i];
		for (std::size_t k = 0; k < rim.size(); ++k)
			EXPECT_TRUE(directed.contains({rim[k], rim[(k + 1) % rim.size()]})) << "hole " << i << " edge " << k;
		// every corner of the patch is on its rim or new
		for (const Mesh::FIndex f : result.faces[i])
			for (int k = 0; k < 3; ++k)
				EXPECT_TRUE(m.faces[f][k] >= before.vertices.size() || std::find(rim.begin(), rim.end(), m.faces[f][k]) != rim.end());
	}
	EXPECT_EQ(static_cast<std::size_t>(std::count(listed.begin(), listed.end(), 1)), m.faces.size() - before.faces.size());
}

TEST(MeshHolesTest, ThreadCountDoesNotChangeTheResult)
{
	Mesh one = MakeThreeHoles(), all = one;
	ASSERT_EQ(one.CloseHoles(Params{.threads = 1}), 3u);
	ASSERT_EQ(all.CloseHoles(Params{.threads = 0}), 3u);
	EXPECT_TRUE(one.ValidateHalfMesh());
	EXPECT_TRUE(all.ValidateHalfMesh());
	EXPECT_EQ(one.vertices, all.vertices);
	EXPECT_EQ(one.faces, all.faces);
}

TEST(MeshHolesTest, EdgeLimitOverloadMatchesTheParams)
{
	Mesh positional = MakeThreeHoles(), params = positional;
	std::vector<std::vector<Mesh::FIndex>> patches;
	Mesh::CloseHolesResult result;
	EXPECT_EQ(positional.CloseHoles(8, &patches), 3u);
	EXPECT_EQ(params.CloseHoles(Params{.maxHoleEdges = 8}, &result), 3u);
	EXPECT_EQ(positional.vertices, params.vertices);
	EXPECT_EQ(positional.faces, params.faces);
	EXPECT_EQ(patches, result.faces);
	// 0 edges is a no-op for the positional call, and no limit in the params
	Mesh none = MakeThreeHoles();
	EXPECT_EQ(none.CloseHoles(0u), 0u);
}

} // namespace
} // namespace halfmesh
