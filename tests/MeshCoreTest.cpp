/*
* MeshCoreTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Mesh core tests: construction, normals, area, AABB, adjacency, edit primitives.
// All meshes are built inline; no I/O used.
#include <gtest/gtest.h>

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>

#include "Corpus.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>
#include <set>

namespace halfmesh {
namespace {

// ---------------------------------------------------------------------------
// Helper: build a Mesh from a vertex list and face list.
// ---------------------------------------------------------------------------
static Mesh BuildMesh(std::vector<Mesh::Vertex> verts,
                      std::vector<std::array<uint32_t, 3>> tris)
{
	Mesh m;
	m.vertices = std::move(verts);
	for (auto& t : tris) {
		Mesh::Face f;
		f[0] = t[0];
		f[1] = t[1];
		f[2] = t[2];
		m.faces.push_back(f);
	}
	return m;
}

// ---------------------------------------------------------------------------
// ComputeFaceNormals — single triangle in the XY plane (z=0),
// CCW winding → normal should point +Z.
// Triangle: (0,0,0), (1,0,0), (0,1,0)
// edge01 = (1,0,0), edge02 = (0,1,0)
// cross = edge01 × edge02 = (0,0,1) → normalized = (0,0,1)
// ---------------------------------------------------------------------------
// Area-uniform surface sampling: the count follows area*density, every point
// lies on its face's plane inside the mesh bounds, a seed reproduces the set,
// and a textured mesh colors each point from its texture.
TEST(MeshCore, SamplePoints_AreaUniformAndSeeded)
{
	Mesh mesh;
	// a 4x2 rectangle as two triangles, and a 1x1 one far away (area 8 + 0.5)
	mesh.vertices = {{0, 0, 0}, {4, 0, 0}, {4, 2, 0}, {0, 2, 0}, {10, 0, 1}, {11, 0, 1}, {10, 1, 1}};
	mesh.faces = {{0, 1, 2}, {0, 2, 3}, {4, 5, 6}};
	std::vector<Mesh::Vertex> a, b, c;
	mesh.SamplePoints(100.0, 42, a);
	mesh.SamplePoints(100.0, 42, b);
	mesh.SamplePoints(100.0, 7, c);
	EXPECT_NEAR(static_cast<double>(a.size()), 850.0, 3.0); // floor per face plus at most one each
	ASSERT_EQ(a.size(), b.size());
	for (size_t i = 0; i < a.size(); ++i)
		EXPECT_EQ(a[i], b[i]);
	EXPECT_NE(a.front(), c.front());
	size_t onSmall = 0;
	for (const Mesh::Vertex& p : a) {
		if (p.z() == 1.f) {
			++onSmall;
			EXPECT_TRUE(p.x() >= 10.f && p.y() >= 0.f && (p.x() - 10.f) + p.y() <= 1.f + 1e-5f);
		} else {
			EXPECT_EQ(p.z(), 0.f);
			EXPECT_TRUE(p.x() >= 0.f && p.x() <= 4.f && p.y() >= 0.f && p.y() <= 2.f);
		}
	}
	EXPECT_NEAR(static_cast<double>(onSmall), 50.0, 2.0);
	// a uniform texture colors every point with its color
	Mesh::Image3u texture(8, 8);
	for (int r = 0; r < texture.rows; ++r)
		for (int c = 0; c < texture.cols; ++c)
			texture(r, c) = Pixel(30, 60, 90);
	mesh.texturesDiffuse.push_back(texture);
	mesh.faceTexcoords.assign(mesh.faces.size() * 3, Mesh::TexCoord(3.f, 3.f));
	std::vector<Pixel> colors;
	mesh.SamplePoints(10.0, 1, a, &colors);
	ASSERT_EQ(colors.size(), a.size());
	for (const Pixel& color : colors)
		EXPECT_EQ(color, Pixel(30, 60, 90));
}

TEST(MeshCore, ComputeFaceNormals_SingleTriangle)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	m.ComputeFaceNormals();
	ASSERT_EQ(m.faceNormals.size(), 1u);
	const auto& n = m.faceNormals[0];
	EXPECT_NEAR(n.x(), 0.f, 1e-6f);
	EXPECT_NEAR(n.y(), 0.f, 1e-6f);
	EXPECT_NEAR(n.z(), 1.f, 1e-6f);
}

// CW winding → normal points -Z.
TEST(MeshCore, ComputeFaceNormals_CWWinding)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 0.f, 0.f}},
	    {{0, 1, 2}});
	m.ComputeFaceNormals();
	ASSERT_EQ(m.faceNormals.size(), 1u);
	const auto& n = m.faceNormals[0];
	EXPECT_NEAR(n.x(), 0.f, 1e-6f);
	EXPECT_NEAR(n.y(), 0.f, 1e-6f);
	EXPECT_NEAR(n.z(), -1.f, 1e-6f);
}

// ---------------------------------------------------------------------------
// ComputeArea — right triangle with legs (1,1) → area 0.5.
// ---------------------------------------------------------------------------
TEST(MeshCore, ComputeArea_RightTriangle)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	const double area = m.ComputeArea();
	EXPECT_NEAR(area, 0.5, 1e-10);
}

// Unit square made of two right triangles → area 1.0.
// (0,0,0), (1,0,0), (1,1,0), (0,1,0)
// face0: 0,1,2 — area 0.5
// face1: 0,2,3 — area 0.5
TEST(MeshCore, ComputeArea_UnitSquare)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	const double area = m.ComputeArea();
	EXPECT_NEAR(area, 1.0, 1e-10);
}

// ComputeArea with indices — sum only face 0 of a two-face mesh → 0.5.
TEST(MeshCore, ComputeArea_WithIndices)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	const std::vector<Mesh::FIndex> idx = {0};
	EXPECT_NEAR(m.ComputeArea(idx), 0.5, 1e-10);
}

// ---------------------------------------------------------------------------
// ComputeAABBox — known point set.
// Vertices: (0,0,0), (3,0,0), (3,2,0), (0,2,1)
// Expected min=(0,0,0), max=(3,2,1)
// ---------------------------------------------------------------------------
TEST(MeshCore, ComputeAABBox)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {3.f, 0.f, 0.f}, {3.f, 2.f, 0.f}, {0.f, 2.f, 1.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	auto bbox = m.ComputeAABBox();
	EXPECT_NEAR(bbox.min().x(), 0.f, 1e-6f);
	EXPECT_NEAR(bbox.min().y(), 0.f, 1e-6f);
	EXPECT_NEAR(bbox.min().z(), 0.f, 1e-6f);
	EXPECT_NEAR(bbox.max().x(), 3.f, 1e-6f);
	EXPECT_NEAR(bbox.max().y(), 2.f, 1e-6f);
	EXPECT_NEAR(bbox.max().z(), 1.f, 1e-6f);
}

// ---------------------------------------------------------------------------
// ListVertexFaces — two-triangle quad sharing vertices 0,2.
// Mesh: vertices 0,1,2,3; face0=(0,1,2), face1=(0,2,3)
// vertex 0 → faces {0,1}, vertex 1 → faces {0},
// vertex 2 → faces {0,1}, vertex 3 → faces {1}
// ---------------------------------------------------------------------------
TEST(MeshCore, ListVertexFaces_TwoTriangles)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	ASSERT_EQ(m.vertexFaces.size(), 4u);
	EXPECT_EQ(m.vertexFaces[0], (Mesh::VertexFaces{0, 1}));
	EXPECT_EQ(m.vertexFaces[1], (Mesh::VertexFaces{0}));
	EXPECT_EQ(m.vertexFaces[2], (Mesh::VertexFaces{0, 1}));
	EXPECT_EQ(m.vertexFaces[3], (Mesh::VertexFaces{1}));
}

// ValidateVertexFaces returns true when vertexFaces is already correct.
TEST(MeshCore, ValidateVertexFaces)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	EXPECT_TRUE(m.ValidateVertexFaces());
}

// ---------------------------------------------------------------------------
// VAdjacentVertices — vertex 0 in two-triangle quad adjacent to {1,2,3}.
// ---------------------------------------------------------------------------
TEST(MeshCore, VAdjacentVertices)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	auto adj = m.VAdjacentVertices(0);
	std::sort(adj.begin(), adj.end());
	const std::vector<Mesh::VIndex> expected = {1, 2, 3};
	EXPECT_EQ(adj, expected);
}

// Vertex 1 in the two-triangle quad is only adjacent to {0,2}.
TEST(MeshCore, VAdjacentVertices_Boundary)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	auto adj = m.VAdjacentVertices(1);
	std::sort(adj.begin(), adj.end());
	const std::vector<Mesh::VIndex> expected = {0, 2};
	EXPECT_EQ(adj, expected);
}

// ---------------------------------------------------------------------------
// FVertexIdx — locate a vertex index within a face.
// ---------------------------------------------------------------------------
TEST(MeshCore, FVertexIdx)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	EXPECT_EQ(m.FVertexIdx(0, 0), 0u);
	EXPECT_EQ(m.FVertexIdx(0, 1), 1u);
	EXPECT_EQ(m.FVertexIdx(0, 2), 2u);
	EXPECT_EQ(m.FVertexIdx(0, 99), math::NO_ID);
}

// ---------------------------------------------------------------------------
// FSameVertices — two faces with the same vertex set (different winding).
// ---------------------------------------------------------------------------
TEST(MeshCore, FSameVertices)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 1}} // same vertices, reverse winding
	);
	EXPECT_TRUE(m.FSameVertices(0, 1));
	EXPECT_TRUE(m.FSameVertices(1, 0));
}

// ---------------------------------------------------------------------------
// FEdgeOrientation — CCW face (0,1,2): edge 0→1 is forward, edge 0→2 backward.
// ---------------------------------------------------------------------------
TEST(MeshCore, FEdgeOrientation)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	// forward: (i0+1)%3 == iV1
	EXPECT_TRUE(m.FEdgeOrientation(0, 0, 1)); // 0→1: forward
	EXPECT_FALSE(m.FEdgeOrientation(0, 0, 2)); // 0→2: backward (2 is at (i0+2)%3)
}

// ---------------------------------------------------------------------------
// FEdgeAdjacentFace — two triangles sharing edge (0,2):
// face0=(0,1,2), face1=(0,2,3).
// Edge 0→2 in face0 (backward) should be adjacent to face1 (forward 0→2).
// ---------------------------------------------------------------------------
TEST(MeshCore, FEdgeAdjacentFace)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	// Edge shared between face0 and face1 is (0,2).
	// In face0: 0 is at slot 0, 2 is at slot 2 → backward (FEdgeOrientation=false).
	// In face1: 0 is at slot 0, 2 is at slot 1 → forward (FEdgeOrientation=true).
	// They have opposite orientation → valid manifold edge.
	const Mesh::FIndex adj = m.FEdgeAdjacentFace(0, 0, 2);
	EXPECT_EQ(adj, 1u);
	// Reverse query: adjacent to face1 over edge (0,2) is face0.
	const Mesh::FIndex adj2 = m.FEdgeAdjacentFace(1, 0, 2);
	EXPECT_EQ(adj2, 0u);
	// Non-shared edge (0,1) in face0 has no adjacent face.
	const Mesh::FIndex noAdj = m.FEdgeAdjacentFace(0, 0, 1);
	EXPECT_EQ(noAdj, math::NO_ID);
}

// ---------------------------------------------------------------------------
// ListHalfEdges — builds halfMesh; spot-check vHalfedges populated.
// ---------------------------------------------------------------------------
TEST(MeshCore, ListHalfEdges_PopulatesHalfMesh)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	EXPECT_TRUE(m.halfMesh.Empty());
	m.ListHalfEdges();
	EXPECT_FALSE(m.halfMesh.Empty());
	// 4 vertices → 4 entries in vHalfedges
	EXPECT_EQ(m.halfMesh.vHalfedges.size(), 4u);
	// 2 faces → 2 entries in fHalfedges
	EXPECT_EQ(m.halfMesh.fHalfedges.size(), 2u);
	// Calling again should be a no-op (already built)
	const auto oldSize = m.halfMesh.vHalfedges.size();
	m.ListHalfEdges();
	EXPECT_EQ(m.halfMesh.vHalfedges.size(), oldSize);
}

// Adjacency via HalfMesh after ListHalfEdges: face 0 adjacent to face 1 over shared edge.
TEST(MeshCore, ListHalfEdges_FAdjacentFaces)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListHalfEdges();
	// FAdjacentFaces(0) should include face 1 (they share edge 0-2)
	std::vector<Mesh::FIndex> adjFaces;
	for (Mesh::FIndex f : m.halfMesh.FAdjacentFaces(0))
		adjFaces.push_back(f);
	const bool hasFace1 = std::find(adjFaces.begin(), adjFaces.end(), 1u) != adjFaces.end();
	EXPECT_TRUE(hasFace1);
}

TEST(MeshCore, HalfEdgeGateRequiresExplicitInvalidationAfterDirectFaceEdit)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListHalfEdges();
	m.faces = {Mesh::Face(0, 1, 3), Mesh::Face(1, 2, 3)};
	m.ListHalfEdges();
	std::vector<Mesh::Face> harvested;
	m.halfMesh.FFaces(harvested);
	EXPECT_EQ(harvested[0][2], 2u) << "a live half-edge is trusted until explicitly invalidated";

	m.InvalidateHalfMesh();
	m.ListHalfEdges();
	harvested.clear();
	m.halfMesh.FFaces(harvested);
	ASSERT_EQ(harvested.size(), m.faces.size());
	for (size_t i = 0; i < harvested.size(); ++i)
		for (int j = 0; j < 3; ++j)
			EXPECT_EQ(harvested[i][j], m.faces[i][j]);
}

TEST(MeshCore, RepresentationStateRoundTrip)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	const std::vector<Mesh::Face> originalFaces = m.faces;
	EXPECT_TRUE(m.halfMesh.Empty());
	m.ListHalfEdges();
	EXPECT_TRUE(m.ValidateInvariants());
	m.InvalidateFaces();
	EXPECT_TRUE(m.faces.empty());
	EXPECT_FALSE(m.halfMesh.Empty());
	EXPECT_TRUE(m.ValidateInvariants());
	m.SyncFaces();
	m.SyncFaces();
	ASSERT_EQ(m.faces.size(), originalFaces.size()) << "SyncFaces must not append twice";
	for (size_t i = 0; i < originalFaces.size(); ++i)
		for (int j = 0; j < 3; ++j)
			EXPECT_EQ(m.faces[i][j], originalFaces[i][j]);
}

TEST(MeshCore, RepresentationInvariantAndHalfMeshValidation)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListHalfEdges();
	EXPECT_TRUE(m.ValidateInvariants());
	EXPECT_TRUE(m.ValidateHalfMesh());
	m.vertices.emplace_back(2.f, 2.f, 0.f);
	EXPECT_FALSE(m.ValidateInvariants());
	m.vertices.pop_back();
	EXPECT_TRUE(m.ValidateInvariants());
}

// vertexColors is parallel to `vertices`: empty, or the same length. This is
// what makes the ASSERT(ValidateInvariants()) already sprinkled through the
// mutators catch a colour/vertex desync at the point it happens, rather than
// as an out-of-bounds read somewhere downstream.
TEST(MeshCore, RepresentationInvariantCoversVertexColors)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	EXPECT_TRUE(m.ValidateInvariants()) << "an empty colors array is always valid";

	m.vertexColors.assign(m.vertices.size(), Mesh::Pixel(1, 2, 3));
	EXPECT_TRUE(m.ValidateInvariants());

	m.vertexColors.pop_back(); // short: the desync a growing mutator would leave
	EXPECT_FALSE(m.ValidateInvariants());

	m.vertexColors.emplace_back(1, 2, 3);
	m.vertexColors.emplace_back(1, 2, 3); // long
	EXPECT_FALSE(m.ValidateInvariants());

	m.vertexColors.pop_back();
	EXPECT_TRUE(m.ValidateInvariants());
}

TEST(MeshCore, HalfEdgePipelineBuildsAndHarvestsOnce)
{
	Mesh mesh = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	HalfMesh::ResetBuildCount();
	HalfMesh::ResetFFacesCount();

	mesh.BeginHalfEdgePipeline();
	EXPECT_EQ(HalfMesh::BuildCount(), 1u);
	EXPECT_EQ(HalfMesh::FFacesCount(), 0u);
	EXPECT_TRUE(mesh.faces.empty());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_EQ(HalfMesh::FFacesCount(), 0u);

	mesh.EndHalfEdgePipeline();
	EXPECT_EQ(HalfMesh::BuildCount(), 1u);
	EXPECT_EQ(HalfMesh::FFacesCount(), 1u);
	EXPECT_EQ(mesh.faces.size(), 1u);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_EQ(HalfMesh::FFacesCount(), 1u);
}

// Public half-edge mutators harvest on exit, but must route it through
// SyncFacesOnPublicExit() so an enclosing pipeline scope keeps its "one harvest
// at End" budget. RemoveFacesHalfEdge called SyncFaces() outright, forcing a
// snapshot mid-pipeline.
TEST(MeshCore, RemoveFacesHalfEdgeDefersHarvestInsidePipeline)
{
	Mesh mesh = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 1.f, 0.f}},
	    {{0, 1, 2}, {2, 1, 3}});
	mesh.BeginHalfEdgePipeline();
	HalfMesh::ResetFFacesCount();

	std::vector<Mesh::FIndex> removes = {0};
	mesh.RemoveFacesHalfEdge(removes);
	EXPECT_EQ(HalfMesh::FFacesCount(), 0u) << "no harvest may happen inside the scope";
	EXPECT_TRUE(mesh.faces.empty());

	mesh.EndHalfEdgePipeline();
	EXPECT_EQ(HalfMesh::FFacesCount(), 1u);
	EXPECT_EQ(mesh.faces.size(), 1u);
}

// Outside a pipeline the same call is a public exit: it must leave faces synced
// whether or not anything was actually removed.
TEST(MeshCore, RemoveFacesHalfEdgeSyncsFacesEvenWhenNothingRemoved)
{
	Mesh mesh = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 1.f, 0.f}},
	    {{0, 1, 2}, {2, 1, 3}});
	mesh.ListHalfEdges();
	mesh.InvalidateFaces(); // half-edge-only entry
	ASSERT_TRUE(mesh.faces.empty());

	std::vector<Mesh::FIndex> noRemoves;
	mesh.RemoveFacesHalfEdge(noRemoves);

	EXPECT_EQ(mesh.faces.size(), 2u) << "a public exit always leaves a face snapshot";
	EXPECT_TRUE(mesh.ValidateInvariants());
}

// ComputeMeanEdgeLength is a utility, so it has to tolerate a mesh with no
// connectivity: ListHalfEdges() asserts when vertices are present without
// faces, so the empty-edge guard belongs ahead of it, not after.
TEST(MeshCore, ComputeMeanEdgeLengthOnMeshWithoutFacesReturnsZero)
{
	Mesh mesh;
	mesh.vertices = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}};
	ASSERT_TRUE(mesh.faces.empty());
	ASSERT_TRUE(mesh.halfMesh.Empty());

	EXPECT_EQ(mesh.ComputeMeanEdgeLength(), 0.f);

	Mesh empty;
	EXPECT_EQ(empty.ComputeMeanEdgeLength(), 0.f);
}

// Building a scratch HalfMesh from a half-edge-only Mesh must harvest into its
// own snapshot, not materialize the source's derived `faces` array behind the
// caller's back (the source is taken by const reference).
TEST(MeshCore, BuildFromHalfEdgeOnlyMeshLeavesSourceFacesEmpty)
{
	Mesh mesh = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 1.f, 0.f}},
	    {{0, 1, 2}, {2, 1, 3}});
	mesh.BeginHalfEdgePipeline();
	ASSERT_TRUE(mesh.faces.empty());

	const Mesh& source = mesh;
	HalfMesh scratch;
	EXPECT_TRUE(scratch.Build(source));
	EXPECT_TRUE(mesh.faces.empty());
	EXPECT_EQ(scratch.FSize(), mesh.halfMesh.FSize());
	EXPECT_EQ(scratch.VSize(), mesh.halfMesh.VSize());
	EXPECT_EQ(scratch.ESize(), mesh.halfMesh.ESize());

	mesh.EndHalfEdgePipeline();
	EXPECT_EQ(mesh.faces.size(), 2u);
}

TEST(MeshCore, InvalidateFacesDropsAttributesAndWarnsOnce)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	m.ListHalfEdges();
	m.faceNormals.emplace_back(0.f, 0.f, 1.f);
	m.faceTexcoords.resize(3);
	m.faceTexblobs.emplace_back(0);
	m.texturesDiffuse.emplace_back(1, 1);
	m.ListVertexFaces();
	testing::internal::CaptureStderr();
	m.InvalidateFaces();
	const std::string firstWarning = testing::internal::GetCapturedStderr();
	EXPECT_NE(firstWarning.find("texture attributes dropped: processing methods expect untextured meshes"), std::string::npos);
	EXPECT_TRUE(m.faces.empty());
	EXPECT_TRUE(m.faceNormals.empty());
	EXPECT_TRUE(m.faceTexcoords.empty());
	EXPECT_TRUE(m.faceTexblobs.empty());
	EXPECT_TRUE(m.texturesDiffuse.empty());
	EXPECT_TRUE(m.vertexFaces.empty());

	// faceNormals/vertexFaces are derived caches, not authored data: dropping
	// them is routine and must never raise the texture-policy warning
	m.faceNormals.emplace_back(0.f, 0.f, 1.f);
	m.ListVertexFaces();
	testing::internal::CaptureStderr();
	m.InvalidateFaces();
	EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());

	// and the texture warning itself is one-time
	m.faceTexcoords.resize(3);
	testing::internal::CaptureStderr();
	m.InvalidateFaces();
	EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
}

// ---------------------------------------------------------------------------
// RemoveFaces — remove face 0 from a two-face mesh; expect 1 face left.
// updateLists=false → vertexFaces cleared.
// ---------------------------------------------------------------------------
TEST(MeshCore, RemoveFaces_Simple)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	std::vector<Mesh::FIndex> removes = {0};
	m.RemoveFaces(removes, /*updateLists=*/false);
	EXPECT_EQ(m.faces.size(), 1u);
	EXPECT_EQ(m.vertices.size(), 4u); // vertices untouched
}

// RemoveFaces with updateLists=true: vertexFaces kept consistent.
TEST(MeshCore, RemoveFaces_UpdateLists)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	std::vector<Mesh::FIndex> removes = {0};
	m.RemoveFaces(removes, /*updateLists=*/true);
	ASSERT_EQ(m.faces.size(), 1u);
	ASSERT_EQ(m.vertexFaces.size(), 4u);
	// vertex 1 was only in face 0; it must now have empty face list
	EXPECT_TRUE(m.vertexFaces[1].empty());
}

// Build an N x N quad grid (2*N*N triangles, consistent CCW winding).
static Mesh BuildGrid(int N)
{
	Mesh m;
	for (int y = 0; y <= N; ++y)
		for (int x = 0; x <= N; ++x)
			m.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.f);
	const auto vid = [N](int x, int y) { return static_cast<Mesh::VIndex>(y * (N + 1) + x); };
	for (int y = 0; y < N; ++y)
		for (int x = 0; x < N; ++x) {
			Mesh::Face f0, f1;
			f0[0] = vid(x, y);
			f0[1] = vid(x + 1, y);
			f0[2] = vid(x + 1, y + 1);
			f1[0] = vid(x, y);
			f1[1] = vid(x + 1, y + 1);
			f1[2] = vid(x, y + 1);
			m.faces.push_back(f0);
			m.faces.push_back(f1);
		}
	return m;
}

// RemoveFaces incremental path (small removal fraction, updateLists=true): the
// O(d) pop-tail + lower_bound reinsertion must keep vertexFaces byte-identical
// to a fresh ListVertexFaces() rebuild (ValidateVertexFaces recomputes+compares).
TEST(MeshCore, RemoveFaces_UpdateListsIncrementalConsistent)
{
	Mesh m = BuildGrid(6); // 72 faces
	m.ListVertexFaces();
	ASSERT_GT(m.faces.size(), 20u);
	std::vector<Mesh::FIndex> removes = {3, 17}; // small fraction -> incremental path
	m.RemoveFaces(removes, /*updateLists=*/true);
	EXPECT_EQ(m.faces.size(), 70u);
	EXPECT_TRUE(m.ValidateVertexFaces())
	    << "incremental vertex_faces diverged from a fresh ListVertexFaces()";
}

// RemoveFaces bulk-rebuild path (large removal fraction): compact then one
// ListVertexFaces() rebuild; result must be consistent as well.
TEST(MeshCore, RemoveFaces_UpdateListsBulkRebuildConsistent)
{
	Mesh m = BuildGrid(6); // 72 faces
	m.ListVertexFaces();
	std::vector<Mesh::FIndex> removes;
	for (Mesh::FIndex i = 0; i < 40; ++i) // >10% -> bulk rebuild path
		removes.push_back(i);
	m.RemoveFaces(removes, /*updateLists=*/true);
	EXPECT_EQ(m.faces.size(), 32u);
	EXPECT_TRUE(m.ValidateVertexFaces());
}

// ---------------------------------------------------------------------------
// RemoveUnreferencedVertices — after removing face 0 (which referenced vertex 1
// exclusively), vertex 1 is unreferenced and should be removed.
// ---------------------------------------------------------------------------
TEST(MeshCore, RemoveUnreferencedVertices)
{
	// vertex 4 is isolated (not referenced by any face)
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}, {9.f, 9.f, 9.f}}, // vertex 4: unreferenced
	    {{0, 1, 2}, {0, 2, 3}});
	m.ListVertexFaces();
	const Mesh::VIndex removed = m.RemoveUnreferencedVertices();
	EXPECT_EQ(removed, 1u); // one vertex removed
	EXPECT_EQ(m.vertices.size(), 4u); // 5-1=4 vertices remain
	// all face vertices must still be in range [0,4)
	for (const auto& face : m.faces)
		for (int i = 0; i < 3; ++i)
			EXPECT_LT(face[i], static_cast<Mesh::VIndex>(m.vertices.size()));
}

// RemoveUnreferencedVertices must keep vertexColors in lockstep with the
// swap-compaction (sibling RemoveVertices/RemoveFaces already do): pre-fix the
// colors array was left untouched -- wrong size AND stale entries -- silently
// desynchronizing color from vertex on any colored mesh. Vertex i is tagged
// x==i and color r==i so any mismatch
// is visible.
TEST(MeshCore, RemoveUnreferencedVerticesRemapsVertexColors)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {2.f, 0.f, 0.f}, {3.f, 0.f, 0.f}, {4.f, 0.f, 0.f}},
	    {{1, 2, 3}, {2, 3, 4}}); // vertex 0 is unreferenced
	for (uint8_t i = 0; i < 5; ++i)
		m.vertexColors.emplace_back(i, i, i);
	m.ListVertexFaces();
	EXPECT_EQ(m.RemoveUnreferencedVertices(), 1u);
	ASSERT_EQ(m.vertexColors.size(), m.vertices.size());
	// vertex 4 was swapped into slot 0; its color must follow
	for (size_t i = 0; i < m.vertices.size(); ++i)
		EXPECT_EQ(static_cast<float>(m.vertexColors[i].x()), m.vertices[i].x())
		    << "color/vertex desync at slot " << i;
}

TEST(MeshCore, RemoveUnreferencedVerticesHalfEdgeMatchesArraysWithoutBuild)
{
	Mesh arrays = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {3.f, 0.f, 0.f}, {4.f, 0.f, 0.f}},
	    {{0, 1, 2}});
	for (uint8_t i = 0; i < 5; ++i)
		arrays.vertexColors.emplace_back(i, i, i);
	Mesh native = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	for (uint8_t i = 0; i < 3; ++i)
		native.vertexColors.emplace_back(i, i, i);
	native.ListHalfEdges();
	for (uint8_t i = 3; i < 5; ++i) {
		native.vertices.emplace_back(static_cast<float>(i), 0.f, 0.f);
		native.vertexColors.emplace_back(i, i, i);
		native.halfMesh.vHalfedges.emplace_back(math::NO_ID);
	}

	EXPECT_EQ(arrays.RemoveUnreferencedVerticesArrays(), 2u);
	HalfMesh::ResetBuildCount();
	EXPECT_EQ(native.RemoveUnreferencedVertices(), 2u);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_EQ(native.vertices, arrays.vertices);
	EXPECT_EQ(native.faces, arrays.faces);
	EXPECT_EQ(native.vertexColors, arrays.vertexColors);
	EXPECT_TRUE(native.ValidateHalfMesh());
}

// RemoveVertices' documented contract is "remove specified vertices along with
// all faces referencing them"; the old default (updateLists=false) silently
// skipped the face removal, leaving faces pointing at whatever vertex was
// swapped into the freed slot. The
// default must honor the doc; the fast path stays available as an explicit
// opt-out.
TEST(MeshCore, RemoveVerticesDefaultRemovesReferencingFaces)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}, {0, 2, 3}}); // vertex 1 is referenced only by face 0
	m.ListVertexFaces();
	std::vector<Mesh::VIndex> removes = {1};
	m.RemoveVertices(removes); // default args -- must remove referencing faces
	EXPECT_EQ(m.vertices.size(), 3u);
	ASSERT_EQ(m.faces.size(), 1u) << "the face referencing removed vertex 1 must be gone";
	for (int i = 0; i < 3; ++i)
		EXPECT_LT(m.faces[0][i], static_cast<Mesh::VIndex>(m.vertices.size()));
}

// Mesh::ECollapse swap-pops the removed vertex's position slot but left
// vertexColors untouched -- wrong size AND a stale entry at the swapped slot
// on any colored mesh. Colors are tagged so the color channel == x + 3*y of the paired
// position; the pairing must survive the collapse regardless of which
// endpoint ERemove removes or which slot the tail vertex is swapped into.
TEST(MeshCore, ECollapseRemapsVertexColors)
{
	// 3x3 vertex grid (positions (x,y,0), id = y*3+x), 8 triangles.
	std::vector<Mesh::Vertex> verts;
	for (int y = 0; y < 3; ++y)
		for (int x = 0; x < 3; ++x)
			verts.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.f);
	std::vector<std::array<uint32_t, 3>> tris;
	for (uint32_t y = 0; y < 2; ++y)
		for (uint32_t x = 0; x < 2; ++x) {
			const uint32_t v00 = y * 3 + x, v10 = v00 + 1, v01 = v00 + 3, v11 = v01 + 1;
			tris.push_back({v00, v10, v11});
			tris.push_back({v00, v11, v01});
		}
	Mesh m = BuildMesh(std::move(verts), std::move(tris));
	for (uint8_t i = 0; i < 9; ++i)
		m.vertexColors.emplace_back(i, i, i);
	m.ListHalfEdges();
	ASSERT_FALSE(m.halfMesh.Empty());
	const Mesh::EIndex iE = m.halfMesh.EEdge(4, 5); // centre vertex to its right neighbour
	ASSERT_NE(iE, math::NO_ID);
	m.ECollapse(iE);
	ASSERT_EQ(m.vertexColors.size(), m.vertices.size());
	for (size_t s = 0; s < m.vertices.size(); ++s) {
		const int expect = static_cast<int>(m.vertices[s].x() + 3.f * m.vertices[s].y() + 0.5f);
		EXPECT_EQ(static_cast<int>(m.vertexColors[s].x()), expect)
		    << "color/vertex desync at slot " << s;
	}
}

// ---------------------------------------------------------------------------
// ComputeVertexNormals — single triangle; all 3 vertex normals equal face normal.
// ---------------------------------------------------------------------------
TEST(MeshCore, ComputeVertexNormals)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	const auto vnormals = m.ComputeVertexNormals();
	ASSERT_EQ(vnormals.size(), 3u);
	for (const auto& vn : vnormals) {
		EXPECT_NEAR(vn.x(), 0.f, 1e-6f);
		EXPECT_NEAR(vn.y(), 0.f, 1e-6f);
		EXPECT_NEAR(vn.z(), 1.f, 1e-6f);
	}
}

// ---------------------------------------------------------------------------
// ComputeVertexNormals — angle-weighted (Thurmer-Wuthrich) normals are
// tessellation-independent.  A corner vertex shared by three mutually-
// perpendicular faces (normals +X,+Y,+Z, each subtending a 90 deg corner) has
// ground-truth normal (1,1,1)/sqrt(3).  Subdividing ONE of the three faces into
// K coplanar slivers must NOT move the vertex normal: the sub-triangles' corner
// angles still sum to 90 deg.  Uniform averaging of unit face normals instead
// counts the subdivided face K times and skews badly toward its axis.
// ---------------------------------------------------------------------------
TEST(MeshCore, ComputeVertexNormals_AngleWeightedTessellationIndependent)
{
	static constexpr int K = 12; // slivers subdividing the +Z face over a 90 deg fan

	Mesh m;
	// vertex 0 is the shared corner V at the origin
	m.vertices.emplace_back(0.f, 0.f, 0.f);
	// arc points p_0..p_K in the XY plane (z=0): a 90 deg fan from +X to +Y,
	// all sub-triangles (V, p_i, p_{i+1}) share the +Z face normal.
	const Mesh::VIndex arc0 = static_cast<Mesh::VIndex>(m.vertices.size());
	for (int i = 0; i <= K; ++i) {
		const float t = static_cast<float>(i) * (static_cast<float>(M_PI) / 2.f) / static_cast<float>(K);
		m.vertices.emplace_back(std::cos(t), std::sin(t), 0.f);
	}
	// face 1 (YZ plane, +X normal): V, (0,1,0), (0,0,1)
	const Mesh::VIndex c = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.emplace_back(0.f, 1.f, 0.f);
	const Mesh::VIndex d = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.emplace_back(0.f, 0.f, 1.f);
	// face 2 (ZX plane, +Y normal): V, (0,0,1), (1,0,0)
	const Mesh::VIndex e = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.emplace_back(0.f, 0.f, 1.f);
	const Mesh::VIndex f = static_cast<Mesh::VIndex>(m.vertices.size());
	m.vertices.emplace_back(1.f, 0.f, 0.f);

	Mesh::Face face;
	for (int i = 0; i < K; ++i) {
		face[0] = 0;
		face[1] = arc0 + static_cast<Mesh::VIndex>(i);
		face[2] = arc0 + static_cast<Mesh::VIndex>(i) + 1;
		m.faces.push_back(face);
	}
	face[0] = 0;
	face[1] = c;
	face[2] = d;
	m.faces.push_back(face);
	face[0] = 0;
	face[1] = e;
	face[2] = f;
	m.faces.push_back(face);

	const std::vector<Mesh::Normal> vnormals = m.ComputeVertexNormals();
	ASSERT_EQ(vnormals.size(), m.vertices.size());
	const Mesh::Normal truth = Mesh::Normal(1.f, 1.f, 1.f).normalized();
	const Mesh::Normal n = vnormals[0].normalized();
	const float cosErr = std::clamp(n.dot(truth), -1.f, 1.f);
	const float errDeg = std::acos(cosErr) * 180.f / static_cast<float>(M_PI);
	// Angle weighting keeps V's normal on the true diagonal (~0 deg error);
	// the old uniform averaging skews ~48 deg toward +Z with K=12.
	EXPECT_LT(errDeg, 1.0f)
	    << "vertex normal should be tessellation-independent; angular error "
	    << errDeg << " deg";
}

// ---------------------------------------------------------------------------
// ReleaseOptional — clears all optional data.
// ---------------------------------------------------------------------------
TEST(MeshCore, ReleaseOptional)
{
	Mesh m = BuildMesh(
	    {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}},
	    {{0, 1, 2}});
	m.ComputeFaceNormals();
	m.ListVertexFaces();
	ASSERT_FALSE(m.faceNormals.empty());
	ASSERT_FALSE(m.vertexFaces.empty());
	m.ReleaseOptional();
	EXPECT_TRUE(m.faceNormals.empty());
	EXPECT_TRUE(m.vertexFaces.empty());
	EXPECT_TRUE(m.vertexColors.empty());
	EXPECT_TRUE(m.faceTexcoords.empty());
	EXPECT_TRUE(m.faceTexblobs.empty());
	EXPECT_TRUE(m.texturesDiffuse.empty());
}

// Public array surgery must invalidate the half-edge so the exact validity gate
// never trusts stale connectivity.
TEST(MeshCore, HalfEdgesRebuiltAfterRemoveFaces)
{
	Mesh mesh;
	mesh.vertices.push_back(Mesh::Vertex(0, 0, 0));
	mesh.vertices.push_back(Mesh::Vertex(1, 0, 0));
	mesh.vertices.push_back(Mesh::Vertex(0, 1, 0));
	mesh.vertices.push_back(Mesh::Vertex(0, 0, 1));
	// closed tetrahedron: every directed edge once, its reverse once
	Mesh::Face f0, f1, f2, f3;
	f0[0] = 0;
	f0[1] = 1;
	f0[2] = 2;
	f1[0] = 1;
	f1[1] = 0;
	f1[2] = 3;
	f2[0] = 2;
	f2[1] = 1;
	f2[2] = 3;
	f3[0] = 0;
	f3[1] = 2;
	f3[2] = 3;
	mesh.faces.push_back(f0);
	mesh.faces.push_back(f1);
	mesh.faces.push_back(f2);
	mesh.faces.push_back(f3);
	mesh.ListHalfEdges();
	ASSERT_EQ(mesh.halfMesh.FSize(), 4u);
	std::vector<Mesh::FIndex> removes{3}; // all 4 vertices stay referenced
	mesh.RemoveFaces(removes);
	ASSERT_EQ(mesh.faces.size(), 3u);
	mesh.ListHalfEdges();
	EXPECT_EQ(mesh.halfMesh.FSize(), mesh.faces.size());
	// the motivating consumer must now be safe to call as-is
	mesh.ComputeSmoothFaceNormals();
	ASSERT_EQ(mesh.faceNormals.size(), mesh.faces.size());
	for (const Mesh::Normal& n : mesh.faceNormals)
		EXPECT_TRUE(n.allFinite());
}

// An exactly-collinear (zero-area) face used to produce a NaN face normal
// (normalized zero cross product), which ComputeVertexNormals then silently
// accumulated into every touching vertex normal (2026-08 review). Degenerate
// faces must yield a zero normal and finite vertex normals.
TEST(MeshCore, DegenerateFaceNormalsStayFinite)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(2, 0, 0),
	              Mesh::Vertex(0, 1, 0)};
	m.faces = {Mesh::Face(0, 1, 2), // exactly collinear: zero-area
	           Mesh::Face(1, 0, 3)}; // valid
	m.ComputeFaceNormals();
	ASSERT_EQ(m.faceNormals.size(), 2u);
	EXPECT_EQ(m.faceNormals[0], Mesh::Normal(Mesh::Normal::Zero()));
	EXPECT_TRUE(m.faceNormals[1].allFinite());
	EXPECT_NEAR(m.faceNormals[1].norm(), 1.f, 1e-6f);
	for (const Mesh::Normal& n : m.ComputeVertexNormals())
		EXPECT_TRUE(n.allFinite());
}

// ComputeSmoothFaceNormals: a face with no admissible neighbor (isolated, or
// all neighbors beyond maxAngle) left the neighbor average at zero, whose
// normalization injected NaN into the blend. It must keep its own normal.
TEST(MeshCore, SmoothFaceNormalsIsolatedFaceStaysFinite)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(0, 1, 0)};
	m.faces = {Mesh::Face(0, 1, 2)};
	m.ComputeSmoothFaceNormals();
	ASSERT_EQ(m.faceNormals.size(), 1u);
	EXPECT_TRUE(m.faceNormals[0].allFinite());
	EXPECT_NEAR(m.faceNormals[0].norm(), 1.f, 1e-6f);
}

// Removing every face leaves the vertices (unreferenced vertices are legal): such
// a mesh is not empty, and asking must not trip the representation assert.
TEST(MeshCore, EmptyWithVerticesButNoFaces)
{
	Mesh m;
	m.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(0, 1, 0)};
	m.faces = {Mesh::Face(0, 1, 2)};
	std::vector<Mesh::FIndex> remove = {0};
	m.RemoveFaces(remove);
	ASSERT_TRUE(m.faces.empty());
	EXPECT_EQ(m.vertices.size(), 3u);
	EXPECT_FALSE(m.Empty());
	EXPECT_TRUE(Mesh().Empty());
}

// ---------------------------------------------------------------------------
// IsWatertight / ComputeVolume / Join / SubMesh
// ---------------------------------------------------------------------------

Mesh Translated(Mesh m, const Mesh::Vertex& offset)
{
	for (Mesh::Vertex& v : m.vertices)
		v += offset;
	return m;
}

TEST(MeshCore, IsWatertight_ClosedOpenAndDefects)
{
	namespace corpus = hmtest::corpus;
	for (const Mesh& closed : {corpus::CubeMesh(), corpus::IcosahedronMesh(), corpus::TorusMesh(), corpus::UVSphere(), corpus::TetrahedronMesh()}) {
		EXPECT_TRUE(closed.IsWatertight());
		// the half-edge arm agrees
		Mesh built = closed;
		built.ListHalfEdges();
		ASSERT_FALSE(built.halfMesh.Empty());
		EXPECT_TRUE(built.IsWatertight());
	}
	for (const Mesh& open : {corpus::GridPlane(), corpus::OpenCylinder(), corpus::Cone()}) {
		EXPECT_FALSE(open.IsWatertight());
		Mesh built = open;
		built.ListHalfEdges();
		EXPECT_FALSE(built.IsWatertight());
	}
	EXPECT_FALSE(Mesh().IsWatertight());
	// one face wound the other way: its three edges run the same way twice
	Mesh flipped = corpus::CubeMesh();
	std::swap(flipped.faces[3][1], flipped.faces[3][2]);
	EXPECT_FALSE(flipped.IsWatertight());
	// a duplicated face puts three faces on its edges
	Mesh duplicated = corpus::CubeMesh();
	duplicated.faces.push_back(duplicated.faces[0]);
	EXPECT_FALSE(duplicated.IsWatertight());
	// a face repeating a vertex
	Mesh degenerate = corpus::CubeMesh();
	degenerate.faces.push_back(Mesh::Face(0, 0, 1));
	EXPECT_FALSE(degenerate.IsWatertight());
	// two closed shells sharing a vertex still bound a volume, and an
	// unreferenced vertex does not open anything
	Mesh pinched = corpus::CubeMesh();
	const Mesh other = Translated(corpus::CubeMesh(), Mesh::Vertex(1, 1, 1));
	const auto offset = static_cast<Mesh::VIndex>(pinched.vertices.size());
	pinched.vertices.insert(pinched.vertices.end(), other.vertices.begin() + 1, other.vertices.end());
	for (const Mesh::Face& face : other.faces) {
		Mesh::Face shifted;
		for (int k = 0; k < 3; ++k)
			shifted[k] = face[k] == 0 ? 6u : face[k] - 1 + offset; // other's vertex 0 is pinched's vertex 6, (1,1,1)
		pinched.faces.push_back(shifted);
	}
	pinched.vertices.push_back(Mesh::Vertex(9, 9, 9));
	EXPECT_TRUE(pinched.IsWatertight());
	// a large mesh runs the parallel bucket check
	const Mesh large = corpus::LargeMesh(200000);
	ASSERT_GE(large.faces.size(), size_t(1) << 16);
	EXPECT_TRUE(large.IsWatertight());
	Mesh largeOpen = large;
	largeOpen.faces.pop_back();
	EXPECT_FALSE(largeOpen.IsWatertight());
}

TEST(MeshCore, ComputeVolume_ExactFarFromTheOrigin)
{
	namespace corpus = hmtest::corpus;
	const Mesh cube = corpus::CubeMesh(2.f);
	EXPECT_DOUBLE_EQ(cube.ComputeVolume(), 8.0);
	// inside out is negative
	Mesh inverted = cube;
	for (Mesh::Face& face : inverted.faces)
		std::swap(face[1], face[2]);
	EXPECT_DOUBLE_EQ(inverted.ComputeVolume(), -8.0);
	// geo-referenced coordinates: the tetrahedra spanned with the origin cancel
	// terms of ~1e18 down to 8; spanned with the box center they stay exact
	EXPECT_DOUBLE_EQ(Translated(cube, Mesh::Vertex(4e6f, -2e6f, 5e5f)).ComputeVolume(), 8.0);
	const Eigen::Vector3d offset(4123456.25, -2345678.5, 512345.75); // exact in float
	const Mesh far = Translated(corpus::UVSphere(16, 24), offset.cast<float>());
	double reference = 0, naive = 0;
	for (const Mesh::Face& face : far.faces) {
		Eigen::Vector3d p[3];
		for (int k = 0; k < 3; ++k)
			p[k] = far.vertices[face[k]].cast<double>();
		reference += (p[0] - offset).dot((p[1] - offset).cross(p[2] - offset)) / 6; // exact differences
		naive += p[0].dot(p[1].cross(p[2])) / 6;
	}
	EXPECT_NEAR(far.ComputeVolume(), reference, std::abs(reference) * 1e-14);
	EXPECT_GT(std::abs(naive - reference), std::abs(reference) * 1e-11); // ~1e-9: what the reference point is for
	// many blocks: the plane split adds up to the closed volume, on both sides
	const Mesh large = corpus::LargeMesh(300000);
	const Mesh::Plane plane(Eigen::Vector3d(0.3, -0.5, 0.8).normalized(), 0.1);
	const Mesh::PlaneVolume split = large.ComputeVolume(plane);
	EXPECT_NEAR(split.above + split.below, large.ComputeVolume(), 1e-9);
	EXPECT_GT(split.above, 0);
	EXPECT_GT(split.below, 0);
	EXPECT_EQ(large.ComputeVolume(), large.ComputeVolume());
	EXPECT_EQ(Mesh().ComputeVolume(), 0.0);
}

TEST(MeshCore, ComputeVolume_AgainstAPlane)
{
	namespace corpus = hmtest::corpus;
	// a closed surface: each side holds its own part, whatever the plane
	const Mesh cube = corpus::CubeMesh(2.f);
	const Mesh::PlaneVolume cut = cube.ComputeVolume(Mesh::Plane(Eigen::Vector3d::UnitZ(), -0.5));
	EXPECT_NEAR(cut.above, 6.0, 1e-12);
	EXPECT_NEAR(cut.below, 2.0, 1e-12);
	const Mesh::PlaneVolume tilted = cube.ComputeVolume(Mesh::Plane(Eigen::Vector3d(1, 2, 3).normalized(), -1.7));
	EXPECT_NEAR(tilted.above + tilted.below, 8.0, 1e-12);
	// a terrain z = 1 + x over the unit square, faces up, linear per face so the
	// split is exact: over z = 0 it holds 1.5; against z = 1.25 the fill is
	// 0.75^2/2 and the cut, below the plane and counted negative, 0.25^2/2
	Mesh terrain = corpus::GridPlane(8);
	for (Mesh::Vertex& v : terrain.vertices) {
		v.x() /= 8;
		v.y() /= 8;
		v.z() = 1 + v.x();
	}
	const Mesh::PlaneVolume ground = terrain.ComputeVolume(Mesh::Plane(Eigen::Vector3d::UnitZ(), 0));
	EXPECT_NEAR(ground.above, 1.5, 1e-12);
	EXPECT_EQ(ground.below, 0.0);
	const Mesh::PlaneVolume level = terrain.ComputeVolume(Mesh::Plane(Eigen::Vector3d::UnitZ(), -1.25));
	EXPECT_NEAR(level.above, 0.28125, 1e-12);
	EXPECT_NEAR(level.below, -0.03125, 1e-12);
	// the same terrain far from the origin
	const Mesh far = Translated(terrain, Mesh::Vertex(5e5f, 4e6f, 0));
	const Mesh::PlaneVolume farLevel = far.ComputeVolume(Mesh::Plane(Eigen::Vector3d::UnitZ(), -1.25));
	EXPECT_NEAR(farLevel.above, 0.28125, 1e-9);
	EXPECT_NEAR(farLevel.below, -0.03125, 1e-9);
}

TEST(MeshCore, Join_AttributesTexturesAndHalfEdges)
{
	namespace corpus = hmtest::corpus;
	Mesh a = corpus::CubeMesh();
	Mesh b = Translated(corpus::CubeMesh(), Mesh::Vertex(3, 0, 0));
	a.vertexColors.assign(a.vertices.size(), Pixel(1, 2, 3));
	b.vertexColors.assign(b.vertices.size(), Pixel(4, 5, 6));
	a.vertexNormals.assign(a.vertices.size(), Mesh::Normal::UnitZ()); // only one side: dropped
	const auto texture = [](int size, uint8_t value) {
		Mesh::Image3u image(size, size);
		image.setTo(cv::Scalar::all(value));
		return image;
	};
	a.texturesDiffuse = {texture(4, 10)};
	a.faceTexcoords.assign(a.faces.size() * 3, Mesh::TexCoord(1, 1));
	b.texturesDiffuse = {texture(8, 20), texture(2, 30)};
	b.faceTexcoords.assign(b.faces.size() * 3, Mesh::TexCoord(2, 2));
	b.faceTexblobs.assign(b.faces.size(), 1);
	b.faceTexblobs[0] = 0;
	a.ListHalfEdges();
	b.ListHalfEdges();
	Mesh joined = a;
	joined.Join(b);
	ASSERT_EQ(joined.vertices.size(), 16u);
	ASSERT_EQ(joined.faces.size(), 24u);
	EXPECT_EQ(joined.faces[12], Mesh::Face(b.faces[0][0] + 8, b.faces[0][1] + 8, b.faces[0][2] + 8));
	EXPECT_EQ(joined.vertexColors.size(), 16u);
	EXPECT_EQ(joined.vertexColors[8], Pixel(4, 5, 6));
	EXPECT_TRUE(joined.vertexNormals.empty());
	ASSERT_EQ(joined.texturesDiffuse.size(), 3u);
	ASSERT_EQ(joined.faceTexblobs.size(), 24u);
	EXPECT_EQ(joined.faceTexblobs[0], 0);
	EXPECT_EQ(joined.faceTexblobs[12], 1);
	EXPECT_EQ(joined.faceTexblobs[13], 2);
	EXPECT_EQ(joined.faceTexcoords[36], Mesh::TexCoord(2, 2));
	// both half-edge structures were live: appended, and equal to a rebuild
	ASSERT_FALSE(joined.halfMesh.Empty());
	EXPECT_TRUE(joined.ValidateHalfMesh());
	EXPECT_TRUE(joined.IsWatertight());
	EXPECT_NEAR(joined.ComputeVolume(), 2.0, 1e-12);
	// a side without a half-edge structure drops it; textured with untextured drops the texture
	const Mesh plain = Translated(corpus::CubeMesh(), Mesh::Vertex(0, 3, 0));
	joined.Join(plain);
	EXPECT_TRUE(joined.halfMesh.Empty());
	EXPECT_TRUE(joined.faceTexcoords.empty() && joined.faceTexblobs.empty() && joined.texturesDiffuse.empty());
	EXPECT_TRUE(joined.vertexColors.empty());
	EXPECT_EQ(joined.faces.size(), 36u);
	EXPECT_TRUE(joined.IsWatertight());
	// into an empty mesh: a copy
	Mesh empty;
	empty.Join(b);
	EXPECT_EQ(empty.vertices, b.vertices);
	EXPECT_EQ(empty.texturesDiffuse.size(), 2u);
	// onto itself: twice the mesh, live half-edges and textures included
	b.Join(b);
	ASSERT_EQ(b.vertices.size(), 16u);
	ASSERT_EQ(b.faces.size(), 24u);
	EXPECT_EQ(b.faces[12], Mesh::Face(b.faces[0][0] + 8, b.faces[0][1] + 8, b.faces[0][2] + 8));
	EXPECT_EQ(b.texturesDiffuse.size(), 4u);
	EXPECT_EQ(b.faceTexblobs[12], 2);
	EXPECT_TRUE(b.ValidateHalfMesh());
	EXPECT_NEAR(b.ComputeVolume(), 2.0, 1e-12);
}

TEST(MeshCore, SubMesh_FirstReferenceOrderAttributesAndTextures)
{
	namespace corpus = hmtest::corpus;
	Mesh grid = corpus::GridPlane(4); // 25 vertices, 32 faces
	grid.vertexColors.resize(grid.vertices.size());
	FOREACH (v, grid.vertexColors)
		grid.vertexColors[v] = Pixel(static_cast<uint8_t>(v), 0, 0);
	grid.ComputeFaceNormals();
	grid.faceTexcoords.resize(grid.faces.size() * 3);
	FOREACH (c, grid.faceTexcoords)
		grid.faceTexcoords[c] = Mesh::TexCoord(static_cast<float>(c), 0);
	for (int i = 0; i < 3; ++i) {
		Mesh::Image3u image(2, 2);
		image.setTo(cv::Scalar::all(i));
		grid.texturesDiffuse.push_back(image);
	}
	grid.faceTexblobs.resize(grid.faces.size());
	FOREACH (f, grid.faceTexblobs)
		grid.faceTexblobs[f] = static_cast<Mesh::TexIndex>(f % 3);
	const std::vector<Mesh::FIndex> selection = {5, 2, 8};
	std::vector<Mesh::VIndex> vertexMap;
	const Mesh sub = grid.SubMesh(selection, &vertexMap);
	ASSERT_EQ(sub.faces.size(), 3u);
	// vertices in order of first reference, and the map back to them
	std::vector<Mesh::VIndex> expected;
	for (const Mesh::FIndex f : selection)
		for (int k = 0; k < 3; ++k)
			if (std::find(expected.begin(), expected.end(), grid.faces[f][k]) == expected.end())
				expected.push_back(grid.faces[f][k]);
	EXPECT_EQ(vertexMap, expected);
	ASSERT_EQ(sub.vertices.size(), expected.size());
	FOREACH (i, selection) {
		for (int k = 0; k < 3; ++k) {
			EXPECT_EQ(sub.vertices[sub.faces[i][k]], grid.vertices[grid.faces[selection[i]][k]]);
			EXPECT_EQ(sub.faceTexcoords[i * 3 + k], grid.faceTexcoords[selection[i] * 3 + k]);
		}
		EXPECT_EQ(sub.faceNormals[i], grid.faceNormals[selection[i]]);
	}
	FOREACH (v, sub.vertexColors)
		EXPECT_EQ(sub.vertexColors[v], grid.vertexColors[vertexMap[v]]);
	// faces 5, 2, 8 all use blob 2: one texture left, no ids
	ASSERT_EQ(sub.texturesDiffuse.size(), 1u);
	EXPECT_EQ(sub.texturesDiffuse[0](0, 0), grid.texturesDiffuse[2](0, 0));
	EXPECT_TRUE(sub.faceTexblobs.empty());
	// faces 4 (blob 1), 3 (blob 0), 7 (blob 1): textures in order of first use
	const std::vector<Mesh::FIndex> mixed = {4, 3, 7};
	const Mesh sub2 = grid.SubMesh(mixed);
	ASSERT_EQ(sub2.texturesDiffuse.size(), 2u);
	EXPECT_EQ(sub2.texturesDiffuse[0](0, 0), grid.texturesDiffuse[1](0, 0));
	EXPECT_EQ(sub2.faceTexblobs, (std::vector<Mesh::TexIndex>{0, 1, 0}));
	// a small piece of a large mesh takes the hashed renumbering: the same
	// result as the dense table
	const Mesh large = corpus::LargeMesh(200000);
	std::vector<Mesh::FIndex> piece;
	for (Mesh::FIndex f = 1000; f < 1100; ++f)
		piece.push_back(f);
	std::vector<Mesh::VIndex> pieceMap;
	const Mesh small = large.SubMesh(piece, &pieceMap);
	Mesh reference;
	std::vector<Mesh::VIndex> dense(large.vertices.size(), math::NO_ID);
	for (const Mesh::FIndex f : piece) {
		Mesh::Face face;
		for (int k = 0; k < 3; ++k) {
			Mesh::VIndex& idx = dense[large.faces[f][k]];
			if (idx == math::NO_ID) {
				idx = static_cast<Mesh::VIndex>(reference.vertices.size());
				reference.vertices.push_back(large.vertices[large.faces[f][k]]);
			}
			face[k] = idx;
		}
		reference.faces.push_back(face);
	}
	EXPECT_EQ(small.vertices, reference.vertices);
	EXPECT_EQ(small.faces, reference.faces);
	EXPECT_EQ(pieceMap.size(), small.vertices.size());
	EXPECT_TRUE(grid.SubMesh(std::vector<Mesh::FIndex>()).vertices.empty());
}

TEST(MeshCoreTest, RemoveVertices_UpdatesDegenerateFaceAllCorners)
{
	// Degenerate face references last vertex 3 twice; removing vertex 1 swap-pops
	// vertex 3 -> 1 in every corner of the face, not only the first match.
	Mesh m = BuildMesh(
	    {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}},
	    {{0, 1, 2}, {0, 3, 3}});
	std::vector<Mesh::VIndex> rmV = {1};
	m.RemoveVertices(rmV);
	ASSERT_EQ(m.faces.size(), 1u);
	for (int k = 0; k < 3; ++k)
		EXPECT_LT(m.faces[0][k], m.vertices.size());
	EXPECT_EQ(m.faces[0][0], 0u);
	EXPECT_EQ(m.faces[0][1], 1u);
	EXPECT_EQ(m.faces[0][2], 1u);
}

// RemoveFaces / RemoveVertices keep faceTexcoords and faceTexblobs aligned in the
// layout they held at entry, even when a shrinking count passes through the other
// layout's size mid-loop (V == 3F for UVs, V == F for blobs). Vertex v sits at
// x == v, so every entry is tagged by the x of its vertex (per vertex) or by its
// original face and corner x (per face).
TEST(MeshCore, RemoversKeepTextureLayoutAligned)
{
	enum class K { None,
		           Face,
		           Vertex };
	using Tris = std::vector<std::array<uint32_t, 3>>;
	const Tris strip4 = {{0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {3, 4, 5}};
	const Tris six = {{0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {0, 2, 4}, {0, 1, 3}, {1, 3, 4}};
	const Tris tet = {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}};
	struct Case
	{
		const char* name;
		uint32_t numVertices;
		Tris tris;
		K uvs, blobs;
		std::vector<Mesh::FIndex> faceRemoves;
		std::vector<Mesh::VIndex> vertexRemoves;
	};
	const std::vector<Case> cases = {
	    {"per-corner UVs, per-face blobs", 6, strip4, K::Face, K::Face, {0, 2}, {}},
	    {"per-corner UVs, no blobs", 6, strip4, K::Face, K::None, {1}, {}},
	    {"untextured", 6, strip4, K::None, K::None, {1, 3}, {}},
	    {"per-vertex UVs reach V == 3F", 9, strip4, K::Vertex, K::Vertex, {0, 1}, {}},
	    {"per-vertex blobs reach V == F", 5, six, K::Vertex, K::Vertex, {0, 1}, {}},
	    {"tie V == 3F at entry: per-corner", 9, {{0, 1, 2}, {1, 2, 3}, {2, 3, 4}}, K::Face, K::Face, {1}, {}},
	    {"tie V == F at entry: blobs follow per-vertex UVs", 4, tet, K::Vertex, K::Vertex, {0}, {}},
	    {"RemoveVertices, per-corner", 6, strip4, K::Face, K::Face, {}, {0}},
	    {"RemoveVertices, per-vertex reaching V == 3F", 10, strip4, K::Vertex, K::Vertex, {}, {2}},
	};
	const auto x = [](const Mesh& m, Mesh::VIndex v) { return static_cast<uint32_t>(m.vertices[v].x()); };
	const auto key = [&x](const Mesh& m, const Mesh::Face& f) { return std::array<uint32_t, 3>{x(m, f[0]), x(m, f[1]), x(m, f[2])}; };
	// one call per row, so a failed ASSERT ends only its own row
	const auto check = [&](const Case& c, bool updateLists) {
		SCOPED_TRACE(::testing::Message() << c.name << (updateLists ? ", updateLists" : ""));
		std::vector<Mesh::Vertex> verts;
		for (uint32_t v = 0; v < c.numVertices; ++v)
			verts.emplace_back(float(v), float(v * v % 5), 0.f);
		Mesh m = BuildMesh(verts, c.tris);
		std::map<std::array<uint32_t, 3>, uint32_t> origFace; // corner x's -> original face
		for (uint32_t f = 0; f < m.faces.size(); ++f) {
			origFace[key(m, m.faces[f])] = f;
			for (int k = 0; k < 3 && c.uvs == K::Face; ++k)
				m.faceTexcoords.emplace_back(float(x(m, m.faces[f][k])), float(f));
			if (c.blobs == K::Face)
				m.faceTexblobs.emplace_back(Mesh::TexIndex(200 + f));
		}
		for (uint32_t v = 0; v < m.vertices.size(); ++v) {
			if (c.uvs == K::Vertex)
				m.faceTexcoords.emplace_back(float(v), -1.f);
			if (c.blobs == K::Vertex)
				m.faceTexblobs.emplace_back(Mesh::TexIndex(100 + v));
		}
		if (c.vertexRemoves.empty()) {
			if (updateLists)
				m.ListVertexFaces();
			std::vector<Mesh::FIndex> removes = c.faceRemoves;
			m.RemoveFaces(removes, updateLists);
			ASSERT_EQ(m.faces.size(), c.tris.size() - c.faceRemoves.size());
		} else {
			std::vector<Mesh::VIndex> removes = c.vertexRemoves;
			m.RemoveVertices(removes, updateLists);
			ASSERT_EQ(m.vertices.size(), c.numVertices - c.vertexRemoves.size());
		}
		const auto expectedSize = [&m](K keying, size_t perFace) -> size_t {
			if (keying == K::None)
				return 0;
			return keying == K::Face ? perFace : m.vertices.size();
		};
		ASSERT_EQ(m.faceTexcoords.size(), expectedSize(c.uvs, m.faces.size() * 3));
		ASSERT_EQ(m.faceTexblobs.size(), expectedSize(c.blobs, m.faces.size()));
		for (uint32_t v = 0; v < m.vertices.size(); ++v) {
			if (c.uvs == K::Vertex)
				EXPECT_EQ(m.faceTexcoords[v], Mesh::TexCoord(float(x(m, v)), -1.f)) << "vertex " << v;
			if (c.blobs == K::Vertex)
				EXPECT_EQ(m.faceTexblobs[v], Mesh::TexIndex(100 + x(m, v))) << "vertex " << v;
		}
		for (uint32_t f = 0; f < m.faces.size(); ++f) {
			const auto it = origFace.find(key(m, m.faces[f]));
			ASSERT_NE(it, origFace.end()) << "face " << f;
			for (int k = 0; k < 3 && c.uvs == K::Face; ++k)
				EXPECT_EQ(m.faceTexcoords[f * 3 + k], Mesh::TexCoord(float(x(m, m.faces[f][k])), float(it->second))) << "face " << f;
			if (c.blobs == K::Face)
				EXPECT_EQ(m.faceTexblobs[f], Mesh::TexIndex(200 + it->second)) << "face " << f;
		}
	};
	for (const Case& c : cases) {
		check(c, true);
		if (c.vertexRemoves.empty()) // without updateLists RemoveVertices leaves faces dangling
			check(c, false);
	}
}

TEST(MeshCoreTest, FSameVertices_WorksAfterInvalidateFacesAndDistinguishesMultisets)
{
	{
		Mesh m = BuildMesh(
		    {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
		    {{0, 0, 1}, {0, 1, 1}});
		EXPECT_FALSE(m.FSameVertices(0, 1));
	}
	{
		Mesh m = BuildMesh(
		    {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}},
		    {{0, 1, 2}, {2, 1, 3}});
		m.BeginHalfEdgePipeline();
		m.ListHalfEdges();
		m.InvalidateFaces();
		EXPECT_TRUE(m.FSameVertices(0, 0));
		EXPECT_FALSE(m.FSameVertices(0, 1));
		m.EndHalfEdgePipeline();
	}
}

TEST(MeshCoreTest, Join_IntoEmptyMeshPreservesDeferFaceSync)
{
	Mesh dst;
	dst.BeginHalfEdgePipeline();
	Mesh src = BuildMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}});
	dst.Join(src);
	EXPECT_EQ(dst.vertices.size(), 3u);
	dst.ListHalfEdges();
	dst.InvalidateFaces();
	// Inside BeginHalfEdgePipeline(), SyncFacesOnPublicExit() in mutators stays deferred.
	dst.CloseHoles(30);
	EXPECT_TRUE(dst.faces.empty());
	dst.EndHalfEdgePipeline();
	EXPECT_EQ(dst.faces.size(), 1u);
}

} // namespace
} // namespace halfmesh
