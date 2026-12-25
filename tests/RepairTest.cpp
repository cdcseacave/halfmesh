/*
* RepairTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for Repair.cpp (RepairArrays, Mesh::Repair), the implicit repair of
// ListHalfEdges, and the origin maps every mutator keeps.

#include <halfmesh/Arrays.h>
#include <halfmesh/Mesh.h>

#include "Corpus.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace halfmesh {
namespace {

using math::NO_ID;
using VIndex = Mesh::VIndex;
using FIndex = Mesh::FIndex;
using Vertex = Mesh::Vertex;
using Face = Mesh::Face;

std::string TestMeshPath()
{
	return (std::filesystem::path(__FILE__).parent_path() / "data" / "mesh.ply").string();
}

bool BitEqual(const Vertex& a, const Vertex& b)
{
	return std::memcmp(a.data(), b.data(), sizeof(float) * 3) == 0;
}

template <class T>
bool SameBytes(const std::vector<T>& a, const std::vector<T>& b)
{
	return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), sizeof(T) * a.size()) == 0);
}

Mesh MakeMesh(std::vector<Vertex> vertices, std::vector<Face> faces)
{
	Mesh mesh;
	mesh.vertices = std::move(vertices);
	mesh.faces = std::move(faces);
	return mesh;
}

// A closed sphere with every defect Repair handles injected at seeded random
// places: welded-apart vertices, pinched vertices, duplicate and degenerate
// faces, faces stacked on an edge, unreferenced vertices. Elements are only
// appended, and the faces shuffled, so the defects are spread over the arrays.
Mesh DirtySphere(uint32_t seed)
{
	Mesh mesh = hmtest::corpus::UVSphere(24, 32);
	std::mt19937 rng(seed);
	const auto pick = [&rng](size_t n) { return static_cast<uint32_t>(rng() % n); };
	const size_t numFaces = mesh.faces.size();
	for (int i = 0; i < 40; ++i) {
		Face& face = mesh.faces[pick(numFaces)];
		const int k = static_cast<int>(pick(3));
		mesh.vertices.push_back(mesh.vertices[face[k]]);
		face[k] = static_cast<VIndex>(mesh.vertices.size() - 1);
	}
	for (int i = 0; i < 12; ++i) {
		const VIndex a = pick(200), b = 300 + pick(200);
		for (Face& face : mesh.faces)
			for (int k = 0; k < 3; ++k)
				if (face[k] == b)
					face[k] = a;
	}
	for (int i = 0; i < 10; ++i) {
		const Face face = mesh.faces[pick(numFaces)];
		mesh.faces.push_back(i % 2 ? face : Face(face[1], face[0], face[2]));
	}
	for (int i = 0; i < 6; ++i) {
		const Face face = mesh.faces[pick(numFaces)];
		mesh.faces.emplace_back(face[0], face[1], face[0]);
	}
	for (int i = 0; i < 8; ++i) {
		const Face face = mesh.faces[pick(numFaces)];
		mesh.vertices.emplace_back(mesh.vertices[face[0]] * 1.3f);
		mesh.faces.emplace_back(face[0], face[1], static_cast<VIndex>(mesh.vertices.size() - 1));
	}
	for (int i = 0; i < 9; ++i)
		mesh.vertices.emplace_back(9.f + static_cast<float>(i), 0.f, 0.f);
	std::shuffle(mesh.faces.begin(), mesh.faces.end(), rng);
	return mesh;
}

// What the maps of a repair must satisfy, against the input.
void ExpectRepairMaps(const Mesh& input, const RepairResult& result, const RepairParams& params)
{
	ASSERT_EQ(result.vertices.size(), result.vertexOrigins.size());
	ASSERT_EQ(result.faces.size(), result.faceOrigins.size());
	const size_t numKept = result.vertices.size() - result.stats.split;
	for (size_t i = 0; i < result.vertices.size(); ++i) {
		ASSERT_LT(result.vertexOrigins[i], input.vertices.size());
		if (params.displace == 0)
			EXPECT_TRUE(BitEqual(result.vertices[i], input.vertices[result.vertexOrigins[i]])) << "vertex " << i << " moved";
		// surviving input vertices keep their order; the copies follow
		if (i > 0 && i < numKept)
			EXPECT_LT(result.vertexOrigins[i - 1], result.vertexOrigins[i]);
	}
	for (size_t i = 0; i < result.faces.size(); ++i) {
		ASSERT_LT(result.faceOrigins[i], input.faces.size());
		if (i > 0)
			EXPECT_LT(result.faceOrigins[i - 1], result.faceOrigins[i]);
		// same three positions, corner for corner
		const Face& out = result.faces[i];
		const Face& in = input.faces[result.faceOrigins[i]];
		if (params.displace == 0)
			for (int k = 0; k < 3; ++k)
				EXPECT_TRUE(BitEqual(result.vertices[out[k]], input.vertices[in[k]]));
	}
}

bool Builds(const std::vector<Vertex>& vertices, const std::vector<Face>& faces)
{
	HalfMesh halfMesh;
	return halfMesh.Build(static_cast<VIndex>(vertices.size()), faces);
}

TEST(Repair, BowTieSplitsAtTheSamePosition)
{
	const Mesh input = MakeMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}}, {{0, 1, 2}, {0, 3, 4}});
	const RepairResult result = RepairArrays(input.vertices, input.faces);
	ASSERT_FALSE(result.unchanged);
	EXPECT_EQ(result.stats.split, 1u);
	ASSERT_EQ(result.vertices.size(), 6u);
	for (VIndex v = 0; v < 5; ++v)
		EXPECT_TRUE(BitEqual(result.vertices[v], input.vertices[v]));
	EXPECT_TRUE(BitEqual(result.vertices[5], input.vertices[0]));
	EXPECT_EQ(result.vertexOrigins[5], 0u);
	// the fan of the first face keeps the vertex
	EXPECT_EQ(result.faces[0], Face(0, 1, 2));
	EXPECT_EQ(result.faces[1], Face(5, 3, 4));
	EXPECT_TRUE(Builds(result.vertices, result.faces));
}

TEST(Repair, ThreeFacesOnAnEdgeBecomeSeparateFans)
{
	const Mesh input = hmtest::corpus::DirtyThreeOnEdge();
	RepairParams params;
	const RepairResult result = RepairArrays(input.vertices, input.faces, params);
	ASSERT_FALSE(result.unchanged);
	EXPECT_GT(result.stats.split, 0u);
	EXPECT_EQ(result.faces.size(), input.faces.size());
	ExpectRepairMaps(input, result, params);
	EXPECT_TRUE(Builds(result.vertices, result.faces));
}

TEST(Repair, TwoFacesWindingAnEdgeTheSameWayAreDetached)
{
	const Mesh input = MakeMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}}, {{0, 1, 2}, {0, 1, 3}});
	const RepairResult result = RepairArrays(input.vertices, input.faces);
	ASSERT_FALSE(result.unchanged);
	EXPECT_EQ(result.stats.split, 2u);
	EXPECT_TRUE(Builds(result.vertices, result.faces));
}

TEST(Repair, CleanInputIsReportedUnchanged)
{
	const Mesh input = hmtest::corpus::UVSphere();
	const RepairResult result = RepairArrays(input.vertices, input.faces);
	EXPECT_TRUE(result.unchanged);
	EXPECT_TRUE(result.vertices.empty());
	Mesh mesh = input;
	mesh.ListHalfEdges();
	EXPECT_EQ(mesh.Repair(), 0u);
	EXPECT_FALSE(mesh.halfMesh.Empty()) << "a repair that changes nothing keeps the structure";
}

TEST(Repair, DuplicateFacesKeepTheFirst)
{
	Mesh input = hmtest::corpus::TetrahedronMesh();
	const Face first = input.faces[1];
	input.faces.emplace_back(first[1], first[2], first[0]); // rotated
	input.faces.emplace_back(first[1], first[0], first[2]); // reversed
	RepairParams params;
	const RepairResult result = RepairArrays(input.vertices, input.faces, params);
	ASSERT_FALSE(result.unchanged);
	EXPECT_EQ(result.stats.duplicateFaces, 2u);
	EXPECT_EQ(result.faceOrigins, (std::vector<FIndex>{0, 1, 2, 3}));
	params.dropDuplicateFaces = false;
	params.splitNonManifold = false;
	EXPECT_TRUE(RepairArrays(input.vertices, input.faces, params).unchanged);
}

TEST(Repair, EachStepHasItsSwitch)
{
	const Mesh input = DirtySphere(7);
	RepairParams all;
	const RepairResult full = RepairArrays(input.vertices, input.faces, all);
	EXPECT_GT(full.stats.welded, 0u);
	EXPECT_GT(full.stats.degenerateFaces, 0u);
	EXPECT_GT(full.stats.duplicateFaces, 0u);
	EXPECT_GT(full.stats.split, 0u);
	EXPECT_GT(full.stats.unreferenced, 0u);
	EXPECT_TRUE(Builds(full.vertices, full.faces));
	ExpectRepairMaps(input, full, all);

	RepairParams params;
	params.weldVertices = false;
	RepairResult result = RepairArrays(input.vertices, input.faces, params);
	EXPECT_EQ(result.stats.welded, 0u);
	ExpectRepairMaps(input, result, params);
	EXPECT_TRUE(Builds(result.vertices, result.faces));

	params = RepairParams();
	params.dropDegenerateFaces = false;
	result = RepairArrays(input.vertices, input.faces, params);
	EXPECT_EQ(result.stats.degenerateFaces, 0u);
	EXPECT_EQ(result.faces.size(), full.faces.size() + full.stats.degenerateFaces);
	ExpectRepairMaps(input, result, params);

	params = RepairParams();
	params.dropDuplicateFaces = false;
	result = RepairArrays(input.vertices, input.faces, params);
	EXPECT_EQ(result.stats.duplicateFaces, 0u);
	EXPECT_EQ(result.faces.size(), full.faces.size() + full.stats.duplicateFaces);
	ExpectRepairMaps(input, result, params);
	// duplicates left in are split apart, so the build still succeeds
	EXPECT_TRUE(Builds(result.vertices, result.faces));

	params = RepairParams();
	params.splitNonManifold = false;
	result = RepairArrays(input.vertices, input.faces, params);
	EXPECT_EQ(result.stats.split, 0u);
	EXPECT_FALSE(Builds(result.vertices, result.faces));
	ExpectRepairMaps(input, result, params);

	params = RepairParams();
	params.dropUnreferencedVertices = false;
	result = RepairArrays(input.vertices, input.faces, params);
	EXPECT_EQ(result.stats.unreferenced, 0u);
	EXPECT_EQ(result.vertices.size(), full.vertices.size() + full.stats.unreferenced);
	ExpectRepairMaps(input, result, params);
}

TEST(Repair, IsIdempotent)
{
	const Mesh input = DirtySphere(11);
	for (const bool weld : {false, true}) {
		RepairParams params;
		params.weldVertices = weld;
		Mesh mesh = input;
		mesh.Repair(params);
		const Mesh once = mesh;
		RepairStats stats;
		mesh.Repair(params, &stats);
		// with the weld on, the copies merge and split again: same arrays either way
		EXPECT_TRUE(SameBytes(mesh.vertices, once.vertices));
		EXPECT_TRUE(SameBytes(mesh.faces, once.faces));
		if (!weld)
			EXPECT_EQ(stats.split, 0u);
	}
}

TEST(Repair, ResultDoesNotDependOnTheThreadCount)
{
	std::vector<Mesh> inputs{DirtySphere(3)};
	Mesh scan;
	if (scan.Load(TestMeshPath()))
		inputs.push_back(std::move(scan));
	for (const Mesh& input : inputs) {
		RepairParams params;
		params.threads = 1;
		const RepairResult one = RepairArrays(input.vertices, input.faces, params);
		for (const unsigned threads : {2u, 8u}) {
			params.threads = threads;
			const RepairResult many = RepairArrays(input.vertices, input.faces, params);
			EXPECT_TRUE(SameBytes(one.vertices, many.vertices));
			EXPECT_TRUE(SameBytes(one.faces, many.faces));
			EXPECT_EQ(one.vertexOrigins, many.vertexOrigins);
			EXPECT_EQ(one.faceOrigins, many.faceOrigins);
		}
	}
}

TEST(Repair, DisplaceMovesOnlySplitVertices)
{
	const Mesh input = DirtySphere(5);
	RepairParams params;
	const RepairResult still = RepairArrays(input.vertices, input.faces, params);
	params.displace = 0.01f;
	const RepairResult moved = RepairArrays(input.vertices, input.faces, params);
	ASSERT_EQ(still.vertices.size(), moved.vertices.size());
	EXPECT_TRUE(SameBytes(still.faces, moved.faces));
	std::set<VIndex> splitSources;
	const size_t numKept = still.vertices.size() - still.stats.split;
	for (size_t i = numKept; i < still.vertices.size(); ++i)
		splitSources.insert(still.vertexOrigins[i]);
	size_t numMoved = 0;
	for (size_t i = 0; i < still.vertices.size(); ++i) {
		const bool isSplit = splitSources.count(still.vertexOrigins[i]) != 0;
		if (!isSplit)
			EXPECT_TRUE(BitEqual(still.vertices[i], moved.vertices[i]));
		else if (!BitEqual(still.vertices[i], moved.vertices[i]))
			++numMoved;
	}
	EXPECT_GT(numMoved, 0u);
}

TEST(Repair, SplitAloneEqualsFixNonManifold)
{
	// the split step is FixNonManifold(0) element for element: same copies, in
	// the same order, on the same corners
	std::vector<Mesh> inputs{DirtySphere(37), hmtest::corpus::DirtyBowTie(), hmtest::corpus::DirtyThreeOnEdge()};
	Mesh scan;
	if (scan.Load(TestMeshPath()))
		inputs.push_back(std::move(scan));
	for (Mesh& input : inputs) {
		// FixNonManifold wants no degenerate or duplicate face
		input.RemoveDuplicateFaces(false);
		input.RemoveDegenerateFaces(0.f);
		Mesh reference = input;
		reference.FixNonManifold(0.f);
		RepairParams params;
		params.weldVertices = params.dropDegenerateFaces = params.dropDuplicateFaces = params.dropUnreferencedVertices = false;
		Mesh mesh = input;
		mesh.Repair(params);
		EXPECT_TRUE(SameBytes(mesh.vertices, reference.vertices));
		EXPECT_TRUE(SameBytes(mesh.faces, reference.faces));
	}
}

TEST(Repair, ScanBuildsAfterRepair)
{
	Mesh scan;
	if (!scan.Load(TestMeshPath()))
		GTEST_SKIP() << "tests/data/mesh.ply not found";
	Mesh reference = scan;
	reference.RemoveDuplicateVertices();
	reference.RemoveDuplicateFaces(false);
	reference.RemoveDegenerateFaces(0.f);
	reference.RemoveUnreferencedVertices();
	reference.FixNonManifold(0.f);
	Mesh mesh = scan;
	RepairParams params;
	const RepairResult result = RepairArrays(scan.vertices, scan.faces, params);
	ExpectRepairMaps(scan, result, params);
	mesh.Repair();
	// the step-by-step sequence removes by swap-with-last, so it splits its
	// vertices in another order: the same faces, and nearly the same copies
	EXPECT_EQ(mesh.faces.size(), reference.faces.size());
	EXPECT_NEAR(static_cast<double>(mesh.vertices.size()), static_cast<double>(reference.vertices.size()), 16.);
	EXPECT_TRUE(mesh.halfMesh.Build(mesh));
}

TEST(Repair, AttributesAndOriginsFollow)
{
	Mesh mesh = DirtySphere(13);
	const Mesh input = mesh;
	mesh.vertexColors.resize(mesh.vertices.size());
	for (size_t v = 0; v < mesh.vertices.size(); ++v)
		mesh.vertexColors[v] = Mesh::Pixel(static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), 0);
	const std::vector<Mesh::Pixel> colors = mesh.vertexColors;
	mesh.TrackOrigins();
	mesh.Repair();
	ASSERT_EQ(mesh.vertexColors.size(), mesh.vertices.size());
	ASSERT_EQ(mesh.vertexOrigins.size(), mesh.vertices.size());
	ASSERT_EQ(mesh.faceOrigins.size(), mesh.faces.size());
	for (size_t v = 0; v < mesh.vertices.size(); ++v) {
		EXPECT_EQ(mesh.vertexColors[v], colors[mesh.vertexOrigins[v]]);
		EXPECT_TRUE(BitEqual(mesh.vertices[v], input.vertices[mesh.vertexOrigins[v]]));
	}
	EXPECT_TRUE(mesh.ValidateInvariants());
}

TEST(ImplicitRepair, MovesNothingAndKeepsTheOrder)
{
	Mesh mesh = DirtySphere(17);
	const Mesh input = mesh;
	ASSERT_FALSE(Mesh(input).BuildHalfEdges());
	mesh.TrackOrigins();
	mesh.ListHalfEdges();
	ASSERT_FALSE(mesh.halfMesh.Empty());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	mesh.SyncFaces();
	// every vertex is an input vertex at its position; the survivors come first,
	// in input order, and the copies after them
	size_t numCopies = 0;
	for (size_t v = 0; v < mesh.vertices.size(); ++v) {
		ASSERT_LT(mesh.vertexOrigins[v], input.vertices.size());
		EXPECT_TRUE(BitEqual(mesh.vertices[v], input.vertices[mesh.vertexOrigins[v]]));
		if (v > 0 && mesh.vertexOrigins[v] <= mesh.vertexOrigins[v - 1] && numCopies == 0)
			numCopies = mesh.vertices.size() - v;
	}
	EXPECT_GT(numCopies, 0u);
	// coincident vertices were not welded: the input holds 40 of them
	std::set<std::tuple<float, float, float>> positions;
	for (const Vertex& v : mesh.vertices)
		positions.emplace(v.x(), v.y(), v.z());
	EXPECT_LE(positions.size() + 40, mesh.vertices.size());
}

TEST(ImplicitRepair, WithoutUnreferencedVerticesNoIndexChanges)
{
	Mesh mesh = hmtest::corpus::DirtyBowTie();
	const Mesh input = mesh;
	mesh.ListHalfEdges();
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	ASSERT_GT(mesh.vertices.size(), input.vertices.size());
	for (size_t v = 0; v < input.vertices.size(); ++v)
		EXPECT_TRUE(BitEqual(mesh.vertices[v], input.vertices[v]));
}

TEST(ImplicitRepair, BuildHalfEdgesRefusesWithoutTouchingTheMesh)
{
	Mesh mesh = hmtest::corpus::DirtyBowTie();
	const Mesh input = mesh;
	EXPECT_FALSE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.halfMesh.Empty());
	EXPECT_TRUE(SameBytes(mesh.vertices, input.vertices));
	EXPECT_TRUE(SameBytes(mesh.faces, input.faces));
	Mesh clean = hmtest::corpus::UVSphere();
	EXPECT_TRUE(clean.BuildHalfEdges());
	EXPECT_FALSE(clean.halfMesh.Empty());
}

// ---------------------------------------------------------------------------
// Origin maps
// ---------------------------------------------------------------------------

// The maps of `after` against the mesh they were started on: a mapped vertex is
// at its source's position (when the operation moves none), and a mapped face
// has the positions of its source face.
void ExpectOrigins(const Mesh& before, const Mesh& after, bool vertexPositions, bool facePositions)
{
	ASSERT_EQ(after.vertexOrigins.size(), after.vertices.size());
	ASSERT_EQ(after.faceOrigins.size(), after.faces.size());
	for (size_t v = 0; v < after.vertices.size(); ++v) {
		const VIndex origin = after.vertexOrigins[v];
		if (origin == NO_ID)
			continue;
		ASSERT_LT(origin, before.vertices.size());
		if (vertexPositions)
			EXPECT_TRUE(BitEqual(after.vertices[v], before.vertices[origin])) << "vertex " << v;
	}
	for (size_t f = 0; f < after.faces.size(); ++f) {
		const FIndex origin = after.faceOrigins[f];
		if (origin == NO_ID)
			continue;
		ASSERT_LT(origin, before.faces.size());
		if (!facePositions)
			continue;
		// same triangle, up to the corner the face starts at
		const Face& out = after.faces[f];
		const Face& in = before.faces[origin];
		bool same = false;
		for (int shift = 0; shift < 3 && !same; ++shift) {
			same = true;
			for (int k = 0; k < 3; ++k)
				same = same && BitEqual(after.vertices[out[k]], before.vertices[in[(k + shift) % 3]]);
		}
		EXPECT_TRUE(same) << "face " << f << " does not match its origin " << origin;
	}
}

struct OriginCase
{
	const char* name;
	std::function<Mesh()> make;
	std::function<void(Mesh&)> run;
	bool vertexPositions; // mapped vertices stay where their source was
	bool facePositions; // mapped faces keep their three positions
	bool native; // leaves a live half-edge structure to validate
};

Mesh SphereWithHoles()
{
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	std::vector<FIndex> removes{5, 6, 7, 100, 101, 250};
	mesh.RemoveFaces(removes);
	mesh.RemoveUnreferencedVertices();
	return mesh;
}

Mesh SphereAndCubes()
{
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	Mesh cube = hmtest::corpus::CubeMesh(0.1f);
	for (Vertex& v : cube.vertices)
		v += Vertex(5, 0, 0);
	mesh.Join(cube);
	return mesh;
}

std::vector<OriginCase> OriginCases()
{
	return {
	    {"RemoveFaces", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { std::vector<FIndex> removes{3, 9, 40, 41, 200}; m.RemoveFaces(removes); }, true, true, false},
	    {"RemoveFacesHalfEdge", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { m.ListHalfEdges(); std::vector<FIndex> removes{3, 9, 40, 41, 200}; m.RemoveFacesHalfEdge(removes); }, true, true, true},
	    {"RemoveUnreferencedVerticesArrays", [] { return hmtest::corpus::DirtyUnreferencedVertices(); },
	     [](Mesh& m) { m.RemoveUnreferencedVertices(); }, true, true, false},
	    {"RemoveUnreferencedVerticesHalfEdge", [] { return hmtest::corpus::DirtyUnreferencedVertices(); },
	     [](Mesh& m) { m.ListHalfEdges(); m.RemoveUnreferencedVertices(); }, true, true, true},
	    {"RemoveDuplicateVertices", [] { return DirtySphere(21); },
	     [](Mesh& m) { m.RemoveDuplicateVertices(); }, true, true, false},
	    {"RemoveDuplicateFaces", [] { return hmtest::corpus::DirtyDuplicateFaces(); },
	     [](Mesh& m) { m.RemoveDuplicateFaces(false); }, true, true, false},
	    {"RemoveDegenerateFacesArrays", [] { return hmtest::corpus::DirtyDegenerateFaces(); },
	     [](Mesh& m) { m.RemoveDegenerateFaces(0.f); }, true, true, false},
	    {"FixNonManifold", [] { return hmtest::corpus::DirtyBowTie(); },
	     [](Mesh& m) { m.FixNonManifold(0.f); }, true, true, false},
	    {"Repair", [] { return DirtySphere(23); },
	     [](Mesh& m) { m.Repair(); }, true, true, false},
	    {"ListHalfEdges", [] { return DirtySphere(29); },
	     [](Mesh& m) { m.ListHalfEdges(); m.SyncFaces(); }, true, true, true},
	    {"RemoveSmallComponents", [] { return SphereAndCubes(); },
	     [](Mesh& m) { m.RemoveSmallComponents(100); }, true, true, true},
	    {"RemoveSpuriousComponents", [] { return SphereAndCubes(); },
	     [](Mesh& m) { m.RemoveSpuriousComponents(); }, true, true, true},
	    {"RemoveSpikes", [] { return SphereWithHoles(); },
	     [](Mesh& m) { m.RemoveSpikes(); }, true, true, false},
	    {"RemoveLongEdgeFaces", [] { return SphereAndCubes(); },
	     [](Mesh& m) { m.RemoveLongEdgeFaces(1.5f); }, true, true, true},
	    {"CloseHoles", [] { return SphereWithHoles(); },
	     [](Mesh& m) { m.CloseHoles(30); }, true, true, true},
	    {"RemoveVerticesAndFill", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { m.RemoveVerticesAndFill({40, 41, 120}); }, true, true, true},
	    {"SubdivideFaces", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) {
		     std::vector<bool> selected(m.faces.size(), false);
		     for (size_t f = 10; f < 60; ++f)
			     selected[f] = true;
		     m.SubdivideFaces(selected);
	     },
	     true, false, false},
	    {"SimplifyExact", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { m.Simplify(0.4f); }, true, false, true},
	    {"SimplifyFast", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { m.Simplify(0.4f, 0.f, 7.f); }, true, false, true},
	    {"SmoothTaubin", [] { return hmtest::corpus::UVSphere(16, 24); },
	     [](Mesh& m) { m.SmoothTaubin(3); }, false, false, true},
	};
}

TEST(Origins, EveryMutatorKeepsTheMaps)
{
	for (const OriginCase& test : OriginCases()) {
		SCOPED_TRACE(test.name);
		Mesh mesh = test.make();
		mesh.SyncFaces();
		const Mesh before = mesh;
		mesh.TrackOrigins();
		test.run(mesh);
		mesh.SyncFaces();
		EXPECT_TRUE(mesh.ValidateInvariants());
		ExpectOrigins(before, mesh, test.vertexPositions, test.facePositions);
		if (test.native && !mesh.halfMesh.Empty())
			EXPECT_TRUE(mesh.ValidateHalfMesh());
	}
}

TEST(Origins, AVertexMovedByADegenerateCollapseLosesItsOrigin)
{
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	// a needle: one vertex pulled next to a neighbor
	const Face face = mesh.faces[200];
	mesh.vertices[face[0]] = mesh.vertices[face[1]] + (mesh.vertices[face[0]] - mesh.vertices[face[1]]) * 1e-4f;
	const Mesh before = mesh;
	mesh.TrackOrigins();
	mesh.ListHalfEdges();
	ASSERT_GT(mesh.RemoveDegenerateFaces(1e-5f), 0u);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	ASSERT_LT(mesh.vertices.size(), before.vertices.size());
	EXPECT_EQ(std::count(mesh.vertexOrigins.begin(), mesh.vertexOrigins.end(), NO_ID), before.vertices.size() - mesh.vertices.size());
	ExpectOrigins(before, mesh, true, false);
}

TEST(Origins, UntrackedMeshStaysUntracked)
{
	for (const OriginCase& test : OriginCases()) {
		SCOPED_TRACE(test.name);
		Mesh mesh = test.make();
		test.run(mesh);
		EXPECT_TRUE(mesh.vertexOrigins.empty());
		EXPECT_TRUE(mesh.faceOrigins.empty());
	}
}

TEST(Origins, NewElementsAreMarked)
{
	Mesh mesh = SphereWithHoles();
	const size_t numVertices = mesh.vertices.size(), numFaces = mesh.faces.size();
	mesh.TrackOrigins();
	ASSERT_GT(mesh.CloseHoles(30), 0u);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	ASSERT_GT(mesh.faces.size(), numFaces);
	for (size_t f = 0; f < mesh.faces.size(); ++f)
		EXPECT_EQ(mesh.faceOrigins[f], f < numFaces ? static_cast<FIndex>(f) : NO_ID);
	for (size_t v = 0; v < mesh.vertices.size(); ++v)
		EXPECT_EQ(mesh.vertexOrigins[v], v < numVertices ? static_cast<VIndex>(v) : NO_ID);
}

TEST(Origins, ComposeAcrossAPipeline)
{
	Mesh mesh = DirtySphere(31);
	{
		Mesh cube = hmtest::corpus::CubeMesh(0.1f);
		for (Vertex& v : cube.vertices)
			v += Vertex(5, 0, 0);
		mesh.Join(cube);
		std::vector<FIndex> removes{20, 21, 22, 400};
		mesh.RemoveFaces(removes);
	}
	const Mesh before = mesh;
	mesh.TrackOrigins();
	mesh.Repair();
	mesh.CloseHoles(30);
	mesh.RemoveSmallComponents(50);
	mesh.Simplify(0.5f);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	ExpectOrigins(before, mesh, true, false);
	// a collapse never creates a face: every face has one source, used once
	std::set<FIndex> seen;
	size_t numMapped = 0;
	for (FIndex origin : mesh.faceOrigins)
		if (origin != NO_ID) {
			EXPECT_TRUE(seen.insert(origin).second);
			++numMapped;
		}
	EXPECT_GT(numMapped, mesh.faces.size() / 2);
}

TEST(Origins, RemeshStopsTheTracking)
{
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	mesh.TrackOrigins();
	Mesh::RemeshParams params;
	params.SetEdgeLength(mesh.ComputeMeanEdgeLength());
	mesh.RemeshIsotropic(params);
	EXPECT_TRUE(mesh.vertexOrigins.empty());
	EXPECT_TRUE(mesh.faceOrigins.empty());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

TEST(Origins, ACopyOfATrackedMeshTracksItsOwnMaps)
{
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	mesh.TrackOrigins();
	mesh.ListHalfEdges();
	Mesh copy = mesh;
	std::vector<FIndex> removes{1, 2, 3};
	copy.RemoveFacesHalfEdge(removes);
	EXPECT_TRUE(copy.ValidateInvariants());
	EXPECT_TRUE(copy.ValidateHalfMesh());
	EXPECT_EQ(copy.faceOrigins.size(), copy.faces.size());
	// the source's maps were not written through a stale pointer
	EXPECT_EQ(mesh.faceOrigins.size(), mesh.faces.size());
	EXPECT_TRUE(mesh.ValidateInvariants());
}

TEST(Origins, LoadStopsTheTracking)
{
	if (!std::filesystem::exists(TestMeshPath()))
		GTEST_SKIP() << "tests/data/mesh.ply not found";
	Mesh mesh = hmtest::corpus::UVSphere(16, 24);
	mesh.TrackOrigins();
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	EXPECT_FALSE(mesh.TracksOrigins());
	EXPECT_TRUE(mesh.faceOrigins.empty());
	mesh.ListHalfEdges();
	std::vector<FIndex> removes{1, 2, 3};
	mesh.RemoveFacesHalfEdge(removes);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

} // namespace
} // namespace halfmesh
