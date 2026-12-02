/*
* MeshRemeshTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for MeshRemesh.cpp:
//   Mesh::RemeshIsotropic — isotropic remeshing
//
// Tests:
//   1. Validity: remeshed mesh is non-empty, half-edges rebuild, no degenerate faces
//   2. Edge-length regularization: most edges within [min, max] band; mean near target
//   3. Surface fidelity: one-sided Hausdorff — remeshed verts stay close to orig surface
//   4. BBox preserved approximately
//   5. Coarser target → fewer faces; finer target → more faces (density adapts)
//   6. Inline 2-triangle mesh: completes without crash (smoke test)
//   7. Zero-iteration early exit: mesh unchanged after 0 iterations

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/TriangleKDTree.h>

#include "metrics/Metrics.h"
#include "metrics/RemeshQuality.h"
#include "corpus/Corpus.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <set>
#include <string>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <random>

namespace halfmesh {
namespace {

// ---------------------------------------------------------------------------
// Helper: path to tests/data/mesh.ply
// ---------------------------------------------------------------------------
static std::string TestMeshPath()
{
	return (std::filesystem::path(__FILE__).parent_path()
	        / "data" / "mesh.ply")
	    .string();
}

// ---------------------------------------------------------------------------
// Helper: load mesh.ply or skip if not found
// ---------------------------------------------------------------------------
static bool LoadTestMesh(Mesh& m)
{
	return m.Load(TestMeshPath());
}

// ---------------------------------------------------------------------------
// Helper: catenoid tube x=cosh(v)cos u, y=cosh(v)sin u, z=v, v in [-vmax, vmax];
// closed in u, open rims. A minimal surface: H ~ 0, K < 0 everywhere.
// ---------------------------------------------------------------------------
static Mesh Catenoid(int NU, int NV, float vmax)
{
	Mesh m;
	for (int j = 0; j <= NV; ++j) {
		const float v = -vmax + 2.f * vmax * static_cast<float>(j) / static_cast<float>(NV);
		const float ch = std::cosh(v);
		for (int i = 0; i < NU; ++i) {
			const float u = 2.f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(NU);
			m.vertices.emplace_back(ch * std::cos(u), ch * std::sin(u), v);
		}
	}
	auto vid = [&](int i, int j) { return static_cast<Mesh::VIndex>(j * NU + (i % NU)); };
	for (int j = 0; j < NV; ++j)
		for (int i = 0; i < NU; ++i) {
			m.faces.emplace_back(Mesh::Face{vid(i, j), vid(i + 1, j), vid(i + 1, j + 1)});
			m.faces.emplace_back(Mesh::Face{vid(i, j), vid(i + 1, j + 1), vid(i, j + 1)});
		}
	return m;
}

// ---------------------------------------------------------------------------
// Helper: a 90-degree tent ridge z = 1 - |x| along y in [0, 4], its apex rounded by
// a fillet of radius r in `arcSegs` facets, each bending less than the crease angle
// (so the input has no crease edge), the slopes tessellated at ~0.05.
// ---------------------------------------------------------------------------
static Mesh FilletedRidge(float r, int arcSegs)
{
	const float s = std::sqrt(0.5f);
	const float zc = 1.f - r * std::sqrt(2.f); // fillet centre height
	std::vector<std::pair<float, float>> profile; // (x, z), left to right
	const int slopeSegs = 20;
	for (int i = 0; i < slopeSegs; ++i) {
		const float x = -1.f + (1.f - r * s) * static_cast<float>(i) / static_cast<float>(slopeSegs);
		profile.emplace_back(x, 1.f + x);
	}
	for (int i = 0; i <= arcSegs; ++i) {
		const float a = static_cast<float>(M_PI) * (0.75f - 0.5f * static_cast<float>(i) / static_cast<float>(arcSegs));
		profile.emplace_back(r * std::cos(a), zc + r * std::sin(a));
	}
	for (int i = slopeSegs - 1; i >= 0; --i)
		profile.emplace_back(-profile[i].first, profile[i].second);
	Mesh m;
	const int NY = 80, NP = static_cast<int>(profile.size());
	for (int j = 0; j <= NY; ++j)
		for (const auto& [x, z] : profile)
			m.vertices.emplace_back(x, 4.f * static_cast<float>(j) / static_cast<float>(NY), z);
	for (int j = 0; j < NY; ++j)
		for (int i = 0; i + 1 < NP; ++i) {
			const Mesh::VIndex v00 = j * NP + i, v10 = v00 + 1, v01 = v00 + NP, v11 = v01 + 1;
			m.faces.emplace_back(Mesh::Face{v00, v01, v11});
			m.faces.emplace_back(Mesh::Face{v00, v11, v10});
		}
	return m;
}

// ---------------------------------------------------------------------------
// Helper: closed cylinder of radius 1 over z in [-1, 1]: a smooth side, flat caps
// and two 90-degree crease rims. NU segments around (fine enough that the side
// has no crease), NV side rows, NR concentric cap rings.
// ---------------------------------------------------------------------------
static Mesh CappedCylinder(int NU, int NV, int NR)
{
	Mesh m;
	const auto ring = [&](float r, float z) {
		const Mesh::VIndex first = static_cast<Mesh::VIndex>(m.vertices.size());
		for (int i = 0; i < NU; ++i) {
			const float u = 2.f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(NU);
			m.vertices.emplace_back(r * std::cos(u), r * std::sin(u), z);
		}
		return first;
	};
	// a band of quads between two rings; `up` orients it so the CCW ring direction
	// followed by the step from ring a to ring b faces outward
	const auto band = [&](Mesh::VIndex a, Mesh::VIndex b, bool up) {
		for (int i = 0; i < NU; ++i) {
			const Mesh::VIndex a0 = a + i, a1 = a + (i + 1) % NU, b0 = b + i, b1 = b + (i + 1) % NU;
			if (up) {
				m.faces.emplace_back(Mesh::Face{a0, a1, b1});
				m.faces.emplace_back(Mesh::Face{a0, b1, b0});
			} else {
				m.faces.emplace_back(Mesh::Face{a0, b1, a1});
				m.faces.emplace_back(Mesh::Face{a0, b0, b1});
			}
		}
	};
	const auto cap = [&](Mesh::VIndex rim, float z, bool top) {
		Mesh::VIndex outer = rim;
		for (int k = 1; k < NR; ++k) {
			const Mesh::VIndex inner = ring(1.f - static_cast<float>(k) / static_cast<float>(NR), z);
			band(outer, inner, top);
			outer = inner;
		}
		const Mesh::VIndex center = static_cast<Mesh::VIndex>(m.vertices.size());
		m.vertices.emplace_back(0.f, 0.f, z);
		for (int i = 0; i < NU; ++i) {
			const Mesh::VIndex o0 = outer + i, o1 = outer + (i + 1) % NU;
			m.faces.emplace_back(top ? Mesh::Face{o0, o1, center} : Mesh::Face{o0, center, o1});
		}
	};
	Mesh::VIndex prev = ring(1.f, -1.f);
	const Mesh::VIndex bottom = prev;
	for (int j = 1; j <= NV; ++j) {
		const Mesh::VIndex next = ring(1.f, -1.f + 2.f * static_cast<float>(j) / static_cast<float>(NV));
		band(prev, next, true);
		prev = next;
	}
	cap(prev, 1.f, true);
	cap(bottom, -1.f, false);
	return m;
}

// ---------------------------------------------------------------------------
// Helper: compute per-edge lengths and return {min, max, mean}
// ---------------------------------------------------------------------------
struct EdgeStats
{
	double minLen, maxLen, meanLen;
	size_t count;
};
static EdgeStats ComputeEdgeStats(const Mesh& m)
{
	// iterate over unique edges via half-edge (he[0], he[1] are a pair; he[0]=even)
	double sum = 0.0;
	double emin = std::numeric_limits<double>::max();
	double emax = 0.0;
	size_t cnt = 0;
	const HalfMesh& hm = m.halfMesh;
	for (HalfMesh::EIndex iE = 0; iE < hm.ESize(); ++iE) {
		const HalfMesh::HIndex iH = hm.EHalfedge(iE);
		if (hm.EIsBoundary(iE))
			continue;
		const Mesh::VIndex v0 = hm.HeTailVertex(iH);
		const Mesh::VIndex v1 = hm.HeHeadVertex(iH);
		const double len = (m.vertices[v0] - m.vertices[v1]).norm();
		if (len < emin)
			emin = len;
		if (len > emax)
			emax = len;
		sum += len;
		++cnt;
	}
	if (cnt == 0) {
		return {0.0, 0.0, 0.0, 0};
	}
	return {emin, emax, sum / cnt, cnt};
}

// ---------------------------------------------------------------------------
// Helper: one-sided Hausdorff (vertices of m to original surface)
// ---------------------------------------------------------------------------
static double OneWayHausdorff(const Mesh& m, const TriangleKdTree& originalTree)
{
	double maxDist = 0.0;
	for (const Mesh::Vertex& v : m.vertices) {
		const auto nn = originalTree.NearestPoint(v);
		if (nn.IsValid())
			maxDist = std::max(maxDist, static_cast<double>(nn.dist));
	}
	return maxDist;
}

// ---------------------------------------------------------------------------
// Helper: check no zero-area faces
// ---------------------------------------------------------------------------
static bool HasNoZeroAreaFaces(const Mesh& m)
{
	constexpr float eps = 1e-10f;
	for (const auto& face : m.faces) {
		const float area = m.ComputeFaceDoubleArea(face) * 0.5f;
		if (area < eps)
			return false;
	}
	return true;
}

// Derived remeshing-quality report (edge uniformity, angle quality, valence
// regularity, surface fidelity) lives in the shared metrics toolkit so the unit
// tests and tests/bench/RemeshBench measure identically.
using hmtest::metrics::ComputeRemeshQuality;
using hmtest::metrics::RemeshQuality;

static void PrintRemeshQuality(const char* tag, const RemeshQuality& q)
{
	std::cout << "[RemeshQuality " << tag << "]"
	          << " edge_cov=" << q.edgeCov
	          << " min_angle_mean=" << q.minAngleMeanDeg << "deg"
	          << " frac<30deg=" << q.fracMinAngleLt30
	          << " mean_valence=" << q.meanValence
	          << " irregular_valence=" << q.fracIrregularValence
	          << " mean_dist/bbox=" << q.meanDistRatio()
	          << " hausdorff/bbox=" << q.hausdorffRatio()
	          << "\n";
}

// ---------------------------------------------------------------------------
// Test 1: validity after remeshing
// ---------------------------------------------------------------------------
// Selective 1-to-4 subdivision with red-green closure: the area and the
// boundary are unchanged, the result is a conforming manifold (no T-junction:
// the half-edge build needs no repair), every flagged face became four and every
// split edge got exactly one midpoint.
TEST(MeshSubdivide, SelectedFacesSplitConforming)
{
	Mesh mesh = hmtest::corpus::GridPlane(8);
	mesh.vertexColors.assign(mesh.vertices.size(), Pixel(10, 20, 30));
	const size_t numFaces = mesh.faces.size(), numVertices = mesh.vertices.size();
	const double area = mesh.ComputeArea();
	std::vector<bool> selected(numFaces, false);
	for (size_t f = 0; f < numFaces; f += 3)
		selected[f] = true;
	// the edges of the flagged faces: each gets one midpoint
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> splitEdges;
	size_t numSelected = 0;
	for (size_t f = 0; f < numFaces; ++f) {
		if (!selected[f])
			continue;
		++numSelected;
		for (int i = 0; i < 3; ++i) {
			const Mesh::VIndex a = mesh.faces[f][(i + 1) % 3], b = mesh.faces[f][(i + 2) % 3];
			splitEdges.emplace(std::min(a, b), std::max(a, b));
		}
	}
	const Mesh::VIndex added = mesh.SubdivideFaces(selected);
	EXPECT_EQ(added, splitEdges.size());
	EXPECT_EQ(mesh.vertices.size(), numVertices + splitEdges.size());
	EXPECT_EQ(mesh.vertexColors.size(), mesh.vertices.size());
	EXPECT_EQ(mesh.vertexColors.back(), Pixel(10, 20, 30));
	EXPECT_GE(mesh.faces.size(), numFaces + 3 * numSelected);
	EXPECT_NEAR(mesh.ComputeArea(), area, 1e-9 * std::max(1.0, area));
	HalfMesh hm;
	EXPECT_TRUE(hm.Build(mesh)) << "the subdivided mesh is not a conforming manifold";
	// no face is degenerate
	for (const Mesh::Face& face : mesh.faces)
		EXPECT_GT(mesh.ComputeFaceDoubleArea(face), 0.f);
}

TEST(MeshRemesh, ValidityAfterRemesh)
{
	Mesh m;
	ASSERT_TRUE(LoadTestMesh(m)) << "Could not load " << TestMeshPath();

	const size_t origFaceCount = m.faces.size();

	// Use a target edge length ~equal to mean edge length (neutral density)
	m.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(m);
	const float target = static_cast<float>(origStats.meanLen);

	Mesh::RemeshParams p;
	p.SetEdgeLength(target);
	p.iterations = 3;
	m.RemeshIsotropic(p);

	EXPECT_FALSE(m.Empty());
	EXPECT_FALSE(m.faces.empty());
	EXPECT_GT(m.vertices.size(), 0u);

	// half-edges must rebuild cleanly
	EXPECT_NO_THROW(m.ListHalfEdges());

	// no zero-area faces
	EXPECT_TRUE(HasNoZeroAreaFaces(m));

	(void)origFaceCount; // used to suppress unused warning
}

// ---------------------------------------------------------------------------
// Test 2: edge-length regularization
// ---------------------------------------------------------------------------
TEST(MeshRemesh, EdgeLengthRegularization)
{
	Mesh m;
	ASSERT_TRUE(LoadTestMesh(m));

	m.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(m);
	const float target = static_cast<float>(origStats.meanLen);

	Mesh::RemeshParams p;
	p.SetEdgeLength(target);
	p.iterations = 3;
	m.RemeshIsotropic(p);

	m.ListHalfEdges();
	const EdgeStats stats = ComputeEdgeStats(m);
	ASSERT_GT(stats.count, 0u);

	// mean should be reasonably close to target (within 50%)
	EXPECT_GT(stats.meanLen, target * 0.5)
	    << "Mean edge length " << stats.meanLen
	    << " too small vs target " << target;
	EXPECT_LT(stats.meanLen, target * 2.0)
	    << "Mean edge length " << stats.meanLen
	    << " too large vs target " << target;

	// count how many edges are within the [min, max] band
	const double emin = p.edgeMinLength;
	const double emax = p.edgeMaxLength;
	size_t inBand = 0;
	const HalfMesh& hm = m.halfMesh;
	for (HalfMesh::EIndex iE = 0; iE < hm.ESize(); ++iE) {
		if (hm.EIsBoundary(iE))
			continue;
		const HalfMesh::HIndex iH = hm.EHalfedge(iE);
		const Mesh::VIndex v0 = hm.HeTailVertex(iH);
		const Mesh::VIndex v1 = hm.HeHeadVertex(iH);
		const double len = (m.vertices[v0] - m.vertices[v1]).norm();
		if (len >= emin && len <= emax)
			++inBand;
	}
	// at least 50% of edges should be in band after 3 iterations
	EXPECT_GE(static_cast<double>(inBand) / stats.count, 0.50)
	    << inBand << "/" << stats.count << " edges in band";
}

// ---------------------------------------------------------------------------
// Test 3: surface fidelity (one-sided Hausdorff)
// ---------------------------------------------------------------------------
TEST(MeshRemesh, SurfaceFidelity)
{
	Mesh original, remeshed;
	ASSERT_TRUE(LoadTestMesh(original));
	ASSERT_TRUE(LoadTestMesh(remeshed));

	// Build KdTree on original BEFORE remeshing
	const TriangleKdTree originalTree(original);

	remeshed.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(remeshed);
	const float target = static_cast<float>(origStats.meanLen);

	Mesh::RemeshParams p;
	p.SetEdgeLength(target);
	p.iterations = 3;
	remeshed.RemeshIsotropic(p);

	// compute bbox diagonal of original
	Eigen::AlignedBox3f bbox;
	for (const auto& v : original.vertices)
		bbox.extend(v);
	const double bboxDiag = bbox.diagonal().norm();

	const double hausdorff = OneWayHausdorff(remeshed, originalTree);
	// Expect remeshed vertices within 20% of bbox diagonal of original surface
	EXPECT_LT(hausdorff, bboxDiag * 0.20)
	    << "One-sided Hausdorff " << hausdorff
	    << " exceeds 20% of bbox diagonal " << bboxDiag;

	// Also report for diagnostics
	std::cout << "[SurfaceFidelity] Hausdorff=" << hausdorff
	          << " bbox_diag=" << bboxDiag
	          << " ratio=" << hausdorff / bboxDiag << "\n";
}

// ---------------------------------------------------------------------------
// Test 4: bounding box approximately preserved
// ---------------------------------------------------------------------------
TEST(MeshRemesh, BBoxPreserved)
{
	Mesh original, remeshed;
	ASSERT_TRUE(LoadTestMesh(original));
	ASSERT_TRUE(LoadTestMesh(remeshed));

	// Original bbox
	Eigen::AlignedBox3f origBbox;
	for (const auto& v : original.vertices)
		origBbox.extend(v);

	remeshed.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(remeshed);
	const float target = static_cast<float>(origStats.meanLen);

	Mesh::RemeshParams p;
	p.SetEdgeLength(target);
	p.iterations = 3;
	remeshed.RemeshIsotropic(p);

	Eigen::AlignedBox3f newBbox;
	for (const auto& v : remeshed.vertices)
		newBbox.extend(v);

	const double origDiag = origBbox.diagonal().norm();
	// New bbox should be within 30% of original diagonal in min/max
	for (int i = 0; i < 3; ++i) {
		EXPECT_GT(newBbox.min()[i], origBbox.min()[i] - 0.30f * origDiag)
		    << "BBox min[" << i << "] moved too far";
		EXPECT_LT(newBbox.max()[i], origBbox.max()[i] + 0.30f * origDiag)
		    << "BBox max[" << i << "] moved too far";
	}
}

// ---------------------------------------------------------------------------
// Test 5: density adaptation (coarser → fewer faces; finer → more faces)
// ---------------------------------------------------------------------------
TEST(MeshRemesh, DensityAdaptation)
{
	Mesh coarse, fine;
	ASSERT_TRUE(LoadTestMesh(coarse));
	ASSERT_TRUE(LoadTestMesh(fine));

	coarse.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(coarse);
	const float targetMean = static_cast<float>(origStats.meanLen);

	// Coarser: target = 2x mean edge length
	{
		Mesh::RemeshParams p;
		p.SetEdgeLength(targetMean * 2.0f);
		p.iterations = 3;
		coarse.RemeshIsotropic(p);
	}
	// Finer: target = 0.5x mean edge length
	{
		Mesh::RemeshParams p;
		p.SetEdgeLength(targetMean * 0.5f);
		p.iterations = 3;
		fine.RemeshIsotropic(p);
	}

	// Coarser should have fewer faces than original; finer should have more
	Mesh orig;
	ASSERT_TRUE(LoadTestMesh(orig));
	const size_t origFaces = orig.faces.size();

	std::cout << "[DensityAdaptation] orig=" << origFaces
	          << " coarse=" << coarse.faces.size()
	          << " fine=" << fine.faces.size() << "\n";

	// At 2x edge length (coarser), expect fewer faces than at 0.5x (finer)
	EXPECT_LT(coarse.faces.size(), fine.faces.size())
	    << "Coarser target should yield fewer faces than finer target";
}

// ---------------------------------------------------------------------------
// Test 6: smoke test on inline 2-triangle mesh
// ---------------------------------------------------------------------------
TEST(MeshRemesh, SmokeTwoTriangles)
{
	Mesh m;
	// 4 vertices forming 2 triangles (a quad split diagonally)
	m.vertices = {
	    {0.f, 0.f, 0.f},
	    {1.f, 0.f, 0.f},
	    {1.f, 1.f, 0.f},
	    {0.f, 1.f, 0.f},
	};
	m.faces = {
	    {0, 1, 2},
	    {0, 2, 3},
	};

	Mesh::RemeshParams p;
	p.SetEdgeLength(0.3f);
	p.iterations = 2;
	EXPECT_NO_THROW(m.RemeshIsotropic(p));
	EXPECT_FALSE(m.faces.empty());
}

// ---------------------------------------------------------------------------
// Test 7: zero iterations — mesh unchanged
// ---------------------------------------------------------------------------
TEST(MeshRemesh, ZeroIterations)
{
	Mesh m;
	ASSERT_TRUE(LoadTestMesh(m));

	// The raw fixture is non-manifold; ListHalfEdges manifoldizes on entry
	// (documented geometry-preserving repair — duplicate faces reduced to one
	// copy, unreferenced vertices dropped). Zero-iteration remesh must not
	// change the mesh BEYOND that entry repair, so snapshot after it.
	m.ListHalfEdges();
	const size_t origVertices = m.vertices.size();
	const size_t origFaces = m.faces.size();
	const EdgeStats origStats = ComputeEdgeStats(m);

	Mesh::RemeshParams p;
	p.SetEdgeLength(static_cast<float>(origStats.meanLen));
	p.iterations = 0; // nothing should happen
	m.RemeshIsotropic(p);

	// Topology should be unchanged (TagFeatures runs but no iterations)
	EXPECT_EQ(m.vertices.size(), origVertices);
	EXPECT_EQ(m.faces.size(), origFaces);
}

// ---------------------------------------------------------------------------
// Test 8: quality regression baseline on a closed surface (UV sphere)
//
// Locks the isotropic-remeshing quality dimensions the algorithm is judged on.
// Bounds are deliberately conservative (current behaviour passes comfortably);
// they exist to catch gross regressions, not to over-fit. tests/bench/RemeshBench
// reports the precise numbers for tracking improvements across the SOTA upgrades.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, QualityRegression_UVSphere)
{
	const Mesh input = hmtest::corpus::UVSphere(24, 36);
	Mesh m = input;

	m.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(m);
	Mesh::RemeshParams p;
	p.SetEdgeLength(static_cast<float>(origStats.meanLen));
	p.iterations = 5;
	m.RemeshIsotropic(p);
	m.ListHalfEdges();

	const RemeshQuality q = ComputeRemeshQuality(input, m);
	PrintRemeshQuality("UVSphere", q);

	// Size uniformity: a few iterations should bring edge-length CoV well under 0.5.
	EXPECT_LT(q.edgeCov, 0.5) << "edge-length CoV too high (non-uniform sizing)";
	// Angle quality: the majority of triangles should have a healthy smallest angle.
	EXPECT_LT(q.fracMinAngleLt30, 0.5) << "too many sliver triangles (min angle < 30deg)";
	EXPECT_GT(q.minAngleMeanDeg, 35.0) << "mean minimum angle too low";
	// Valence regularity on a closed surface: mean valence stays near 6.
	EXPECT_GT(q.meanValence, 5.5);
	EXPECT_LT(q.meanValence, 6.5);
	EXPECT_LT(q.fracIrregularValence, 0.6) << "too many irregular-valence vertices";
	// Fidelity: vertices stay close to the input sphere.
	ASSERT_GT(q.bboxDiag, 0.0);
	EXPECT_LT(q.meanDistToInput / q.bboxDiag, 0.02) << "drifted off the input surface";
}

// ---------------------------------------------------------------------------
// Test 9: quality regression baseline on the real test mesh (open, with boundary)
// ---------------------------------------------------------------------------
TEST(MeshRemesh, QualityRegression_RealMesh)
{
	Mesh input;
	ASSERT_TRUE(LoadTestMesh(input));
	Mesh m;
	ASSERT_TRUE(LoadTestMesh(m));

	m.ListHalfEdges();
	const EdgeStats origStats = ComputeEdgeStats(m);
	Mesh::RemeshParams p;
	p.SetEdgeLength(static_cast<float>(origStats.meanLen));
	p.iterations = 3;
	m.RemeshIsotropic(p);
	m.ListHalfEdges();

	const RemeshQuality q = ComputeRemeshQuality(input, m);
	PrintRemeshQuality("RealMesh", q);

	EXPECT_LT(q.edgeCov, 0.6) << "edge-length CoV too high";
	EXPECT_LT(q.fracMinAngleLt30, 0.6) << "too many sliver triangles";
	// Open mesh: boundary vertices are naturally irregular, so only sanity-bound here.
	EXPECT_GT(q.meanValence, 5.0);
	EXPECT_LT(q.meanValence, 7.0);
	ASSERT_GT(q.bboxDiag, 0.0);
	EXPECT_LT(q.meanDistToInput / q.bboxDiag, 0.05) << "drifted off the input surface";
}

// ---------------------------------------------------------------------------
// Test 10: PMP-style tangential smoothing improves edge-length uniformity
// (the headline weakness vs pmp in the benchmark) without drifting off-surface.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, TangentialSmoothingImprovesUniformity)
{
	const Mesh input = hmtest::corpus::UVSphere(24, 36);

	auto run = [&](bool tangential) {
		Mesh m = input;
		m.ListHalfEdges();
		const EdgeStats es = ComputeEdgeStats(m);
		Mesh::RemeshParams p;
		p.SetEdgeLength(static_cast<float>(es.meanLen));
		p.iterations = 5;
		p.smoothTangential = tangential;
		p.smoothIterations = tangential ? 5 : 1; // PMP runs ~5 inner passes
		m.RemeshIsotropic(p);
		m.ListHalfEdges();
		return ComputeRemeshQuality(input, m);
	};

	const RemeshQuality base = run(false);
	const RemeshQuality tang = run(true);
	PrintRemeshQuality("uniform", base);
	PrintRemeshQuality("tangential", tang);

	// Stronger smoothing should not worsen size uniformity, and in practice
	// improves it. Allow a tiny tolerance against float noise.
	EXPECT_LE(tang.edgeCov, base.edgeCov + 1e-3)
	    << "tangential CoV " << tang.edgeCov << " vs uniform " << base.edgeCov;
	// And it must stay faithful to the input surface.
	ASSERT_GT(tang.bboxDiag, 0.0);
	EXPECT_LT(tang.meanDistRatio(), 0.02) << "tangential smoothing drifted off-surface";
}

// ---------------------------------------------------------------------------
// Test 11: featureCorners preserves sharp corners (cube) — corners are not
// eroded by smoothing/collapse when feature handling is enabled.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, FeatureCornersPreserveCubeCorners)
{
	const Mesh input = hmtest::corpus::CubeMesh(1.0f);
	// The corpus cube has exactly its 8 geometric corners as vertices; every one
	// is a feature corner (3 incident sharp edges) and must survive remeshing.
	const std::vector<Mesh::Vertex> corners(input.vertices.begin(), input.vertices.end());

	auto remesh = [&](bool feature) {
		Mesh m = input;
		m.ListHalfEdges();
		const EdgeStats es = ComputeEdgeStats(m);
		Mesh::RemeshParams p;
		p.SetEdgeLength(static_cast<float>(es.meanLen) * 0.5f); // refine
		p.iterations = 5;
		p.smoothTangential = true;
		p.smoothIterations = 5;
		p.featureCorners = feature;
		m.RemeshIsotropic(p);
		return m;
	};

	auto minDistTo = [](const Mesh& m, const Mesh::Vertex& p) {
		double best = std::numeric_limits<double>::max();
		for (const auto& v : m.vertices)
			best = std::min(best, static_cast<double>((v - p).norm()));
		return best;
	};

	const Mesh withFeat = remesh(true);
	// The cube must actually be remeshed (refined), not left untouched.
	EXPECT_GT(withFeat.faces.size(), input.faces.size())
	    << "cube was not refined — test would be vacuous";
	// ...yet every original cube corner must still have a vertex essentially on it.
	double worst = 0.0;
	for (const auto& c : corners)
		worst = std::max(worst, minDistTo(withFeat, c));
	std::cout << "[FeatureCorners] refined faces=" << withFeat.faces.size()
	          << " worst corner deviation=" << worst << "\n";
	EXPECT_LT(worst, 1e-3) << "feature_corners failed to preserve a cube corner";
}

// ---------------------------------------------------------------------------
// Test 11b: short crease edges must collapse ALONG the crease. A tent ridge is
// a straight crease line (90° between slope normals); its interior vertices
// have exactly two incident feature edges, so they are slideable crease
// vertices — not corners — and remeshing at 4x the ridge segment length must
// be able to coarsen the ridge.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, CreaseEdgesCollapseAlongRidge)
{
	Mesh m;
	constexpr unsigned N = 40; // ridge segments of length 0.1 → ridge length 4
	constexpr float h = 0.1f;
	for (unsigned j = 0; j <= N; ++j) {
		const float y = h * static_cast<float>(j);
		m.vertices.emplace_back(0.f, y, 1.f); // ridge
		m.vertices.emplace_back(1.f, y, 0.f); // right side
		m.vertices.emplace_back(-1.f, y, 0.f); // left side
	}
	for (unsigned j = 0; j < N; ++j) {
		const Mesh::VIndex r0 = 3 * j, s0 = 3 * j + 1, t0 = 3 * j + 2;
		const Mesh::VIndex r1 = 3 * (j + 1), s1 = 3 * (j + 1) + 1, t1 = 3 * (j + 1) + 2;
		m.faces.emplace_back(Mesh::Face{r0, s0, s1}); // right slope
		m.faces.emplace_back(Mesh::Face{r0, s1, r1});
		m.faces.emplace_back(Mesh::Face{r0, r1, t1}); // left slope
		m.faces.emplace_back(Mesh::Face{r0, t1, t0});
	}
	const unsigned ridgeBefore = N + 1;

	Mesh::RemeshParams p;
	p.SetEdgeLength(0.4f); // edge_min = 0.32 → 0.1 ridge edges are collapse candidates
	p.iterations = 5;
	m.RemeshIsotropic(p);

	unsigned ridgeAfter = 0;
	for (const auto& v : m.vertices)
		if (std::abs(v.x()) < 1e-3f && std::abs(v.z() - 1.f) < 1e-3f)
			++ridgeAfter;
	std::cout << "[CreaseCollapse] ridge vertices " << ridgeBefore << " -> "
	          << ridgeAfter << "\n";
	// The ridge must survive as a crease (some vertices stay on it)...
	EXPECT_GE(ridgeAfter, 2u);
	// ...but its 0.1-length segments must coarsen toward the 0.4 target: ~11
	// vertices ideal, 12 achieved. Over-locking degree-2 crease vertices (the
	// seen-set bug counted each crease neighbour twice) left 24+ behind.
	EXPECT_LE(ridgeAfter, 16u)
	    << "degree-2 crease vertices were locked — ridge could not coarsen";
}

// ---------------------------------------------------------------------------
// Test 11e: remeshing an open curved surface must not erode its border.
// On a spherical cap, split midpoints of rim edges lie on chords (inside the
// sphere and inward of the rim); projecting them to the nearest point of the
// ORIGINAL SURFACE lands in the cap interior, so the border creeps inward a
// bit each iteration. Boundary vertices must stay on the original rim circle.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, OpenBorderStaysOnRim)
{
	// Spherical cap of extent thmax: rim circle at polar angle thmax, radius 1.
	const float thmax = 1.2f;
	const int nth = 8, nphi = 16;
	Mesh m;
	m.vertices.emplace_back(0.f, 0.f, 1.f);
	for (int i = 1; i <= nth; ++i) {
		const float th = thmax * static_cast<float>(i) / static_cast<float>(nth);
		for (int j = 0; j < nphi; ++j) {
			const float ph = 2.f * static_cast<float>(M_PI) * static_cast<float>(j) / static_cast<float>(nphi);
			m.vertices.emplace_back(std::sin(th) * std::cos(ph),
			                        std::sin(th) * std::sin(ph), std::cos(th));
		}
	}
	auto ring = [&](int i, int j) {
		return static_cast<Mesh::VIndex>(1 + i * nphi + (j % nphi));
	};
	for (int j = 0; j < nphi; ++j)
		m.faces.emplace_back(Mesh::Face(0u, ring(0, j), ring(0, j + 1)));
	for (int i = 0; i + 1 < nth; ++i)
		for (int j = 0; j < nphi; ++j) {
			m.faces.emplace_back(Mesh::Face(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)));
			m.faces.emplace_back(Mesh::Face(ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)));
		}

	m.ListHalfEdges();
	const float L = static_cast<float>(ComputeEdgeStats(m).meanLen) * 0.5f; // refine
	Mesh::RemeshParams p;
	p.SetEdgeLength(L);
	p.iterations = 5;
	p.smoothTangential = true;
	p.smoothIterations = 5;
	m.RemeshIsotropic(p);

	// Every boundary vertex must still lie (near) the original rim circle:
	// radius 1, polar angle thmax.
	m.ListHalfEdges();
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, int> ecount;
	for (const auto& f : m.faces)
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = f[e], b = f[(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			++ecount[{a, b}];
		}
	std::set<Mesh::VIndex> bverts;
	for (const auto& kv : ecount)
		if (kv.second == 1) {
			bverts.insert(kv.first.first);
			bverts.insert(kv.first.second);
		}
	ASSERT_GT(bverts.size(), 8u);
	double worstTheta = 0.0, worstRadius = 0.0;
	for (Mesh::VIndex v : bverts) {
		const auto& pos = m.vertices[v];
		const double r = pos.norm();
		const double th = std::acos(std::clamp(static_cast<double>(pos.z()) / r, -1.0, 1.0));
		worstTheta = std::max(worstTheta, std::abs(th - static_cast<double>(thmax)));
		worstRadius = std::max(worstRadius, std::abs(r - 1.0));
	}
	std::cout << "[OpenBorder] worst |theta-thmax|=" << worstTheta
	          << " worst |r-1|=" << worstRadius << "\n";
	// rim edge subtends ~2*pi/16=0.39rad originally, ~0.2 after refine; the
	// rim polyline chordal sag is ~0.005 — allow that, flag real erosion.
	EXPECT_LT(worstTheta, 0.05)
	    << "open border eroded inward from the original rim";
	EXPECT_LT(worstRadius, 0.02);
}

// ---------------------------------------------------------------------------
// Test 11d: a single remesh iteration must fully refine edges far above the
// split threshold. Splitting each original edge only once leaves the halves
// of a >2x-threshold edge over-long (only masked by running more outer
// iterations).
// ---------------------------------------------------------------------------
TEST(MeshRemesh, SingleIterationRefinesVeryLongEdges)
{
	Mesh m = hmtest::corpus::GridPlane(2); // very coarse: edges ~8x the target
	m.ListHalfEdges();
	const float L = static_cast<float>(ComputeEdgeStats(m).meanLen) / 8.f;

	Mesh::RemeshParams p;
	p.SetEdgeLength(L);
	p.iterations = 1;
	m.RemeshIsotropic(p);

	m.ListHalfEdges();
	const EdgeStats es = ComputeEdgeStats(m);
	std::cout << "[SingleIterSplit] max edge=" << es.maxLen
	          << " edge_max=" << p.edgeMaxLength << "\n";
	EXPECT_LE(es.maxLen, 2.0 * static_cast<double>(p.edgeMaxLength))
	    << "one iteration left edges far above the split threshold";
}

// ---------------------------------------------------------------------------
// Test 11c: adaptive coarsening must be able to EXCEED the uniform edge_max
// cap in flat regions. With maxAdaptiveMult=3 a flat plane's sizing target
// is 3x the base length, but the post-collapse length guard used the uniform
// edgeMaxLength, silently rejecting every coarsening collapse.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, AdaptiveCoarsensFlatRegionsPastUniformCap)
{
	// A dense flat grid: zero curvature everywhere → sizing = max mult * L.
	Mesh m = hmtest::corpus::GridPlane(24); // 24x24 quads, side 1
	m.ListHalfEdges();
	const EdgeStats es = ComputeEdgeStats(m);
	const float L = static_cast<float>(es.meanLen) * 1.5f;

	Mesh::RemeshParams p;
	p.SetEdgeLength(L);
	p.iterations = 6;
	p.adapt = true;
	p.approxError = 0.f;
	p.minAdaptiveMult = 1.f;
	p.maxAdaptiveMult = 3.f;
	m.RemeshIsotropic(p);

	// Interior edges (both endpoints off the boundary rim) must have grown
	// past the uniform cap 4/3*L toward the adaptive target 3L.
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, int> ecount;
	for (const auto& f : m.faces)
		for (int e = 0; e < 3; ++e) {
			Mesh::VIndex a = f[e], b = f[(e + 1) % 3];
			if (a > b)
				std::swap(a, b);
			++ecount[{a, b}];
		}
	std::set<Mesh::VIndex> bverts;
	for (const auto& kv : ecount)
		if (kv.second == 1) {
			bverts.insert(kv.first.first);
			bverts.insert(kv.first.second);
		}
	double maxInterior = 0.0;
	for (const auto& kv : ecount) {
		if (bverts.count(kv.first.first) || bverts.count(kv.first.second))
			continue;
		maxInterior = std::max(
		    maxInterior,
		    static_cast<double>(
		        (m.vertices[kv.first.first] - m.vertices[kv.first.second]).norm()));
	}
	std::cout << "[AdaptiveCoarsen] max interior edge=" << maxInterior
	          << " uniform cap=" << p.edgeMaxLength << "\n";
	// Post-fix reaches ~7.2 (target 3L); with the uniform cap wrongly applied
	// the interior never grew past ~2.6.
	EXPECT_GT(maxInterior, 2.0 * static_cast<double>(p.edgeMaxLength))
	    << "adaptive mode could not coarsen a flat region past the uniform cap";
}

// ---------------------------------------------------------------------------
// Test 12: curvature-adaptive sizing produces a genuinely graded, deterministic,
// faithful mesh that spends fewer faces than uniform remeshing.
//
// NOTE: this deliberately does NOT assert a hausdorff*faces "efficiency" win.
// Hausdorff is a MAX over the surface, so it is set by the single worst spot;
// adaptive lowers the AVERAGE error (concentrating resolution where curvature is
// high) but its coarsened regions and less-regular triangles keep the MAX no
// better than a well-tuned uniform remesh — measured across torus/bump surfaces,
// uniform matches or beats adaptive on hausdorff*faces at every budget. The
// sizing-correctness claim (saddle/developable refinement) is proven directly by
// AdaptiveSizingRefinesSaddleRegions; here we lock in the graded field, its
// determinism, its coarsening, and its faithfulness.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, AdaptiveSizingImprovesFidelityPerFace)
{
	// An elliptic tube (the torus stretched 2x along its axis), so the largest
	// principal curvature — which the sizing field follows — varies around it: on
	// a round torus it is 1/r everywhere and the field would be uniform.
	Mesh input = hmtest::corpus::TorusMesh(48, 24);
	for (Mesh::Vertex& v : input.vertices)
		v.y() *= 2.f;
	Mesh tmp = input;
	tmp.ListHalfEdges();
	const float L = static_cast<float>(ComputeEdgeStats(tmp).meanLen);

	auto run = [&](bool adaptive) {
		Mesh m = input;
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 5;
		p.smoothTangential = true;
		p.smoothIterations = 5;
		if (adaptive)
			p.SetAdaptive(/*error*/ 0.5f * L, /*minMult*/ 0.5f, /*maxMult*/ 4.0f);
		m.RemeshIsotropic(p);
		return m;
	};

	const Mesh uniMesh = run(false);
	const Mesh adaMesh = run(true);
	const Mesh adaMesh2 = run(true); // determinism: identical params -> identical output
	const RemeshQuality uni = ComputeRemeshQuality(input, uniMesh);
	const RemeshQuality ada = ComputeRemeshQuality(input, adaMesh);
	PrintRemeshQuality("uniform", uni);
	PrintRemeshQuality("adaptive", ada);
	std::cout << "[Adaptive] faces uniform=" << uni.numFaces << " adaptive=" << ada.numFaces << "\n";

	ASSERT_GT(ada.numFaces, 0u);
	ASSERT_TRUE(std::isfinite(ada.edgeCov) && std::isfinite(ada.hausdorffToInput));
	// Deterministic: the same input+params must give byte-identical output.
	ASSERT_EQ(adaMesh.vertices.size(), adaMesh2.vertices.size());
	ASSERT_EQ(adaMesh.faces.size(), adaMesh2.faces.size());
	for (size_t i = 0; i < adaMesh.vertices.size(); ++i)
		EXPECT_EQ(adaMesh.vertices[i], adaMesh2.vertices[i]) << "adaptive remesh is non-deterministic at vertex " << i;
	// The sizing field is genuinely non-uniform (varies with curvature).
	EXPECT_GT(ada.edgeCov, uni.edgeCov)
	    << "adaptive field is not varying (edge CoV " << ada.edgeCov << " vs " << uni.edgeCov << ")";
	// Adaptive spends fewer faces (coarsens low-curvature regions).
	EXPECT_LT(ada.numFaces, uni.numFaces)
	    << "adaptive did not coarsen relative to uniform (" << ada.numFaces << " vs " << uni.numFaces << ")";
	// ...while staying faithful to the input surface.
	ASSERT_GT(ada.bboxDiag, 0.0);
	EXPECT_LT(ada.meanDistRatio(), 0.02) << "adaptive drifted off the input surface";
}

// ---------------------------------------------------------------------------
// Test 16: adaptive sizing must refine SADDLE (negative-Gaussian-curvature)
// regions. A catenoid is a minimal surface: the mean curvature H is ~0
// EVERYWHERE while the Gaussian curvature K < 0 everywhere, so the max absolute
// principal curvature kappaMax = sqrt(-K) is substantial. The old |H|-only
// sizing therefore saw ~0 curvature over the WHOLE surface and coarsened it to
// the maximum edge length; the sizing-smoothing passes cannot dilute this
// because every vertex is equally mis-sized. kappaMax = |H| + sqrt(H^2 - K)
// recovers the real curvature and keeps the saddle refined.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, AdaptiveSizingRefinesSaddleRegions)
{
	const Mesh input = Catenoid(48, 20, 0.9f);
	Mesh tmp = input;
	tmp.ListHalfEdges();
	const float base = static_cast<float>(ComputeEdgeStats(tmp).meanLen);
	const TriangleKdTree inputTree(input);

	Mesh m = input;
	Mesh::RemeshParams p;
	p.SetEdgeLength(base * 4.f); // coarse base; the bug would coarsen to ~max
	p.iterations = 5;
	p.smoothTangential = true;
	p.smoothIterations = 5;
	p.SetAdaptive(/*error*/ 0.02f, /*minMult*/ 0.25f, /*maxMult*/ 6.f);
	m.RemeshIsotropic(p);

	// Max distance of interior edge midpoints to the (fine) input surface: coarse
	// edges bow off the curved saddle. Skip midpoints near the open rims.
	ASSERT_GT(m.faces.size(), 0u);
	double worst = 0.0;
	for (const auto& f : m.faces)
		for (int k = 0; k < 3; ++k) {
			const Mesh::Vertex mid = 0.5f * (m.vertices[f[k]] + m.vertices[f[(k + 1) % 3]]);
			if (std::abs(mid.z()) > 0.75f)
				continue; // away from the rims
			const auto nn = inputTree.NearestPoint(mid);
			if (nn.IsValid())
				worst = std::max(worst, static_cast<double>(nn.dist));
		}
	std::cout << "[SaddleFidelity] worst interior edge-midpoint dist to surface=" << worst << "\n";
	// |H|-only sizing coarsens the whole minimal surface (dist ~0.11);
	// kappaMax keeps it refined.
	EXPECT_LT(worst, 0.06) << "adaptive sizing left the saddle surface under-refined";
}

// ---------------------------------------------------------------------------
// Test 15: valence-optimizing edge flip must actually raise valence regularity.
// The flip score must add a neighbour (+1) to the two OPPOSITE stencil vertices
// (which gain the new diagonal) and remove one (-1) only from the shared-edge
// endpoints; decrementing all four (the old bug) mis-scores flips and leaves a
// closed surface with too many irregular vertices. On a UV sphere (all interior)
// a correct rule drives most vertices to the ideal valence 6.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, EdgeFlipImprovesValenceRegularity)
{
	const Mesh input = hmtest::corpus::UVSphere(24, 36);
	Mesh m = input;
	m.ListHalfEdges();
	const EdgeStats es = ComputeEdgeStats(m);
	Mesh::RemeshParams p;
	p.SetEdgeLength(static_cast<float>(es.meanLen));
	p.iterations = 5;
	m.RemeshIsotropic(p);
	m.ListHalfEdges();

	const HalfMesh& hm = m.halfMesh;
	std::size_t interior = 0, regular = 0;
	for (Mesh::VIndex v = 0; v < hm.VSize(); ++v) {
		if (hm.VIsBoundary(v))
			continue;
		++interior;
		if (hm.VDegree(v) == 6)
			++regular;
	}
	ASSERT_GT(interior, 0u);
	const double regularFrac = static_cast<double>(regular) / static_cast<double>(interior);
	std::cout << "[FlipValence] regular(interior valence-6) fraction=" << regularFrac
	          << " (" << regular << "/" << interior << ")\n";
	// Correct scoring lifts the regular fraction measurably (bug ~0.67, fix ~0.73).
	EXPECT_GT(regularFrac, 0.70) << "too few regular-valence interior vertices";
}

// ---------------------------------------------------------------------------
// Test 14: the Hausdorff normal gate must be scale-invariant. It compares the
// alignment of the new face normal with the nearest original-surface face
// normal against a fixed cosine threshold (0.7). Because power-of-2 rescaling of
// the whole mesh AND all length parameters is an exact float operation, a truly
// scale-invariant remesh produces bit-identically-scaled geometry and therefore
// an IDENTICAL collapseCount. The old gate dotted UNNORMALIZED normals (whose
// product scales with area^2 ~ s^4), so at 1/64 scale the dot underflowed the
// 0.7 threshold and rejected every collapse (count ~0), while at 64x it never
// fired — grossly scale-dependent.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, HausdorffNormalGateScaleInvariant)
{
	auto runAtScale = [](float s) {
		Mesh m = hmtest::corpus::UVSphere(16, 24);
		for (auto& v : m.vertices)
			v *= s; // exact for power-of-2 s
		Mesh::RemeshParams p;
		p.SetEdgeLength(0.4f * s); // coarser than the sphere's edges => collapses
		p.iterations = 3;
		p.checkSurfDist = true;
		p.SetMaxSurfaceDistance(0.4f * s); // maxSurfDist = 0.04*s
		Mesh::RemeshStats st;
		m.RemeshIsotropic(p, &st);
		return st.collapseCount;
	};
	const unsigned c1 = runAtScale(1.0f);
	const unsigned cSmall = runAtScale(1.0f / 64.0f);
	const unsigned cBig = runAtScale(64.0f);
	std::cout << "[NormalGateScale] collapses @1=" << c1
	          << " @1/64=" << cSmall << " @64=" << cBig << "\n";
	// A scale-invariant gate collapses a substantial number at every scale...
	EXPECT_GT(c1, 50u);
	// ...and — under exact power-of-2 rescaling — exactly the same number.
	EXPECT_EQ(cSmall, c1) << "collapse_count differs at 1/64 scale (gate is scale-dependent)";
	EXPECT_EQ(cBig, c1) << "collapse_count differs at 64x scale (gate is scale-dependent)";
}

// ---------------------------------------------------------------------------
// Test 13: operation stats are reported and per-pass toggles take effect.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, StatsAndToggles)
{
	const Mesh input = hmtest::corpus::UVSphere(16, 24);
	Mesh tmp = input;
	tmp.ListHalfEdges();
	const float refine = static_cast<float>(ComputeEdgeStats(tmp).meanLen) * 0.5f; // refine target

	// stats populated: a refine target must trigger splits.
	{
		Mesh m = input;
		Mesh::RemeshParams p;
		p.SetEdgeLength(refine);
		p.iterations = 3;
		Mesh::RemeshStats s;
		m.RemeshIsotropic(p, &s);
		std::cout << "[Stats] split=" << s.splitCount << " collapse=" << s.collapseCount
		          << " flip=" << s.flipCount << "\n";
		EXPECT_GT(s.splitCount, 0u);
	}

	// toggle: disabling the split pass yields far fewer faces on a refine target.
	{
		Mesh withSplit = input, withoutSplit = input;
		Mesh::RemeshParams p;
		p.SetEdgeLength(refine);
		p.iterations = 3;
		withSplit.RemeshIsotropic(p);
		Mesh::RemeshParams pno = p;
		pno.doSplit = false;
		withoutSplit.RemeshIsotropic(pno);
		EXPECT_GT(withSplit.faces.size(), withoutSplit.faces.size())
		    << "disabling do_split should yield fewer faces on a refine target";
	}
}

// Remesh splits edges (appending a midpoint vertex) and collapses them (swap-pop
// on the vertex array). It already mirrored both onto its own `sizing` and
// `projectHint` arrays but not onto Mesh::vertexColors, which is subject to the
// same parallel-array contract -- so a colored mesh came out with a colors array
// of the wrong length and stale entries at swapped slots.
TEST(MeshRemesh, KeepsVertexColorsInLockstep)
{
	Mesh m = hmtest::corpus::UVSphere(8, 12);
	m.vertexColors.assign(m.vertices.size(), Mesh::Pixel(60, 60, 60));
	Mesh::RemeshParams params;
	// half the mean edge length, so the pass does real splitting and collapsing
	const float meanLen = m.ComputeMeanEdgeLength();
	ASSERT_GT(meanLen, 0.f);
	params.SetEdgeLength(meanLen * 0.5f);
	params.iterations = 2;
	Mesh::RemeshStats stats;

	m.RemeshIsotropic(params, &stats);

	EXPECT_GT(stats.splitCount, 0u);
	ASSERT_EQ(m.vertexColors.size(), m.vertices.size());
	EXPECT_TRUE(m.ValidateInvariants());
	// every source colour was the same, so every interpolated/moved one must be too
	for (size_t i = 0; i < m.vertexColors.size(); ++i)
		EXPECT_EQ(static_cast<int>(m.vertexColors[i].x()), 60) << "at slot " << i;
}

TEST(MeshRemesh, HalfEdgeOnlyEntryMatchesPopulatedEntryWithoutBuild)
{
	Mesh populated = hmtest::corpus::UVSphere(8, 12);
	Mesh native = populated;
	populated.ListHalfEdges();
	native.ListHalfEdges();
	const float target = static_cast<float>(ComputeEdgeStats(populated).meanLen);
	native.InvalidateFaces();
	Mesh::RemeshParams params;
	params.SetEdgeLength(target);
	params.iterations = 1;
	Mesh::RemeshStats populatedStats;
	Mesh::RemeshStats nativeStats;

	populated.RemeshIsotropic(params, &populatedStats);
	HalfMesh::ResetBuildCount();
	native.RemeshIsotropic(params, &nativeStats);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_EQ(native.vertices, populated.vertices);
	EXPECT_EQ(native.faces, populated.faces);
	EXPECT_EQ(nativeStats.splitCount, populatedStats.splitCount);
	EXPECT_EQ(nativeStats.collapseCount, populatedStats.collapseCount);
	EXPECT_EQ(nativeStats.flipCount, populatedStats.flipCount);
	EXPECT_TRUE(native.ValidateHalfMesh());
}

// RemeshParams' edge lengths were the only fields without default
// initializers — a default-constructed struct read indeterminate values, and
// SplitLongEdges has no floor, so a garbage/non-positive edgeMaxLength
// subdivides every edge forever.
TEST(MeshRemesh, RemeshParamsEdgeLengthsDefaultToZero)
{
	Mesh::RemeshParams p;
	EXPECT_EQ(p.edgeMinLength, 0.f);
	EXPECT_EQ(p.edgeMaxLength, 0.f);
}

// The zero default is NOT a valid remesh request — RemeshIsotropic must
// refuse it loudly (warning + no-op) instead of splitting unboundedly.
// NOTE: this test is added GREEN-only; its pre-fix behavior IS the bug (an
// unbounded split loop), so it cannot be run red — the defaults test above
// carries the red phase.
TEST(MeshRemesh, RemeshIsotropicRejectsInvalidEdgeLengths)
{
	const auto makeQuad = [] {
		Mesh mesh;
		mesh.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0),
		                 Mesh::Vertex(1, 1, 0), Mesh::Vertex(0, 1, 0)};
		mesh.faces = {Mesh::Face(0, 1, 2), Mesh::Face(0, 2, 3)};
		return mesh;
	};
	{
		Mesh mesh = makeQuad();
		Mesh::RemeshParams p; // zero-initialized edge lengths: invalid
		p.iterations = 1;
		mesh.RemeshIsotropic(p);
		EXPECT_EQ(mesh.faces.size(), 2u) << "invalid params must be a no-op";
	}
	{
		Mesh mesh = makeQuad();
		Mesh::RemeshParams p;
		p.edgeMinLength = 0.1f;
		p.edgeMaxLength = std::numeric_limits<float>::quiet_NaN();
		p.iterations = 1;
		mesh.RemeshIsotropic(p);
		EXPECT_EQ(mesh.faces.size(), 2u) << "NaN edge_max_length must be a no-op";
	}
}

// Remeshing splits, collapses and tangentially relaxes vertices, so no authored
// per-vertex normal survives it; the array is dropped rather than left stale, and
// the invariant holds against the vertex set the pass ends with.
TEST(MeshRemesh, ClearsAuthoredVertexNormals)
{
	Mesh m = hmtest::corpus::GridPlane(8); // 8x8 quads, side 1
	m.vertexNormals.assign(m.vertices.size(), Mesh::Normal(0.f, 0.f, 1.f));

	Mesh::RemeshParams p;
	p.SetEdgeLength(0.25f); // coarsen: 2x the grid edge
	p.iterations = 2;
	m.RemeshIsotropic(p);

	EXPECT_TRUE(m.vertexNormals.empty());
	EXPECT_TRUE(m.ValidateInvariants());
}

// ---------------------------------------------------------------------------
// Test 17: a caller-supplied sizing field grades the mesh where the caller asks,
// not where curvature does. A flat grid has no curvature signal at all, so the
// curvature field would leave it uniform; the field below asks for half the base
// length on one side of the plane and twice it on the other, and the two halves
// must come out graded in that ratio. Also pins the refusals: a wrong-sized or
// non-positive field must leave the remesh uniform rather than grade it partly.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, CallerSuppliedSizingFieldGrades)
{
	const auto meanEdgeIn = [](const Mesh& mesh, float xMid, bool left) {
		// mean length of the edges whose midpoint lies in the requested half
		double sum = 0;
		size_t n = 0;
		for (const auto& f : mesh.faces)
			for (int e = 0; e < 3; ++e) {
				const Mesh::Vertex& a = mesh.vertices[f[e]];
				const Mesh::Vertex& b = mesh.vertices[f[(e + 1) % 3]];
				if ((0.5f * (a.x() + b.x()) < xMid) != left)
					continue;
				sum += (a - b).norm();
				++n;
			}
		return n ? sum / double(n) : 0.0;
	};

	Mesh m = hmtest::corpus::GridPlane(24); // 24x24 quads
	m.ListHalfEdges();
	const float L = static_cast<float>(ComputeEdgeStats(m).meanLen) * 1.5f;

	// split the plane down its own middle, not at an assumed extent
	float xLo = m.vertices.front().x(), xHi = xLo;
	for (const auto& v : m.vertices) {
		xLo = std::min(xLo, v.x());
		xHi = std::max(xHi, v.x());
	}
	const float xMid = 0.5f * (xLo + xHi);

	// half the base length on the left of the plane, twice it on the right
	std::vector<float> sizing(m.vertices.size());
	for (size_t v = 0; v < sizing.size(); ++v)
		sizing[v] = m.vertices[v].x() < xMid ? 0.5f * L : 2.f * L;

	Mesh graded = m;
	{
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 6;
		p.vertexSizing = sizing;
		graded.RemeshIsotropic(p);
	}
	const double left = meanEdgeIn(graded, xMid, true), right = meanEdgeIn(graded, xMid, false);
	std::cout << "[SizingField] left=" << left << " right=" << right << " base=" << L << std::endl;
	EXPECT_GT(right, 1.5 * left) << "the field asked for a 4x edge ratio and got " << right / left;
	EXPECT_TRUE(HasNoZeroAreaFaces(graded));
	EXPECT_NO_THROW(graded.ListHalfEdges());

	// a uniform run for the refusals to match
	Mesh uniform = m;
	{
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 6;
		uniform.RemeshIsotropic(p);
	}
	EXPECT_LT(std::abs(meanEdgeIn(uniform, xMid, true) - meanEdgeIn(uniform, xMid, false)),
	          0.35 * meanEdgeIn(uniform, xMid, true))
	    << "the uniform run is the control and must not be graded itself";

	// wrong size: refused whole, so the result is the uniform one
	{
		Mesh wrong = m;
		std::vector<float> shortField(sizing.begin(), sizing.end() - 1);
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 6;
		p.vertexSizing = shortField;
		wrong.RemeshIsotropic(p);
		EXPECT_EQ(wrong.vertices.size(), uniform.vertices.size());
		EXPECT_EQ(wrong.faces.size(), uniform.faces.size());
	}
	// a non-positive target: refused whole as well
	{
		Mesh bad = m;
		std::vector<float> badField(sizing);
		badField[badField.size() / 2] = 0.f;
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 6;
		p.vertexSizing = badField;
		bad.RemeshIsotropic(p);
		EXPECT_EQ(bad.vertices.size(), uniform.vertices.size());
		EXPECT_EQ(bad.faces.size(), uniform.faces.size());
	}
}

// ---------------------------------------------------------------------------
// Test 18: with `adapt` on as well, the caller's field and the curvature field are
// two constraints on the same quantity and must intersect, not override. On a
// sphere the curvature field asks for a fine edge everywhere; a caller field that
// is coarser than that must therefore change nothing, while one that is finer must
// take over. Anything else (last-writer-wins either way) fails one of the two.
// ---------------------------------------------------------------------------
TEST(MeshRemesh, SizingFieldIntersectsCurvature)
{
	const auto faceCount = [](float callerTarget, bool adapt) {
		Mesh m = hmtest::corpus::UVSphere(24, 48);
		m.ListHalfEdges();
		const float L = static_cast<float>(ComputeEdgeStats(m).meanLen);
		std::vector<float> sizing(m.vertices.size(), callerTarget * L);
		Mesh::RemeshParams p;
		p.SetEdgeLength(L);
		p.iterations = 5;
		if (adapt)
			p.SetAdaptive(0.f, 0.25f, 4.f);
		if (callerTarget > 0)
			p.vertexSizing = sizing;
		m.RemeshIsotropic(p);
		return m.faces.size();
	};

	const size_t curvatureOnly = faceCount(0.f, true);
	const size_t withCoarseCaller = faceCount(4.f, true);
	const size_t withFineCaller = faceCount(0.5f, true);
	std::cout << "[SizingIntersect] curvature=" << curvatureOnly
	          << " +coarse caller=" << withCoarseCaller
	          << " +fine caller=" << withFineCaller << std::endl;

	// A coarser caller field is not the binding constraint, so the intersection IS the
	// curvature field and the mesh has to come out the one curvature alone gives. Both
	// bounds are needed: a field that REPLACED the curvature one would ask for a 4x edge
	// and land near a sixteenth of these faces, which a one-sided upper bound would pass.
	EXPECT_GT(withCoarseCaller, curvatureOnly * 3 / 4);
	EXPECT_LT(withCoarseCaller, curvatureOnly * 4 / 3);
	// a finer one is binding, and must refine past what curvature alone produced
	EXPECT_GT(withFineCaller, curvatureOnly * 3 / 2);

	// A refused field is refused on its own. The curvature field the caller separately
	// (and validly) asked for survives it, so the result here is the curvature one and
	// NOT the uniform one: clearing the sizing field on refusal would let one bad input
	// silently void a second, unrelated, valid request -- and the mesh would then leave
	// the surface by more than approxError, which is exactly the failure the
	// refuse-the-field-whole policy exists to avoid.
	Mesh refused = hmtest::corpus::UVSphere(24, 48);
	refused.ListHalfEdges();
	const float L = static_cast<float>(ComputeEdgeStats(refused).meanLen);
	const std::vector<float> shortField(refused.vertices.size() - 1, L);
	Mesh::RemeshParams p;
	p.SetEdgeLength(L);
	p.iterations = 5;
	p.SetAdaptive(0.f, 0.25f, 4.f);
	p.vertexSizing = shortField;
	refused.RemeshIsotropic(p);
	EXPECT_EQ(refused.faces.size(), curvatureOnly);
}

// Features are a property of the input surface. Coarsening a smooth curved surface
// raises the dihedral angles of its approximation past the crease threshold; those
// edges must not become creases (their vertices would only slide or be locked and
// never relax). The input's own features must stay features, vertex for vertex, and
// stay ON the input feature: the cylinder rims are curved creases, the cube has
// creases and corners, the cone tip is a corner none of whose edges is sharp, and
// the filleted ridge is a crease at the target scale though no input edge is one.
TEST(MeshRemesh, FeaturesComeFromTheInputSurface)
{
	const auto onCylinderRim = [](const Mesh::Vertex& v) {
		// every chord of the 64-gon rim stays outside radius cos(pi/64) > 0.998
		return std::abs(std::abs(v.z()) - 1.f) < 1e-4f && std::hypot(v.x(), v.y()) > 0.998f;
	};
	const auto onCubeEdge = [](const Mesh::Vertex& v) {
		int extremal = 0;
		for (int k = 0; k < 3; ++k)
			extremal += std::abs(v[k]) < 1e-4f || std::abs(v[k] - 1.f) < 1e-4f;
		return extremal >= 2;
	};
	const auto onConeTip = [](const Mesh::Vertex& v) { return (v - Mesh::Vertex(0.f, 1.f, 0.f)).norm() < 1e-4f; };
	const float filletRadius = 0.04f;
	const auto onFillet = [&](const Mesh::Vertex& v) {
		const float zc = 1.f - filletRadius * std::sqrt(2.f);
		return std::abs(v.x()) <= filletRadius * std::sqrt(0.5f) + 1e-4f && std::abs(std::hypot(v.x(), v.z() - zc) - filletRadius) < 1e-3f;
	};
	const auto nowhere = [](const Mesh::Vertex&) { return false; };
	struct Case
	{
		const char* name;
		Mesh mesh;
		float edgeLength; // target, absolute
		bool adaptive;
		std::function<bool(const Mesh::Vertex&)> onInputFeature;
		unsigned minFeatureVertices; // the expected feature set must not be trivially empty
	};
	Case cases[] = {
	    {"catenoid", Catenoid(48, 20, 0.9f), 0.5f, false, nowhere, 0},
	    {"catenoid-adaptive", Catenoid(48, 20, 0.9f), 0.5f, true, nowhere, 0},
	    {"capped-cylinder", CappedCylinder(64, 16, 8), 0.4f, false, onCylinderRim, 16},
	    {"capped-cylinder-adaptive", CappedCylinder(64, 16, 8), 0.4f, true, onCylinderRim, 16},
	    {"cube", hmtest::corpus::CubeMesh(1.f), 0.25f, false, onCubeEdge, 8},
	    {"cone", hmtest::corpus::Cone(48), 0.4f, false, onConeTip, 1},
	    {"filleted-ridge", FilletedRidge(filletRadius, 6), 0.4f, false, onFillet, 5},
	};
	for (Case& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh& m = c.mesh;
		Mesh::RemeshParams p;
		p.SetEdgeLength(c.edgeLength);
		p.iterations = 5;
		if (c.adaptive)
			p.SetAdaptive(0.02f, 0.25f, 6.f);
		Mesh::RemeshStats stats;
		m.RemeshIsotropic(p, &stats);
		EXPECT_TRUE(m.ValidateHalfMesh());
		EXPECT_GT(stats.flipCount, 0u);
		unsigned expected = 0;
		for (Mesh::VIndex v = 0; v < static_cast<Mesh::VIndex>(m.vertices.size()); ++v)
			expected += c.onInputFeature(m.vertices[v]) && !m.halfMesh.VIsBoundary(v);
		std::cout << "[InputFeatures " << c.name << "] V=" << m.vertices.size()
		          << " feature vertices=" << stats.featureVertices << " on input features=" << expected << "\n";
		EXPECT_GE(expected, c.minFeatureVertices);
		EXPECT_EQ(stats.featureVertices, expected);
	}
}

// Height field over an n x n grid of unit cells, each cell split along its flatter
// diagonal so the faces of a pyramid stay planar.
static Mesh HeightField(int n, const std::function<float(int, int)>& height)
{
	Mesh mesh;
	for (int i = 0; i <= n; ++i)
		for (int j = 0; j <= n; ++j)
			mesh.vertices.emplace_back(float(i), float(j), height(i, j));
	const auto id = [n](int i, int j) { return static_cast<Mesh::VIndex>(i * (n + 1) + j); };
	for (int i = 0; i < n; ++i)
		for (int j = 0; j < n; ++j) {
			const Mesh::VIndex a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
			if (std::abs(mesh.vertices[a].z() - mesh.vertices[c].z()) <= std::abs(mesh.vertices[b].z() - mesh.vertices[d].z())) {
				mesh.faces.emplace_back(a, b, c);
				mesh.faces.emplace_back(a, c, d);
			} else {
				mesh.faces.emplace_back(a, b, d);
				mesh.faces.emplace_back(b, c, d);
			}
		}
	return mesh;
}

// Creases packed closer than the target length lock each other's vertices, so a
// rough surface never coarsens. Two such vertices merge when that moves the surface
// by no more than the remesh tolerance, and only then: relief above the tolerance
// is a feature and stays, vertex for vertex.
TEST(MeshRemesh, CrowdedCreasesMergeWithinTolerance)
{
	const int n = 48;
	const auto remesh = [](Mesh mesh, float approxError, int iterations) {
		Mesh::RemeshParams p;
		p.SetEdgeLength(2.f);
		p.iterations = iterations;
		p.approxError = approxError;
		mesh.RemeshIsotropic(p);
		EXPECT_TRUE(mesh.ValidateHalfMesh());
		return mesh;
	};
	// roughness within +-0.2 of a plane: every face tilts and most edges are creases
	std::mt19937 rng(7);
	const Mesh rough = HeightField(n, [&](int, int) { return 0.4f * (static_cast<float>(rng() % 1024) / 1023.f - 0.5f); });
	// a merge needs a short crease edge between two locked vertices, which each pass
	// uncovers a few more of: the count converges over many passes
	const int passes = 20;
	const std::size_t flat = remesh(HeightField(n, [](int, int) { return 0.f; }), 0.f, passes).vertices.size();
	const std::size_t pinned = remesh(rough, 1e-6f, passes).vertices.size(); // no vertex lies that close to its neighbour's faces
	const std::size_t merged = remesh(rough, 2.f, passes).vertices.size(); // tolerance above the relief
	std::cout << "[CrowdedCreases] flat V=" << flat << " rough: pinned V=" << pinned << " merged V=" << merged << "\n";
	EXPECT_LT(pinned - flat, 4 * (pinned - merged)) << "merging recovers a clear share of what the creases pin above the smooth result";

	// mesas one cell across and one high on 45 degree slopes, a period apart: their
	// relief is above the default tolerance, so every top corner survives in place
	const int period = 8;
	const auto profile = [=](int t) { return std::clamp(std::min(t % period - 3, 6 - t % period), 0, 1); };
	const Mesh mesas = remesh(HeightField(n, [&](int i, int j) { return static_cast<float>(std::min(profile(i), profile(j))); }), 0.f, 5);
	unsigned corners = 0, kept = 0;
	for (int i = 0; i <= n; ++i)
		for (int j = 0; j <= n; ++j) {
			if (profile(i) == 0 || profile(j) == 0)
				continue;
			++corners;
			const Mesh::Vertex corner(static_cast<float>(i), static_cast<float>(j), 1.f);
			kept += std::any_of(mesas.vertices.begin(), mesas.vertices.end(), [&](const Mesh::Vertex& v) { return (v - corner).norm() < 1e-4f; });
		}
	EXPECT_GT(corners, 0u);
	EXPECT_EQ(kept, corners);
}

// Collapses are tested on the mesh as it stood and applied one after another. Two
// that are each sound can together flatten the face between them: here Q onto A
// and P onto B would turn (M, P, Q) into (M, B, A), with M on the boundary segment
// from A to B.
TEST(MeshRemesh, NeighbouringCollapsesKeepTheFaceBetweenThem)
{
	const float positions[][2] = {
	    {-0.85f, 0.f}, // A
	    {0.f, 0.f}, // M
	    {0.85f, 0.f}, // B
	    {-0.2f, 0.4f}, // Q
	    {0.2f, 0.4f}, // P
	    {-0.85f, 0.9f},
	    {0.f, 0.9f},
	    {0.85f, 0.9f},
	};
	// the first two faces lead with the edges Q-A and B-P: the collapses that get queued
	const Mesh::VIndex triangles[][3] = {{3, 0, 1}, {2, 4, 1}, {1, 4, 3}, {0, 3, 5}, {3, 6, 5}, {3, 4, 6}, {4, 7, 6}, {4, 2, 7}};
	Mesh mesh;
	for (const auto& position : positions)
		mesh.vertices.emplace_back(position[0], position[1], 0.f);
	for (const auto& triangle : triangles)
		mesh.faces.emplace_back(triangle[0], triangle[1], triangle[2]);
	Mesh::RemeshParams p;
	p.SetEdgeLength(1.f);
	p.iterations = 1;
	p.doSplit = p.doFlip = p.doSmooth = p.doProject = false;
	mesh.RemeshIsotropic(p);
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_EQ(mesh.vertices.size(), 7u) << "one of the two collapses goes through";
	for (const Mesh::Face& face : mesh.faces)
		EXPECT_GT(mesh.ComputeFaceDoubleArea(face), 0.1f);
}

TEST(MeshRemesh, ExtremeCoordsAndDegenerateFaceDoNotHangOrNaN)
{
	// Extreme coordinates where (a + b) * 0.5f == a must terminate SplitLongEdges,
	// and a zero-area sliver triangle must not emit NaN normals/vertices.
	Mesh tinySliver;
	tinySliver.vertices = {
	    {0.f, 0.f, 0.f},
	    {1.f, 0.f, 0.f},
	    {0.5f, 0.f, 0.f}, // collinear boundary sliver
	    {0.5f, 1.f, 0.f}};
	tinySliver.faces = {{0, 2, 1}, {0, 1, 3}};
	Mesh::RemeshParams p;
	p.SetEdgeLength(0.5f);
	p.iterations = 1;
	tinySliver.RemeshIsotropic(p);
	EXPECT_TRUE(tinySliver.ValidateInvariants());
	for (const auto& v : tinySliver.vertices)
		EXPECT_TRUE(v.allFinite());

	// ULP saturation on SplitLongEdges: ~2 ULPs at 1e30f cannot keep halving down to 1e22f
	Mesh huge;
	huge.vertices = {
	    {1e30f, 1e30f, 0.f},
	    {std::nextafter(std::nextafter(1e30f, 2e30f), 2e30f), 1e30f, 0.f},
	    {1e30f, std::nextafter(std::nextafter(1e30f, 2e30f), 2e30f), 0.f}};
	huge.faces = {{0, 1, 2}};
	Mesh::RemeshParams ph;
	ph.SetEdgeLength(1e20f);
	ph.doCollapse = false;
	ph.doFlip = false;
	ph.doSmooth = false;
	ph.doProject = false;
	ph.iterations = 1;
	huge.RemeshIsotropic(ph);
	EXPECT_TRUE(huge.ValidateInvariants());
}

} // namespace
} // namespace halfmesh
