/*
* MeshSimplifyTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for MeshSimplify.cpp:
//   Mesh::Simplify — QEM edge-collapse decimation
//   + RoundCast semantics tests (halfmesh/Util/Maths.h)
//
// Tests:
//   1. RoundCast semantics (as documented in halfmesh/Util/Maths.h)
//   2. Simplify(0.5f) on tests/data/mesh.ply — ~50% face reduction, validity, bbox
//   3. Simplify(0.25f) on tests/data/mesh.ply — ~25% face reduction (monotone)
//   4. One-sided Hausdorff via TriangleKdTree: decimated verts close to orig surface
//   5. Tiny inline grid mesh — runs and reduces faces

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/TriangleBVH.h>
#include <halfmesh/TriangleKDTree.h>
#include <halfmesh/Util/Maths.h>

#include <gtest/gtest.h>

#ifdef HALFMESH_CUDA
	#include <cuda_runtime.h>
#endif

#include "Corpus.h"
#include "Metrics.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <random>
#include <set>
#include <string>
#include <chrono>
#include <cmath>
#include <numbers>
#include <vector>

using halfmesh::RoundCast;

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
// Helper: build a small 2x2 grid of quads split into triangles (8 triangles)
//   Vertices: 3x3 = 9 vertices, faces: 8 triangles
// ---------------------------------------------------------------------------
static Mesh MakeGrid3x3()
{
	Mesh m;
	// 3x3 grid of vertices at z=0
	m.vertices.resize(9);
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c)
			m.vertices[r * 3 + c] = Mesh::Vertex(float(c), float(r), 0.f);
	// 2x2 grid of quads, each split into 2 triangles
	// quad (r,c) top-left corner has vertex idx r*3+c
	for (int r = 0; r < 2; ++r) {
		for (int c = 0; c < 2; ++c) {
			const Mesh::VIndex v00 = r * 3 + c;
			const Mesh::VIndex v10 = (r + 1) * 3 + c;
			const Mesh::VIndex v01 = r * 3 + (c + 1);
			const Mesh::VIndex v11 = (r + 1) * 3 + (c + 1);
			m.faces.push_back({v00, v11, v01});
			m.faces.push_back({v00, v10, v11});
		}
	}
	return m;
}

// ---------------------------------------------------------------------------
// RoundCast tests (from the documented examples in halfmesh/Util/Maths.h)
// ---------------------------------------------------------------------------
TEST(RoundCastTest, PositiveHalfway)
{
	EXPECT_EQ(RoundCast<int>(0.5), 1);
}

TEST(RoundCastTest, NegativeHalfway)
{
	EXPECT_EQ(RoundCast<int>(-0.5), -1);
}

TEST(RoundCastTest, PositiveRoundsUp)
{
	EXPECT_EQ(RoundCast<int>(0.7), 1);
}

TEST(RoundCastTest, NegativeRoundsDown)
{
	EXPECT_EQ(RoundCast<int>(-1.4), -1);
}

TEST(RoundCastTest, SizeT50Percent)
{
	// Exactly half: RoundCast<size_t>(100 * 0.5) = 50
	EXPECT_EQ(RoundCast<size_t>(100 * 0.5f), size_t(50));
}

TEST(RoundCastTest, FloatPassthrough)
{
	// Non-integral T_out: no rounding — just static_cast
	EXPECT_FLOAT_EQ(RoundCast<float>(1.7f), 1.7f);
}

// ---------------------------------------------------------------------------
// Tiny grid mesh — Simplify runs and reduces face count
// ---------------------------------------------------------------------------
TEST(MeshSimplifyTest, GridMeshReduces)
{
	Mesh m = MakeGrid3x3();
	ASSERT_EQ(m.faces.size(), 8u);
	ASSERT_FALSE(m.Empty());

	// Priority-queue path (aggressiveness == 0), target 50%
	m.Simplify(0.5f);
	EXPECT_FALSE(m.Empty());
	EXPECT_LT(m.faces.size(), 8u);
}

// ---------------------------------------------------------------------------
// tests/data/mesh.ply — Simplify(0.5f): ~50% faces, validity, bbox preserved
// ---------------------------------------------------------------------------
TEST(MeshSimplifyTest, HalfDecimation)
{
	const std::string path = TestMeshPath();
	if (!std::filesystem::exists(path)) {
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	}

	Mesh m;
	ASSERT_TRUE(m.Load(path));
	ASSERT_FALSE(m.Empty());
	const size_t origFaces = m.faces.size();
	const size_t origVerts = m.vertices.size();

	// Record original bounding box
	const auto origBbox = m.ComputeAABBox();

	// Decimate to 50%
	m.Simplify(0.5f);

	EXPECT_FALSE(m.Empty());
	EXPECT_GT(m.faces.size(), 0u);
	// Face count strictly less than original
	EXPECT_LT(m.faces.size(), origFaces);
	// Within ±15% of target
	const size_t target = origFaces / 2;
	EXPECT_GE(m.faces.size(), size_t(target * 0.80));
	EXPECT_LE(m.faces.size(), size_t(target * 1.20));

	// Vertex count reduced
	EXPECT_LT(m.vertices.size(), origVerts);

	// Bounding box approximately preserved (within 10% of diagonal)
	const auto decBbox = m.ComputeAABBox();
	const float origDiag = (origBbox.max() - origBbox.min()).norm();
	EXPECT_GE((decBbox.min() - origBbox.min()).norm(), 0.f); // not NaN
	// Decimated bbox should not expand significantly beyond original
	const float expandTol = origDiag * 0.10f;
	EXPECT_LE((decBbox.min() - origBbox.min()).cwiseAbs().maxCoeff(), expandTol);
	EXPECT_LE((decBbox.max() - origBbox.max()).cwiseAbs().maxCoeff(), expandTol);

	// Mesh should support rebuilding half-edges (validity check)
	Mesh copy = m;
	EXPECT_TRUE(copy.halfMesh.Build(copy));
}

// ---------------------------------------------------------------------------
// Absolute target face count (targetFaces): a reachable target lands within
// the documented +-20% window; an extreme target below the fixture's
// topology-preserving floor stalls gracefully ABOVE the target (warning
// logged) with a valid manifold result; a clamped (target >= input) call is a
// no-op on the MANIFOLDIZED mesh — the challenge fixture is non-manifold (138
// duplicate faces, 235 non-manifold edges), and every half-edge consumer
// auto-repairs on entry (see ListHalfEdges), so counts are compared against
// the manifoldized baseline, not the raw file.
// ---------------------------------------------------------------------------
TEST(MeshSimplifyTest, AbsoluteTargetFaceCount)
{
	const std::string path = TestMeshPath();
	if (!std::filesystem::exists(path))
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;

	Mesh m;
	ASSERT_TRUE(m.Load(path));
	const size_t origFaces = m.faces.size();
	ASSERT_GT(origFaces, 20000u);

	// decimateRatio > 1 is read as an absolute target face count.
	const size_t want = 5000;
	m.Simplify(/*decimateRatio=*/static_cast<float>(want));
	EXPECT_FALSE(m.Empty());
	EXPECT_LT(m.faces.size(), origFaces);
	// QEM stops as soon as the count drops to/below target, so it lands at the
	// target give or take the faces removed by the final collapse.
	EXPECT_GE(m.faces.size(), size_t(want * 0.80));
	EXPECT_LE(m.faces.size(), size_t(want * 1.20));
	Mesh copy = m;
	EXPECT_TRUE(copy.halfMesh.Build(copy)); // result is a valid manifold mesh

	// extreme target below the topology-preserving floor: stalls gracefully
	// above the target, output still a valid manifold. Floor measured 2026-08:
	// 1,444 raw / 1,569 after the sliver-cull pre-pass (genus + 29 boundary
	// loops bound the reachable minimum on this fixture).
	Mesh e;
	ASSERT_TRUE(e.Load(path));
	e.Simplify(/*decimateRatio=*/1000.f);
	EXPECT_GE(e.faces.size(), 1000u);
	EXPECT_LE(e.faces.size(), 2500u)
	    << "collapse floor regressed far above the measured 1,444";
	Mesh ecopy = e;
	EXPECT_TRUE(ecopy.halfMesh.Build(ecopy));

	// clamp: absolute target >= input is a no-op on the MANIFOLDIZED mesh (the
	// entry repair first drops the fixture's duplicate faces).
	Mesh n;
	ASSERT_TRUE(n.Load(path));
	n.ListHalfEdges(); // manifoldize-on-entry (the same repair Simplify runs)
	const size_t manifoldFaces = n.faces.size();
	EXPECT_LT(manifoldFaces, origFaces);
	n.Simplify(static_cast<float>(n.faces.size() + 100));
	EXPECT_EQ(n.faces.size(), manifoldFaces);
}

// ---------------------------------------------------------------------------
// tests/data/mesh.ply — Simplify(0.25f): ~25% faces, monotonic reduction
// ---------------------------------------------------------------------------
TEST(MeshSimplifyTest, QuarterDecimation)
{
	const std::string path = TestMeshPath();
	if (!std::filesystem::exists(path)) {
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	}

	Mesh m;
	ASSERT_TRUE(m.Load(path));
	const size_t origFaces = m.faces.size();

	m.Simplify(0.25f);

	EXPECT_FALSE(m.Empty());
	EXPECT_LT(m.faces.size(), origFaces);

	const size_t target = origFaces / 4;
	EXPECT_GE(m.faces.size(), size_t(target * 0.75));
	EXPECT_LE(m.faces.size(), size_t(target * 1.30));
}

// ---------------------------------------------------------------------------
// Hausdorff-style one-sided check: decimated vertices close to original surface
// ---------------------------------------------------------------------------
TEST(MeshSimplifyTest, HausdorffOneSided)
{
	const std::string path = TestMeshPath();
	if (!std::filesystem::exists(path)) {
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	}

	// Build KD-tree on original mesh BEFORE decimation
	Mesh orig;
	ASSERT_TRUE(orig.Load(path));
	const float origBboxDiag = (orig.ComputeAABBox().max() - orig.ComputeAABBox().min()).norm();
	TriangleKdTree origTree(orig);

	// Decimate a copy
	Mesh dec;
	ASSERT_TRUE(dec.Load(path));
	dec.Simplify(0.5f);

	// Threshold: vertices should be within 2% of bounding-box diagonal
	const float hausdorffTol = origBboxDiag * 0.02f;

	// Sample up to 200 decimated vertices
	const size_t step = std::max(size_t(1), dec.vertices.size() / 200);
	size_t violations = 0;
	for (size_t i = 0; i < dec.vertices.size(); i += step) {
		const auto nn = origTree.NearestPoint(dec.vertices[i]);
		if (nn.dist > hausdorffTol)
			++violations;
	}
	// Allow at most 5% violations (some boundary vertices may move slightly more)
	const size_t sampled = (dec.vertices.size() + step - 1) / step;
	EXPECT_LE(violations, sampled / 20 + 1)
	    << "Too many decimated vertices far from original surface ("
	    << violations << "/" << sampled << " > 5%)";
}

// ---------------------------------------------------------------------------
// Accuracy + mode coverage using the analytic corpus + metrics toolkit.
// These pin the "fast and accurate" decimation contract without a reference.
// ---------------------------------------------------------------------------
namespace corpus = hmtest::corpus;
namespace metrics = hmtest::metrics;

static bool RebuildsHalfMesh(const Mesh& m)
{
	Mesh copy = m;
	return copy.halfMesh.Build(copy);
}

static double BBoxDiag(const Mesh& m)
{
	const auto bb = m.ComputeAABBox();
	return (bb.max() - bb.min()).norm();
}

static double MinFaceDoubleArea(const Mesh& m)
{
	double mn = std::numeric_limits<double>::max();
	for (size_t f = 0; f < m.faces.size(); ++f)
		mn = std::min(mn, double(m.ComputeFaceDoubleArea(Mesh::FIndex(f))));
	return mn;
}

struct SimpCase
{
	std::string name;
	std::function<Mesh()> make;
	int32_t genus;
};

// Both decimation strategies (priority queue and the fast threshold sweep) on
// closed surfaces: reduces faces, stays a watertight manifold of the same genus,
// produces no degenerate faces, and stays close to the original surface.
TEST(MeshSimplifyAccuracy, BothModesClosedSurface)
{
	const std::vector<SimpCase> meshes = {
	    {"UVSphere", [] { return corpus::UVSphere(16, 24); }, 0},
	    {"Torus", [] { return corpus::TorusMesh(24, 16); }, 1},
	};
	const std::vector<std::pair<std::string, float>> modes = {{"priority", 0.f}, {"fast", 5.f}};

	for (const SimpCase& mc : meshes) {
		const Mesh orig = mc.make();
		const size_t origFaces = orig.faces.size();
		const double diag = BBoxDiag(orig);
		for (const auto& mode : modes) {
			SCOPED_TRACE(mc.name + "/" + mode.first);
			Mesh m = orig;
			m.Simplify(0.5f, 0.f, mode.second);

			EXPECT_GT(m.faces.size(), 0u);
			EXPECT_LT(m.faces.size(), origFaces) << "should reduce faces";
			EXPECT_GT(m.faces.size(), origFaces / 10) << "should not over-collapse";

			EXPECT_TRUE(RebuildsHalfMesh(m));
			const auto topo = metrics::ComputeTopology(m);
			EXPECT_TRUE(topo.isWatertight) << "closed input must stay watertight";
			EXPECT_EQ(topo.genus, mc.genus) << "genus must be preserved";

			EXPECT_TRUE(metrics::ScanFinite(m));
			EXPECT_GT(MinFaceDoubleArea(m), 0.0) << "no degenerate (zero-area) faces";
			const double hd = metrics::ComputeDistanceKdTree(orig, m).hausdorffSymmetric;
			EXPECT_LT(hd, 0.05 * diag) << "decimated surface deviates too far from original";
		}
	}
}

// Determinism: the priority-queue path is order-stable, so re-running yields the
// exact same mesh.
TEST(MeshSimplifyAccuracy, Deterministic)
{
	const Mesh orig = corpus::UVSphere(16, 24);
	Mesh a = orig;
	a.Simplify(0.5f);
	Mesh b = orig;
	b.Simplify(0.5f);
	EXPECT_TRUE(metrics::CanonicallyEqual(a, b)) << "Simplify must be deterministic";
}

// Min-edge-length mode (decimateRatio>=1, minEdgeLength>0): collapses short
// edges, reducing face count while keeping a valid finite mesh.
TEST(MeshSimplifyAccuracy, MinEdgeLengthMode)
{
	Mesh m = corpus::UVSphere(24, 32);
	const size_t origFaces = m.faces.size();
	const double meanLen = metrics::ComputeEdgeLengthStats(m).meanLen;
	ASSERT_GT(meanLen, 0.0);
	m.Simplify(1.0f, float(meanLen * 1.2)); // collapse edges shorter than ~1.2x mean
	EXPECT_LT(m.faces.size(), origFaces) << "min-edge mode should remove short edges";
	EXPECT_GT(m.faces.size(), 0u);
	EXPECT_TRUE(RebuildsHalfMesh(m));
	EXPECT_TRUE(metrics::ScanFinite(m));
	EXPECT_GT(MinFaceDoubleArea(m), 0.0);
}

// A flat, graded triangle fan: a small dense center surrounded by concentric rings
// whose radius grows geometrically, so at a moderate threshold MOST edges start
// LONGER than minEdgeLength (the outer rings) and are excluded by the build-time
// filter. Collapsing the dense center marches a collapse front outward, shortening
// the outer edges below the threshold as it goes — the exact dynamic-length setup
// requirement 2b targets. Returns a valid manifold disk (with a boundary rim).
static Mesh MakeGradedFan(unsigned rings, unsigned spokes, float r0, float growth)
{
	Mesh m;
	m.vertices.push_back(Mesh::Vertex(0.f, 0.f, 0.f)); // center = vertex 0
	std::vector<float> radius(rings + 1, 0.f);
	for (unsigned k = 1; k <= rings; ++k)
		radius[k] = radius[k - 1] + r0 * std::pow(growth, float(k - 1));
	auto vid = [&](unsigned k, unsigned s) { return 1u + (k - 1) * spokes + (s % spokes); };
	for (unsigned k = 1; k <= rings; ++k)
		for (unsigned s = 0; s < spokes; ++s) {
			const float a = float(2.0 * M_PI * s / spokes);
			m.vertices.push_back(Mesh::Vertex(radius[k] * std::cos(a), radius[k] * std::sin(a), 0.f));
		}
	for (unsigned s = 0; s < spokes; ++s) // inner cap fan
		m.faces.push_back({0u, vid(1, s), vid(1, s + 1)});
	for (unsigned k = 1; k < rings; ++k) // annular quads split into triangles
		for (unsigned s = 0; s < spokes; ++s) {
			m.faces.push_back({vid(k, s), vid(k + 1, s), vid(k + 1, s + 1)});
			m.faces.push_back({vid(k, s), vid(k + 1, s + 1), vid(k, s + 1)});
		}
	return m;
}

// Requirement 2b — dynamic edge length. An edge LONGER than minEdgeLength at build
// time is excluded from the initial heap by the build-time filter, but must still be
// collapsed if a neighboring collapse later shortens it to within the threshold;
// otherwise the min-edge candidate set silently shrinks vs. the unfiltered algorithm.
//
// The graded fan starts with most edges longer than the threshold (the outer rings).
// A correct single Simplify pass must nonetheless drive the collapse front out into
// that long-edge region by re-admitting edges as they shorten. The discriminator is
// a single-pass FIXPOINT: after one pass there is no remaining collapsible edge
// within the threshold, so a second fresh pass (which re-derives every current edge
// length from scratch) collapses nothing more — f2 == f1. If re-admission were
// dropped, pass 1 would leave shortened-but-never-admitted edges behind and pass 2
// would shrink the mesh further (f2 < f1). (Empirically verified: disabling the
// update-path emplace makes f2 fall below f1 on exactly this mesh.)

// ---------------------------------------------------------------------------
// Translation robustness tripwire for the float plane offset d in the quadric
// build (MeshSimplify.cpp). Experiment 2026-07-16
// (7 offsets x {float plane, double plane} on UVSphere(16,24), Simplify(0.5),
// symmetric Hausdorff of each result to its own translated input, baseline
// h0=0.0107):
//   float:  +0.9..+36% over offsets ~1e3-3e3 (median ~+1%)
//   double: -0.2..+31% over the same offsets (median ~+2%)
// The distributions OVERLAP: per-offset variance is dominated by the collapse-
// order lottery (near-tied QEM costs resolving differently) plus float vertex-
// storage quantization, identically under both plane precisions — promoting
// the plane to double produced no measurable quality gain, so the concern is
// refuted at float-storable coordinate magnitudes and the float plane stays.
// This test pins the CURRENT robustness envelope as a tripwire: a genuine
// conditioning bug (e.g. a 2.2x degradation at |v|~1e5, the projected failure
// mode) blows far past the bound, while the measured
// lottery ceiling (1.36x) passes with headroom.
// ---------------------------------------------------------------------------
TEST(MeshSimplifyAccuracy, TranslationRobustQuality)
{
	const Mesh orig = corpus::UVSphere(16, 24);
	Mesh base = orig;
	base.Simplify(0.5f);
	const double h0 = metrics::ComputeDistanceKdTree(base, orig).hausdorffSymmetric;
	ASSERT_GT(h0, 0.0);
	// Bound 1.75x: above the measured order-lottery ceiling (1.36x across the
	// experiment's offsets), far below a real conditioning failure (>2x).
	const double maxRel = 1.75;
	const Mesh::Vertex offsets[] = {
	    {1e3f, 1e3f, 1e3f},
	    {-1.3e3f, 7e2f, 9.1e2f},
	    {2.7e3f, -1.9e3f, 3e2f},
	    {5e2f, 2.2e3f, -1.1e3f},
	    {-2e3f, -2e3f, 2e3f},
	    {3.3e3f, 1.1e2f, -2.8e3f},
	};
	for (const auto& off : offsets) {
		Mesh input = orig;
		for (auto& v : input.vertices)
			v += off;
		Mesh m = input;
		m.Simplify(0.5f);
		// Same target => same face count; quality measured against the mesh's
		// OWN (translated) input so storage quantization of the input cancels.
		EXPECT_EQ(m.faces.size(), base.faces.size());
		const double h = metrics::ComputeDistanceKdTree(m, input).hausdorffSymmetric;
		EXPECT_LT(h, maxRel * h0)
		    << "translation (" << off.x() << "," << off.y() << "," << off.z()
		    << ") degraded simplify quality " << h / h0 << "x — conditioning bug?";
	}
}

TEST(MeshSimplifyAccuracy, MinEdgeDynamicLengthReadmission)
{
	const Mesh orig = MakeGradedFan(12, 8, 0.03f, 1.7f);
	ASSERT_TRUE(RebuildsHalfMesh(orig)) << "graded fan must be a valid manifold";
	const double meanLen = metrics::ComputeEdgeLengthStats(orig).meanLen;
	ASSERT_GT(meanLen, 0.0);
	const float threshold = float(meanLen * 0.9); // moderate: many outer edges exceed it

	Mesh m = orig;
	m.Simplify(1.0f, threshold);
	const size_t facesPass1 = m.faces.size();
	// The front reached the long-edge region: real reduction happened, and the result
	// is a valid, finite, non-degenerate mesh.
	EXPECT_LT(facesPass1, orig.faces.size()) << "min-edge pass must collapse the fan inward";
	EXPECT_GT(facesPass1, 0u);
	EXPECT_TRUE(RebuildsHalfMesh(m));
	EXPECT_TRUE(metrics::ScanFinite(m));
	EXPECT_GT(MinFaceDoubleArea(m), 0.0);

	// Single-pass fixpoint: a fresh pass finds nothing more to collapse iff every
	// edge shortened past the threshold was re-admitted and collapsed the first time.
	Mesh again = m;
	again.Simplify(1.0f, threshold);
	EXPECT_EQ(again.faces.size(), facesPass1)
	    << "a formerly-long edge that became short was left uncollapsed — re-admission is broken";
}

// Fast mode must behave the same regardless of the mesh's units/scale: the
// per-pass acceptance threshold is anchored to the squared bounding-box
// diagonal (quadric error has units length^2), so a uniformly scaled copy must
// reach the same face target with the same relative quality as the unit run.
TEST(MeshSimplifyAccuracy, FastModeScaleInvariant)
{
	const Mesh orig = corpus::UVSphere(16, 24);
	const size_t origFaces = orig.faces.size();

	// Reference: unit-scale fast-mode run (same params as BothModesClosedSurface).
	Mesh unit = orig;
	unit.Simplify(0.5f, 0.f, 5.f);
	const size_t unitFaces = unit.faces.size();
	ASSERT_LT(unitFaces, origFaces);
	// The fast sweep reaches the requested ~50% face target at unit scale.
	ASSERT_LE(unitFaces, origFaces / 2);

	for (const float scale : {1e-3f, 1e5f}) {
		SCOPED_TRACE("scale=" + std::to_string(scale));
		Mesh scaledOrig = orig;
		for (Mesh::Vertex& v : scaledOrig.vertices)
			v *= scale;
		Mesh m = scaledOrig;
		m.Simplify(0.5f, 0.f, 5.f);

		// Same face count as the unit-scale run: the collapse-acceptance
		// schedule must be invariant under uniform scaling. Every run that
		// reaches the target stops within one collapse (<= 2 faces) of it.
		EXPECT_NEAR(double(m.faces.size()), double(unitFaces), 2.0)
		    << "fast-mode threshold schedule is scale-dependent";

		// Relative quality parity: Hausdorff to the (scaled) input, relative
		// to the (scaled) bbox diagonal, held to the same bound the unit-scale
		// run satisfies in BothModesClosedSurface.
		EXPECT_TRUE(RebuildsHalfMesh(m));
		const double diag = BBoxDiag(scaledOrig);
		const double hd = metrics::ComputeDistanceKdTree(scaledOrig, m).hausdorffSymmetric;
		EXPECT_LT(hd, 0.05 * diag) << "decimated surface deviates too far from original";
	}
}

// Open meshes: decimation must not destroy or merge boundary loops, and the
// boundary silhouette stays close to the original.
TEST(MeshSimplifyAccuracy, PreservesBoundaryLoops)
{
	const std::vector<SimpCase> meshes = {
	    {"GridPlane", [] { return corpus::GridPlane(12); }, 0},
	    {"OpenCylinder", [] { return corpus::OpenCylinder(16, 8); }, 0},
	};
	for (const SimpCase& mc : meshes) {
		SCOPED_TRACE(mc.name);
		const Mesh orig = mc.make();
		const auto topo0 = metrics::ComputeTopology(orig);
		const double diag = BBoxDiag(orig);
		Mesh m = orig;
		m.Simplify(0.5f);
		EXPECT_LT(m.faces.size(), orig.faces.size());
		const auto topo1 = metrics::ComputeTopology(m);
		EXPECT_EQ(topo1.numBoundaryLoops, topo0.numBoundaryLoops) << "boundary loop count must be preserved";
		EXPECT_TRUE(RebuildsHalfMesh(m));
		EXPECT_TRUE(metrics::ScanFinite(m));
		EXPECT_LT(metrics::ComputeDistanceKdTree(orig, m).hausdorffSymmetric, 0.05 * diag);
	}
}

// Contract: an empty mesh and the documented identity call (decimateRatio == 1
// with no minEdgeLength) are graceful no-ops in every build mode — previously
// both tripped a Debug-only ASSERT while silently proceeding in Release.
TEST(MeshSimplifyTest, EmptyMeshIsNoOp)
{
	Mesh mesh;
	mesh.Simplify(0.5f);
	EXPECT_TRUE(mesh.Empty());
	EXPECT_TRUE(mesh.faces.empty());
}

TEST(MeshSimplifyTest, IdentityRatioIsNoOp)
{
	Mesh mesh = MakeGrid3x3();
	const size_t numVerts = mesh.vertices.size();
	const size_t numFaces = mesh.faces.size();
	mesh.Simplify(1.f);
	EXPECT_EQ(mesh.vertices.size(), numVerts);
	EXPECT_EQ(mesh.faces.size(), numFaces);
}

// "No-op" has to mean no-op on non-manifold input too. The identity guard sits
// ahead of ListHalfEdges() precisely because the safe path repairs and
// manifoldizes in place: probing connectivity first turned an identity Simplify
// into a silent topology edit, and paid a full Build for it.
TEST(MeshSimplifyTest, IdentityRatioLeavesNonManifoldInputAloneWithoutBuild)
{
	// bowtie: two triangles meeting at v0 only -- non-manifold, so a build would
	// fall back to the repairing path
	Mesh mesh;
	mesh.vertices = {
	    {0.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {-1.f, 1.f, 0.f}, {1.f, -1.f, 0.f}, {-1.f, -1.f, 0.f}};
	mesh.faces = {{0, 1, 2}, {0, 3, 4}};
	const auto vertices = mesh.vertices;
	const auto faces = mesh.faces;

	HalfMesh::ResetBuildCount();
	mesh.Simplify(1.f);

	EXPECT_EQ(HalfMesh::BuildCount(), 0u) << "an identity call must not pay a build";
	EXPECT_EQ(mesh.vertices, vertices);
	EXPECT_EQ(mesh.faces, faces) << "an identity call must not manifoldize";
}

TEST(MeshSimplifyTest, HalfEdgeOnlyEntryMatchesPopulatedEntryWithoutBuild)
{
	Mesh populated = hmtest::corpus::UVSphere(8, 12);
	Mesh native = populated;
	populated.ListHalfEdges();
	native.ListHalfEdges();
	native.InvalidateFaces();

	populated.Simplify(0.5f);
	HalfMesh::ResetBuildCount();
	native.Simplify(0.5f);
	EXPECT_EQ(HalfMesh::BuildCount(), 0u);
	EXPECT_EQ(native.vertices, populated.vertices);
	EXPECT_EQ(native.faces, populated.faces);
	EXPECT_TRUE(native.ValidateHalfMesh());
}

// Simplify collapses arbitrary vertex pairs and moves the survivor, so authored
// vertex normals cannot survive it. They are dropped outright rather than left
// silently stale -- an empty array tells the caller to derive them again.
TEST(MeshSimplifyTest, ClearsAuthoredVertexNormals)
{
	Mesh m = hmtest::corpus::UVSphere(12, 16);
	m.vertexNormals.assign(m.vertices.size(), Mesh::Normal(0.f, 0.f, 1.f));
	ASSERT_FALSE(m.vertexNormals.empty());

	m.Simplify(0.5f);

	EXPECT_TRUE(m.vertexNormals.empty());
	EXPECT_TRUE(m.ValidateInvariants());
}

// ---------------------------------------------------------------------------
// Per-vertex error bound (Simplify's vertexMaxError): the bound alone stops the
// decimation, a larger bound collapses more, the result stays a watertight genus-0
// surface within a distance commensurate with the bound, and the bound is really
// per vertex (a locked hemisphere keeps every face while the other decimates).
// ---------------------------------------------------------------------------
// a bound is a mean squared plane distance: on a paraboloid z = k(x^2+y^2) the collapsible edge
// length grows with the square root of the distance bound, so the face count falls roughly with
// the bound itself
TEST(MeshSimplifyAccuracy, PerVertexErrorBoundIsDistance)
{
	const auto Build = [](Mesh& mesh) {
		const int n = 32;
		const float k = 0.02f;
		mesh.vertices.clear();
		mesh.faces.clear();
		for (int j = 0; j <= n; ++j)
			for (int i = 0; i <= n; ++i) {
				const float x = float(i) - n / 2.f, y = float(j) - n / 2.f;
				mesh.vertices.emplace_back(x, y, k * (x * x + y * y));
			}
		for (int j = 0; j < n; ++j)
			for (int i = 0; i < n; ++i) {
				const Mesh::VIndex v00 = j * (n + 1) + i, v10 = v00 + 1, v01 = v00 + n + 1, v11 = v01 + 1;
				mesh.faces.emplace_back(v00, v10, v11);
				mesh.faces.emplace_back(v00, v11, v01);
			}
	};
	const auto FacesWithin = [&Build](float distance) {
		Mesh mesh;
		Build(mesh);
		std::vector<float> bounds(mesh.vertices.size(), distance * distance);
		mesh.Simplify(1.f, 0.f, 0.f, bounds);
		return mesh.faces.size();
	};
	const size_t input = 2 * 32 * 32;
	const size_t tight = FacesWithin(0.005f); // below the deviation of any unit-edge collapse
	const size_t loose = FacesWithin(0.05f);
	const size_t looser = FacesWithin(0.2f);
	EXPECT_GT(tight, input / 2) << "a bound tighter than the mesh's own curvature must keep most faces";
	EXPECT_LT(loose, input / 4) << "a 0.05 bound on a 0.02 paraboloid must collapse to a few-unit edges";
	EXPECT_LT(looser, loose) << "a looser bound must collapse further";
	EXPECT_GT(looser, size_t(0));
}

TEST(MeshSimplifyAccuracy, PerVertexErrorBound)
{
	const Mesh orig = corpus::UVSphere(24, 32);
	const size_t origFaces = orig.faces.size();
	const double diag = BBoxDiag(orig);

	// nothing passes a negative, zero or NaN bound
	for (const float locked : {-1.f, 0.f, std::numeric_limits<float>::quiet_NaN()}) {
		Mesh m = orig;
		std::vector<float> never(orig.vertices.size(), locked);
		m.Simplify(1.f, 0.f, 0.f, never);
		EXPECT_EQ(m.faces.size(), origFaces) << "a bound of " << locked << " must collapse nothing";
	}
	// a bound: reduces, stays valid, stays close; a larger bound reduces more
	size_t facesSmall = 0;
	for (const double tol : {0.002 * diag, 0.01 * diag}) {
		SCOPED_TRACE("tolerance " + std::to_string(tol));
		Mesh m = orig;
		std::vector<float> bound(orig.vertices.size(), static_cast<float>(tol * tol));
		m.Simplify(1.f, 0.f, 0.f, bound);
		// the buffer came back compacted with the vertices: its live prefix is the bound of
		// every surviving vertex, here the one value they all started with
		EXPECT_TRUE(std::all_of(bound.begin(), bound.begin() + m.vertices.size(), [&](float b) { return b == static_cast<float>(tol * tol); }));
		EXPECT_GT(m.faces.size(), 0u);
		EXPECT_LT(m.faces.size(), origFaces) << "the bound should allow some collapses";
		EXPECT_TRUE(RebuildsHalfMesh(m));
		const auto topo = metrics::ComputeTopology(m);
		EXPECT_TRUE(topo.isWatertight);
		EXPECT_EQ(topo.genus, 0);
		EXPECT_TRUE(metrics::ScanFinite(m));
		EXPECT_GT(MinFaceDoubleArea(m), 0.0);
		// every merged vertex sits within sqrt(cost) of each plane its quadric holds; the
		// symmetric Hausdorff also carries the chord sag of the coarser facets, hence the slack
		const double hd = metrics::ComputeDistanceKdTree(orig, m).hausdorffSymmetric;
		EXPECT_LT(hd, 8.0 * tol) << "decimated surface strays too far for the bound";
		if (facesSmall == 0)
			facesSmall = m.faces.size();
		else
			EXPECT_LT(m.faces.size(), facesSmall) << "a larger bound must collapse more";
	}
	// per vertex: the northern hemisphere is locked by a negative bound
	{
		Mesh m = orig;
		std::vector<float> bound(orig.vertices.size());
		for (size_t v = 0; v < orig.vertices.size(); ++v)
			bound[v] = orig.vertices[v].z() > 0 ? -1.f : static_cast<float>(diag * diag);
		const auto CountNorth = [](const Mesh& mesh, size_t& faces, size_t& verts) {
			faces = verts = 0;
			for (const auto& f : mesh.faces)
				if (mesh.vertices[f[0]].z() > 0 && mesh.vertices[f[1]].z() > 0 && mesh.vertices[f[2]].z() > 0)
					++faces;
			for (const auto& v : mesh.vertices)
				if (v.z() > 0)
					++verts;
		};
		size_t northFaces0, northVerts0, northFaces1, northVerts1;
		CountNorth(orig, northFaces0, northVerts0);
		m.Simplify(1.f, 0.f, 0.f, bound);
		CountNorth(m, northFaces1, northVerts1);
		EXPECT_LT(m.faces.size(), origFaces) << "the southern hemisphere should decimate";
		EXPECT_EQ(northFaces1, northFaces0) << "a face of the locked hemisphere collapsed";
		EXPECT_EQ(northVerts1, northVerts0) << "a vertex of the locked hemisphere went away";
		// the compacted prefix: every locked vertex still carries its -1, every southern
		// survivor the bound the merged vertices shared
		const size_t lockedOut = std::count(bound.begin(), bound.begin() + m.vertices.size(), -1.f);
		EXPECT_EQ(lockedOut, northVerts0) << "a locked vertex must come back with its bound";
		EXPECT_TRUE(std::all_of(bound.begin(), bound.begin() + m.vertices.size(), [&](float b) { return b == -1.f || b == static_cast<float>(diag * diag); }));
	}
}

// a face target combined with the bound stops at whichever comes first: the bound when the target
// lies below what it allows (the result is then the bound's own), the target otherwise
TEST(MeshSimplifyAccuracy, PerVertexErrorBoundWithTarget)
{
	const Mesh orig = corpus::UVSphere(24, 32);
	const size_t origFaces = orig.faces.size();
	const float tol = static_cast<float>(0.01 * BBoxDiag(orig));
	const std::vector<float> uniform(orig.vertices.size(), tol * tol);
	Mesh byBound = orig;
	std::vector<float> bound = uniform;
	byBound.Simplify(1.f, 0.f, 0.f, bound);
	const size_t boundFaces = byBound.faces.size();
	ASSERT_GT(boundFaces, 4u);
	ASSERT_LT(boundFaces, origFaces);
	{
		Mesh m = orig;
		bound = uniform;
		m.Simplify(static_cast<float>(boundFaces / 2), 0.f, 0.f, bound);
		EXPECT_TRUE(metrics::CanonicallyEqual(m, byBound)) << "an unreachable target must not change the bounded result";
	}
	{
		const size_t target = (origFaces + boundFaces) / 2;
		Mesh m = orig;
		bound = uniform;
		m.Simplify(static_cast<float>(target), 0.f, 0.f, bound);
		EXPECT_LE(m.faces.size(), target);
		EXPECT_GE(m.faces.size() + 2, target) << "the target must stop the decimation, not the bound";
		EXPECT_TRUE(RebuildsHalfMesh(m));
	}
}

// a bound the exact mode cannot honor (wrong size, or combined with the min-edge/fast modes)
// is refused rather than indexed out of: the call decimates unbounded, or is the documented
// identity when the bound was the only stopping rule
TEST(MeshSimplifyTest, PerVertexErrorBoundRejectedWhenUnusable)
{
	const Mesh orig = corpus::UVSphere(12, 16);
	const size_t origFaces = orig.faces.size();
	{ // wrong size, no other stopping rule: identity
		Mesh m = orig;
		std::vector<float> tooShort(orig.vertices.size() - 1, 1e9f);
		m.Simplify(1.f, 0.f, 0.f, tooShort);
		EXPECT_EQ(m.faces.size(), origFaces);
	}
	{ // wrong size with a face target: the target still applies
		Mesh m = orig;
		std::vector<float> tooLong(orig.vertices.size() + 1, 1e9f);
		m.Simplify(0.5f, 0.f, 0.f, tooLong);
		EXPECT_LT(m.faces.size(), origFaces);
		EXPECT_TRUE(RebuildsHalfMesh(m));
	}
	{ // right size but the fast mode: the bound is dropped, aggressiveness decimates
		Mesh m = orig;
		std::vector<float> bound(orig.vertices.size(), 0.f); // would lock every vertex if honored
		m.Simplify(0.5f, 0.f, 7.f, bound);
		EXPECT_LT(m.faces.size(), origFaces);
		EXPECT_TRUE(RebuildsHalfMesh(m));
	}
}

TEST(MeshSimplifyTest, FastModeEnforcesMinEdgeLengthAndNoOpsWhenAtOrBelowTarget)
{
	const Mesh orig = corpus::UVSphere(10, 12);
	const size_t origFaces = orig.faces.size();
	{
		Mesh m = orig;
		// Huge target (> origFaces) in fast mode (aggressiveness > 0) must no-op cleanly.
		m.Simplify(static_cast<float>(origFaces * 2), 0.f, 5.f);
		EXPECT_EQ(m.faces.size(), origFaces);
		EXPECT_TRUE(RebuildsHalfMesh(m));
	}
	{
		// Fast mode with small minEdgeLength respects the minimum edge length floor
		// (must pass decimateRatio == 1.f per Simplify contract).
		Mesh m = orig;
		const float minEdge = 0.01f;
		m.Simplify(1.f, minEdge, 7.f);
		EXPECT_TRUE(RebuildsHalfMesh(m));
		EXPECT_EQ(m.faces.size(), origFaces);
	}
	{
		// Collinear zero-area face must not produce NaN vertices.
		Mesh deg;
		deg.vertices = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {2.f, 0.f, 0.f}, {1.f, 1.f, 0.f}};
		deg.faces = {{0, 1, 2}, {0, 2, 3}};
		deg.Simplify(0.5f, 0.f, 0.f);
		for (const auto& v : deg.vertices)
			EXPECT_TRUE(v.allFinite());
	}
}

// ---------------------------------------------------------------------------
// SimplifyParams: locked vertices, boundary locks, non-manifold input
// ---------------------------------------------------------------------------

// positions as exact keys
struct PositionLess
{
	bool operator()(const Mesh::Vertex& a, const Mesh::Vertex& b) const
	{
		return std::memcmp(a.data(), b.data(), sizeof(float) * 3) < 0;
	}
};

// Every locked input vertex is in the output at its exact position with its
// origin, and every input edge between two locked vertices is still an edge.
static void ExpectLockedContract(const Mesh& input, const Mesh& output, const std::vector<uint8_t>& locked)
{
	ASSERT_EQ(output.vertexOrigins.size(), output.vertices.size());
	std::vector<Mesh::VIndex> outputOf(input.vertices.size(), math::NO_ID);
	for (size_t v = 0; v < output.vertices.size(); ++v) {
		const Mesh::VIndex origin = output.vertexOrigins[v];
		if (origin == math::NO_ID)
			continue;
		ASSERT_LT(origin, input.vertices.size());
		EXPECT_EQ(std::memcmp(output.vertices[v].data(), input.vertices[origin].data(), sizeof(float) * 3), 0);
		outputOf[origin] = static_cast<Mesh::VIndex>(v);
	}
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> edges;
	for (const Mesh::Face& face : output.faces)
		for (int k = 0; k < 3; ++k)
			edges.emplace(std::min(face[k], face[(k + 1) % 3]), std::max(face[k], face[(k + 1) % 3]));
	size_t numLocked = 0, numLockedEdges = 0;
	for (size_t v = 0; v < input.vertices.size(); ++v)
		if (locked[v]) {
			++numLocked;
			EXPECT_NE(outputOf[v], math::NO_ID) << "locked vertex " << v << " is gone";
		}
	for (const Mesh::Face& face : input.faces)
		for (int k = 0; k < 3; ++k) {
			const Mesh::VIndex a = face[k], b = face[(k + 1) % 3];
			if (!locked[a] || !locked[b] || outputOf[a] == math::NO_ID || outputOf[b] == math::NO_ID)
				continue;
			++numLockedEdges;
			EXPECT_TRUE(edges.count({std::min(outputOf[a], outputOf[b]), std::max(outputOf[a], outputOf[b])})) << "locked edge " << a << "-" << b << " is gone";
		}
	EXPECT_GT(numLocked, 0u);
	EXPECT_GT(numLockedEdges, 0u);
}

TEST(SimplifyParams, LockedVerticesAndTheirEdgesSurvive)
{
	for (const uint32_t seed : {1u, 2u, 3u}) {
		Mesh mesh = corpus::UVSphere(32, 48);
		const Mesh input = mesh;
		std::mt19937 rng(seed);
		std::vector<uint8_t> locked(mesh.vertices.size());
		for (uint8_t& lock : locked)
			lock = rng() % 4 == 0;
		const std::vector<float> bound(mesh.vertices.size(), 1e-3f);
		Mesh::SimplifyParams params;
		params.vertexMaxError = bound;
		params.locked = locked;
		Mesh::SimplifyResult result;
		mesh.TrackOrigins();
		mesh.Simplify(params, &result);
		EXPECT_TRUE(mesh.halfMesh.Empty()); // array-native: no structure left behind
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
		EXPECT_LT(mesh.faces.size(), input.faces.size());
		ExpectLockedContract(input, mesh, locked);
		ASSERT_EQ(result.vertexMaxError.size(), mesh.vertices.size());
		for (size_t v = 0; v < mesh.vertices.size(); ++v)
			if (mesh.vertexOrigins[v] != math::NO_ID && locked[mesh.vertexOrigins[v]])
				EXPECT_EQ(result.vertexMaxError[v], 1e-3f); // a mask-locked vertex keeps the bound it was given
	}
}

TEST(SimplifyParams, LockBoundaryKeepsEveryOpenEdge)
{
	Mesh mesh = corpus::GridPlane(24);
	const Mesh input = mesh;
	Mesh probe = input;
	probe.ListHalfEdges();
	std::vector<uint8_t> boundary(input.vertices.size());
	for (size_t v = 0; v < boundary.size(); ++v)
		boundary[v] = probe.halfMesh.VIsBoundary(static_cast<Mesh::VIndex>(v));
	const std::vector<float> bound(mesh.vertices.size(), 1e-2f);
	Mesh::SimplifyParams params;
	params.vertexMaxError = bound;
	params.lockBoundary = true;
	mesh.TrackOrigins();
	mesh.Simplify(params);
	EXPECT_TRUE(mesh.halfMesh.Empty()); // array-native: no structure left behind
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_LT(mesh.faces.size(), input.faces.size() / 2);
	ExpectLockedContract(input, mesh, boundary);
}

TEST(SimplifyParams, LockBoundaryMaskLocksOnlyTheMaskedOpenEdges)
{
	Mesh mesh = corpus::GridPlane(24);
	const Mesh input = mesh;
	Mesh probe = input;
	probe.ListHalfEdges();
	// the mask covers the half x < 0.5, interior vertices included: only its
	// boundary vertices are locked
	const Eigen::AlignedBox<float, 3> box = input.ComputeAABBox();
	const float middle = (box.min().x() + box.max().x()) / 2;
	std::vector<uint8_t> mask(input.vertices.size()), expected(input.vertices.size());
	size_t numMaskedInterior = 0;
	for (size_t v = 0; v < mask.size(); ++v) {
		mask[v] = input.vertices[v].x() < middle;
		expected[v] = mask[v] && probe.halfMesh.VIsBoundary(static_cast<Mesh::VIndex>(v));
		numMaskedInterior += mask[v] && !expected[v];
	}
	const std::vector<float> bound(mesh.vertices.size(), 1e-2f);
	Mesh::SimplifyParams params;
	params.vertexMaxError = bound;
	params.lockBoundaryMask = mask;
	mesh.TrackOrigins();
	mesh.Simplify(params);
	EXPECT_TRUE(mesh.halfMesh.Empty()); // array-native: no structure left behind
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	ExpectLockedContract(input, mesh, expected);
	// the masked interior was decimated
	size_t numMaskedInteriorLeft = 0;
	for (const Mesh::VIndex origin : mesh.vertexOrigins)
		numMaskedInteriorLeft += origin != math::NO_ID && mask[origin] && !expected[origin];
	EXPECT_LT(numMaskedInteriorLeft, numMaskedInterior / 2);
}

TEST(SimplifyParams, NonManifoldInputCarriesTheArgumentsOntoTheCopies)
{
	// two spheres pinched together at one vertex index
	Mesh mesh = corpus::UVSphere(16, 24);
	{
		Mesh other = corpus::UVSphere(16, 24);
		for (Mesh::Vertex& v : other.vertices)
			v += Mesh::Vertex(3, 0, 0);
		const Mesh::VIndex offset = static_cast<Mesh::VIndex>(mesh.vertices.size());
		mesh.Join(other);
		mesh.InvalidateHalfMesh();
		for (Mesh::Face& face : mesh.faces)
			for (int k = 0; k < 3; ++k)
				if (face[k] == offset + 100)
					face[k] = 100;
	}
	const Mesh input = mesh;
	ASSERT_FALSE(Mesh(input).BuildHalfEdges());
	std::vector<uint8_t> locked(mesh.vertices.size(), 0);
	locked[100] = 1;
	const std::vector<float> bound(mesh.vertices.size(), 1e-2f);
	Mesh::SimplifyParams params;
	params.vertexMaxError = bound;
	params.locked = locked;
	mesh.TrackOrigins();
	mesh.Simplify(params);
	EXPECT_TRUE(mesh.halfMesh.Empty()); // array-native: no structure left behind
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_LT(mesh.faces.size(), input.faces.size() / 2);
	// the pinched vertex and its copy are both there, at the same position
	size_t numAtPinch = 0;
	for (size_t v = 0; v < mesh.vertices.size(); ++v)
		if (mesh.vertexOrigins[v] == 100) {
			++numAtPinch;
			EXPECT_EQ(std::memcmp(mesh.vertices[v].data(), input.vertices[100].data(), sizeof(float) * 3), 0);
		}
	EXPECT_EQ(numAtPinch, 2u);
}

TEST(SimplifyParams, WrongSizedArgumentIsRefused)
{
	Mesh mesh = corpus::UVSphere(16, 24);
	const Mesh input = mesh;
	const std::vector<float> bound(mesh.vertices.size() - 1, 1e-2f);
	Mesh::SimplifyParams params;
	params.vertexMaxError = bound;
	mesh.Simplify(params);
	EXPECT_EQ(mesh.vertices.size(), input.vertices.size());
	EXPECT_EQ(mesh.faces.size(), input.faces.size());
}

TEST(SimplifyParams, LocksAloneFollowTheTarget)
{
	Mesh mesh = corpus::UVSphere(32, 48);
	const Mesh input = mesh;
	std::vector<uint8_t> locked(mesh.vertices.size());
	for (size_t v = 0; v < locked.size(); ++v)
		locked[v] = v % 7 == 0;
	Mesh::SimplifyParams params;
	params.locked = locked;
	mesh.Simplify(params); // target 1: identity
	EXPECT_EQ(mesh.faces.size(), input.faces.size());
	params.target = 0.5f;
	mesh.TrackOrigins();
	mesh.Simplify(params);
	EXPECT_TRUE(mesh.halfMesh.Empty()); // array-native: no structure left behind
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_NEAR(static_cast<double>(mesh.faces.size()), input.faces.size() * 0.5, 4.);
	ExpectLockedContract(input, mesh, locked);
}

// A bumpy sphere large enough to be cut into parts at a small part size.
static Mesh BumpySphere(uint32_t seed)
{
	Mesh mesh = corpus::UVSphere(120, 180);
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> noise(-1.f, 1.f);
	for (Mesh::Vertex& v : mesh.vertices)
		v *= 1.f + 0.02f * std::sin(9.f * v.x()) * std::cos(7.f * v.y()) + 2e-4f * noise(rng);
	return mesh;
}

static Mesh::SimplifyParams PartitionedParams(const std::vector<float>& bound, unsigned threads = 0)
{
	Mesh::SimplifyParams params;
	params.vertexMaxError = bound;
	params.partFaces = 2048;
	params.threads = threads;
	return params;
}

TEST(SimplifyPartitioned, ResultDoesNotDependOnTheThreadCount)
{
	const Mesh input = BumpySphere(7);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	const SimplifyArraysResult one = SimplifyArrays(input.vertices, input.faces, PartitionedParams(bound, 1));
	ASSERT_FALSE(one.unchanged);
	ASSERT_LT(one.faces.size(), input.faces.size() / 2);
	for (const unsigned threads : {2u, 8u}) {
		const SimplifyArraysResult other = SimplifyArrays(input.vertices, input.faces, PartitionedParams(bound, threads));
		ASSERT_EQ(other.vertices.size(), one.vertices.size());
		ASSERT_EQ(other.faces.size(), one.faces.size());
		EXPECT_EQ(std::memcmp(other.vertices.data(), one.vertices.data(), sizeof(Mesh::Vertex) * one.vertices.size()), 0);
		EXPECT_EQ(std::memcmp(other.faces.data(), one.faces.data(), sizeof(Mesh::Face) * one.faces.size()), 0);
		EXPECT_EQ(other.vertexOrigins, one.vertexOrigins);
		EXPECT_EQ(other.faceOrigins, one.faceOrigins);
		EXPECT_EQ(other.vertexMaxError, one.vertexMaxError);
	}
}

TEST(SimplifyPartitioned, StitchedResultIsManifoldAndMapped)
{
	Mesh mesh = BumpySphere(11);
	const Mesh input = mesh;
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	mesh.TrackOrigins();
	Mesh::SimplifyResult result;
	mesh.Simplify(PartitionedParams(bound), &result);
	ASSERT_LT(mesh.faces.size(), input.faces.size() / 2);
	EXPECT_TRUE(mesh.BuildHalfEdges()); // nothing left for a repair to do
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	EXPECT_TRUE(mesh.IsWatertight());
	ASSERT_EQ(result.vertexMaxError.size(), mesh.vertices.size());
	ASSERT_EQ(mesh.vertexOrigins.size(), mesh.vertices.size());
	ASSERT_EQ(mesh.faceOrigins.size(), mesh.faces.size());
	// at this reduction few vertices, if any, are still where the input had them
	for (size_t v = 0; v < mesh.vertices.size(); ++v) {
		const Mesh::VIndex origin = mesh.vertexOrigins[v];
		if (origin == math::NO_ID)
			continue;
		ASSERT_LT(origin, input.vertices.size());
		EXPECT_EQ(std::memcmp(mesh.vertices[v].data(), input.vertices[origin].data(), sizeof(Mesh::Vertex)), 0);
	}
	std::set<Mesh::FIndex> faceOrigins(mesh.faceOrigins.begin(), mesh.faceOrigins.end());
	EXPECT_EQ(faceOrigins.size(), mesh.faces.size()); // a collapse never creates a face
	EXPECT_LT(*faceOrigins.rbegin(), input.faces.size());
}

// A chunk holds a vertex of its outline once for each fan of its faces there,
// and the copies are one vertex of the mesh: a collapse that left its survivor
// next to two of them would leave an edge with four faces.
TEST(SimplifyPartitioned, NoCollapseJoinsTwoFansOfAnOutlineVertex)
{
	Mesh file;
	const std::string path = TestMeshPath();
	if (!file.Load(path))
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	const float size = 5e-3f * static_cast<float>(BBoxDiag(file));
	const std::vector<float> bound(file.vertices.size(), size * size);
	for (const ErrorBound which : {ErrorBound::Quadric, ErrorBound::Distance}) {
		SCOPED_TRACE(static_cast<int>(which));
		Mesh::SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = which;
		params.partFaces = 4096;
		const SimplifyArraysResult output = SimplifyArrays(file.vertices, file.faces, params);
		ASSERT_FALSE(output.unchanged);
		EXPECT_LT(output.faces.size(), file.faces.size() / 4);
		Mesh mesh;
		mesh.vertices = output.vertices;
		mesh.faces = output.faces;
		EXPECT_TRUE(mesh.BuildHalfEdges()); // nothing left for a repair to do
		EXPECT_TRUE(mesh.ValidateHalfMesh());
	}
}

// The second round continues the first across the part borders, so cutting the
// mesh costs next to nothing in faces.
TEST(SimplifyPartitioned, CloseToTheWholeMeshResult)
{
	const Mesh input = BumpySphere(13);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	Mesh::SimplifyParams whole = PartitionedParams(bound);
	whole.partFaces = 1u << 30;
	const size_t numWhole = SimplifyArrays(input.vertices, input.faces, whole).faces.size();
	// six parts: what the cut costs grows with the length of the borders, and
	// at the default part size it is a fraction of a percent
	Mesh::SimplifyParams parts = PartitionedParams(bound);
	parts.partFaces = 8192;
	const size_t numParts = SimplifyArrays(input.vertices, input.faces, parts).faces.size();
	EXPECT_LT(numWhole, input.faces.size() / 2);
	EXPECT_NEAR(static_cast<double>(numParts), static_cast<double>(numWhole), 0.05 * numWhole);
}

TEST(SimplifyPartitioned, LocksHoldAcrossThePartBorders)
{
	Mesh mesh = BumpySphere(17);
	// two openings, so there is a boundary to lock
	std::vector<Mesh::FIndex> removes;
	for (Mesh::FIndex f = 1000; f < 1040; ++f)
		removes.push_back(f);
	for (Mesh::FIndex f = 20000; f < 20030; ++f)
		removes.push_back(f);
	mesh.RemoveFaces(removes);
	mesh.RemoveUnreferencedVertices();
	const Mesh input = mesh;
	std::mt19937 rng(5);
	std::vector<uint8_t> locked(input.vertices.size());
	for (uint8_t& lock : locked)
		lock = rng() % 16 == 0;
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	Mesh::SimplifyParams params = PartitionedParams(bound);
	params.locked = locked;
	params.lockBoundary = true;
	mesh.TrackOrigins();
	mesh.Simplify(params);
	ASSERT_LT(mesh.faces.size(), input.faces.size());
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	Mesh probe = input;
	probe.ListHalfEdges();
	std::vector<uint8_t> mustStay(locked);
	for (Mesh::VIndex v = 0; v < input.vertices.size(); ++v)
		if (probe.halfMesh.VIsBoundary(v))
			mustStay[v] = 1;
	EXPECT_GT(std::count(mustStay.begin(), mustStay.end(), uint8_t(1)), std::count(locked.begin(), locked.end(), uint8_t(1)));
	ExpectLockedContract(input, mesh, mustStay);
}

TEST(SimplifyPartitioned, NonManifoldInputIsRepairedOrRefused)
{
	Mesh mesh = BumpySphere(19);
	// a second sphere touching the first in one vertex
	Mesh other = BumpySphere(19);
	const Mesh::VIndex numFirst = static_cast<Mesh::VIndex>(mesh.vertices.size());
	const Mesh::VIndex pinch = 5000;
	const Mesh::Vertex shift = mesh.vertices[pinch] * 2.f;
	for (Mesh::Vertex& v : other.vertices)
		v = shift - v; // point reflection through the pinch: touches there, winding kept
	mesh.Join(other);
	for (Mesh::Face& face : mesh.faces)
		for (int k = 0; k < 3; ++k)
			if (face[k] == numFirst + pinch)
				face[k] = pinch;
	const std::vector<float> bound(mesh.vertices.size(), 4e-6f);
	Mesh::SimplifyParams params = PartitionedParams(bound);
	params.repair = false;
	EXPECT_TRUE(SimplifyArrays(mesh.vertices, mesh.faces, params).refused);
	{ // a face target alone refuses it too
		Mesh::SimplifyParams byTarget;
		byTarget.target = 0.5f;
		byTarget.repair = false;
		Mesh copy = mesh;
		copy.Simplify(byTarget);
		EXPECT_EQ(copy.faces.size(), mesh.faces.size());
		EXPECT_EQ(copy.vertices.size(), mesh.vertices.size());
	}
	params.repair = true;
	std::vector<uint8_t> locked(mesh.vertices.size(), 0);
	locked[pinch] = 1;
	params.locked = locked;
	const SimplifyArraysResult result = SimplifyArrays(mesh.vertices, mesh.faces, params);
	ASSERT_FALSE(result.refused);
	ASSERT_LT(result.faces.size(), mesh.faces.size() / 2);
	// the locked pinch is there twice, once per sheet, both naming the input vertex
	EXPECT_EQ(std::count(result.vertexOrigins.begin(), result.vertexOrigins.end(), pinch), 2);
	// the unreferenced twin of the pinch is gone, nothing else names it
	EXPECT_EQ(std::count(result.vertexOrigins.begin(), result.vertexOrigins.end(), numFirst + pinch), 0);
	Mesh out;
	out.vertices = result.vertices;
	out.faces = result.faces;
	EXPECT_TRUE(out.BuildHalfEdges());
	EXPECT_TRUE(out.ValidateHalfMesh());
}

TEST(SimplifyPartitioned, NothingToDoIsReportedUnchanged)
{
	const Mesh input = corpus::UVSphere(16, 24);
	Mesh::SimplifyParams params;
	EXPECT_TRUE(SimplifyArrays(input.vertices, input.faces, params).unchanged); // no bound, no target
	const std::vector<float> zero(input.vertices.size(), 0.f);
	params.vertexMaxError = zero;
	const SimplifyArraysResult locked = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_FALSE(locked.unchanged);
	EXPECT_EQ(locked.faces.size(), input.faces.size()); // every vertex locked: all faces stay
	EXPECT_EQ(locked.vertices.size(), input.vertices.size());
}

// ---------------------------------------------------------------------------
// The rules of the bounded kernel, and the distance bound
// ---------------------------------------------------------------------------

// A wavy sheet with an open outline, n cells a side.
static Mesh WavySheet(unsigned n, uint32_t seed)
{
	Mesh mesh = corpus::GridPlane(n);
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> noise(-1.f, 1.f);
	for (Mesh::Vertex& v : mesh.vertices) {
		v /= static_cast<float>(n);
		v.z() = 0.02f * std::sin(9.f * v.x()) * std::cos(7.f * v.y()) + 2e-4f * noise(rng);
	}
	return mesh;
}

static std::vector<std::pair<Mesh::VIndex, Mesh::VIndex>> OpenEdges(const Mesh& mesh)
{
	std::map<std::pair<Mesh::VIndex, Mesh::VIndex>, int> count;
	for (const Mesh::Face& face : mesh.faces)
		for (int k = 0; k < 3; ++k)
			++count[{std::min(face[k], face[(k + 1) % 3]), std::max(face[k], face[(k + 1) % 3])}];
	std::vector<std::pair<Mesh::VIndex, Mesh::VIndex>> open;
	for (const auto& [edge, faces] : count)
		if (faces == 1)
			open.push_back(edge);
	return open;
}

static double DistanceToSegment(const Mesh::Vertex& point, const Mesh::Vertex& a, const Mesh::Vertex& b)
{
	const Eigen::Vector3d p = point.cast<double>(), from = a.cast<double>(), along = b.cast<double>() - from;
	const double lenSq = along.squaredNorm();
	const double t = lenSq > 0 ? std::clamp((p - from).dot(along) / lenSq, 0.0, 1.0) : 0.0;
	return (p - (from + along * t)).norm();
}

// Largest distance from `from` to the surface of `to`, by kind of sample.
struct Deviation
{
	double vertices{0}; // the vertices of `from`
	double edges{0}; // seven points along each of its edges
	double centroids{0};
	double middles{0}; // of the edges
};
static Deviation DeviationFrom(const Mesh& from, const Mesh& to)
{
	const TriangleBVH bvh(to);
	const auto distance = [&bvh](const Mesh::Vertex& p) { return static_cast<double>(bvh.NearestPoint(p).dist); };
	Deviation deviation;
	std::vector<std::pair<Mesh::VIndex, Mesh::VIndex>> edges;
	for (const Mesh::Face& face : from.faces) {
		for (int k = 0; k < 3; ++k)
			edges.emplace_back(std::minmax(face[k], face[(k + 1) % 3]));
		deviation.centroids = std::max(deviation.centroids, distance((from.vertices[face[0]] + from.vertices[face[1]] + from.vertices[face[2]]) / 3.f));
	}
	std::sort(edges.begin(), edges.end());
	edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
	std::vector<bool> seen(from.vertices.size());
	for (const auto& [first, second] : edges) {
		const Mesh::Vertex &a = from.vertices[first], &b = from.vertices[second];
		for (const Mesh::VIndex v : {first, second})
			if (!seen[v]) {
				seen[v] = true;
				deviation.vertices = std::max(deviation.vertices, distance(from.vertices[v]));
			}
		for (int i = 1; i < 8; ++i) {
			const double away = distance(a + (b - a) * (i / 8.f));
			deviation.edges = std::max(deviation.edges, away);
			if (i == 4)
				deviation.middles = std::max(deviation.middles, away);
		}
	}
	return deviation;
}

static double SmallestAngleDeg(const Mesh& mesh)
{
	double smallest = 180;
	for (const Mesh::Face& face : mesh.faces)
		for (int k = 0; k < 3; ++k) {
			const Eigen::Vector3d a = (mesh.vertices[face[(k + 1) % 3]] - mesh.vertices[face[k]]).cast<double>();
			const Eigen::Vector3d b = (mesh.vertices[face[(k + 2) % 3]] - mesh.vertices[face[k]]).cast<double>();
			smallest = std::min(smallest, std::acos(std::clamp(a.dot(b) / (a.norm() * b.norm()), -1.0, 1.0)) * 180 / std::numbers::pi);
		}
	return smallest;
}

// A vertex on an open edge never moves and leaves only along the boundary, while
// every input vertex the new open edge replaces stays within its bound of it.
TEST(SimplifyKernel, OpenBoundaryStaysWithinTheBound)
{
	const Mesh input = WavySheet(60, 3);
	const float boundSq = 1e-5f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	for (const ErrorBound mode : {ErrorBound::Quadric, ErrorBound::Distance})
		for (const unsigned partFaces : {1u << 30, 1024u}) { // in parts the outline crosses the borders
			SCOPED_TRACE(partFaces);
			SimplifyParams params;
			params.vertexMaxError = bound;
			params.bound = mode;
			params.partFaces = partFaces;
			const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
			ASSERT_LT(output.faces.size(), input.faces.size() / 2);
			Mesh mesh;
			mesh.vertices = output.vertices;
			mesh.faces = output.faces;
			const auto openOut = OpenEdges(mesh);
			const auto openIn = OpenEdges(input);
			ASSERT_LT(openOut.size(), openIn.size()); // the outline is decimated too
			std::vector<uint8_t> onOutline(mesh.vertices.size(), 0);
			for (const auto& [a, b] : openOut)
				onOutline[a] = onOutline[b] = 1;
			for (size_t v = 0; v < mesh.vertices.size(); ++v)
				if (onOutline[v])
					EXPECT_NE(output.vertexOrigins[v], math::NO_ID) << "outline vertex " << v << " moved";
			double worst = 0;
			for (const auto& [a, b] : openIn)
				for (const Mesh::VIndex v : {a, b}) {
					double nearest = std::numeric_limits<double>::max();
					for (const auto& [c, d] : openOut)
						nearest = std::min(nearest, DistanceToSegment(input.vertices[v], mesh.vertices[c], mesh.vertices[d]));
					worst = std::max(worst, nearest);
				}
			EXPECT_LE(worst, std::sqrt(boundSq) * 1.0001);
		}
}

// An unlocked vertex may collapse onto a locked one, but never so that two
// locked vertices become neighbors.
TEST(SimplifyKernel, NoNewEdgeJoinsTwoLockedVertices)
{
	const Mesh input = WavySheet(60, 5);
	std::mt19937 rng(11);
	std::vector<uint8_t> locked(input.vertices.size());
	for (uint8_t& lock : locked)
		lock = rng() % 6 == 0;
	const std::vector<float> bound(input.vertices.size(), 1e-5f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.locked = locked;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	ASSERT_LT(output.faces.size(), input.faces.size());
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> lockedIn, lockedOut;
	for (const Mesh::Face& face : input.faces)
		for (int k = 0; k < 3; ++k) {
			const Mesh::VIndex a = face[k], b = face[(k + 1) % 3];
			if (locked[a] && locked[b])
				lockedIn.emplace(std::min(a, b), std::max(a, b));
		}
	for (const Mesh::Face& face : output.faces)
		for (int k = 0; k < 3; ++k) {
			const Mesh::VIndex a = output.vertexOrigins[face[k]], b = output.vertexOrigins[face[(k + 1) % 3]];
			if (a != math::NO_ID && b != math::NO_ID && locked[a] && locked[b])
				lockedOut.emplace(std::min(a, b), std::max(a, b));
		}
	EXPECT_EQ(lockedOut, lockedIn);
}

// A closed tetrahedron would collapse into two faces back to back and those
// into nothing: it stays, and the run ends.
TEST(SimplifyKernel, ATetrahedronIsLeftAsItIs)
{
	Mesh input = WavySheet(30, 7);
	Mesh small = corpus::TetrahedronMesh();
	for (Mesh::Vertex& v : small.vertices)
		v = v * 1e-3f + Mesh::Vertex(0.5f, 0.5f, 0.5f);
	const size_t numSheetVertices = input.vertices.size();
	input.Join(small);
	const std::vector<float> bound(input.vertices.size(), 1.f); // far above the tetrahedron's size
	for (const ErrorBound mode : {ErrorBound::Quadric, ErrorBound::Distance}) {
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = mode;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		size_t numSmall = 0;
		for (const Mesh::Face& face : output.faces) {
			const Mesh::VIndex origin = output.vertexOrigins[face[0]];
			numSmall += origin != math::NO_ID && origin >= numSheetVertices;
		}
		EXPECT_EQ(numSmall, 4u);
		Mesh mesh;
		mesh.vertices = output.vertices;
		mesh.faces = output.faces;
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
	}
}

// The shape guards: no face turns over, and no angle below the limit appears
// where the input had none.
TEST(SimplifyKernel, GuardsKeepOrientationAndAngles)
{
	const Mesh input = BumpySphere(21);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	SimplifyParams guarded;
	guarded.vertexMaxError = bound;
	guarded.partFaces = 1u << 30;
	guarded.minAngle = 15;
	SimplifyParams free = guarded;
	free.minAngle = 0;
	free.maxNormalChange = 0;
	Mesh with, without;
	{
		SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, guarded);
		with.vertices = std::move(output.vertices);
		with.faces = std::move(output.faces);
		output = SimplifyArrays(input.vertices, input.faces, free);
		without.vertices = std::move(output.vertices);
		without.faces = std::move(output.faces);
	}
	ASSERT_LT(with.faces.size(), input.faces.size() / 4);
	for (const Mesh::Face& face : with.faces) {
		const Eigen::Vector3f normal = (with.vertices[face[1]] - with.vertices[face[0]]).cross(with.vertices[face[2]] - with.vertices[face[0]]);
		const Eigen::Vector3f centroid = (with.vertices[face[0]] + with.vertices[face[1]] + with.vertices[face[2]]) / 3.f;
		EXPECT_GT(normal.dot(centroid), 0.f); // outward, as on the input sphere
	}
	// the input's own needles at the poles stay below any limit; away from them the guard holds its angle
	Mesh band = with;
	std::vector<Mesh::FIndex> polar;
	for (Mesh::FIndex f = 0; f < band.faces.size(); ++f) {
		const Mesh::Face& face = band.faces[f];
		if (std::abs(band.vertices[face[0]].normalized().y()) > 0.9f || std::abs(band.vertices[face[1]].normalized().y()) > 0.9f || std::abs(band.vertices[face[2]].normalized().y()) > 0.9f)
			polar.push_back(f);
	}
	band.RemoveFaces(polar);
	Mesh bandFree = without;
	polar.clear();
	for (Mesh::FIndex f = 0; f < bandFree.faces.size(); ++f) {
		const Mesh::Face& face = bandFree.faces[f];
		if (std::abs(bandFree.vertices[face[0]].normalized().y()) > 0.9f || std::abs(bandFree.vertices[face[1]].normalized().y()) > 0.9f || std::abs(bandFree.vertices[face[2]].normalized().y()) > 0.9f)
			polar.push_back(f);
	}
	bandFree.RemoveFaces(polar);
	EXPECT_GE(SmallestAngleDeg(band), 15.0 - 1e-3);
	EXPECT_LT(SmallestAngleDeg(bandFree), SmallestAngleDeg(band));
}

// ErrorBound::Distance: every input vertex within its bound of the output, and
// the output's vertices and edges within the bound of the input.
TEST(SimplifyDistance, BothSurfacesStayWithinTheBound)
{
	const float boundSq = 4e-6f;
	for (int shape = 0; shape < 3; ++shape) {
		SCOPED_TRACE(shape);
		Mesh input = shape == 0 ? BumpySphere(31) : shape == 1 ? WavySheet(80, 9)
		                                                       : corpus::CubeMesh(1.f);
		if (shape == 2)
			for (int level = 0; level < 5; ++level)
				input.SubdivideFaces(std::vector<bool>(input.faces.size(), true));
		const std::vector<float> bound(input.vertices.size(), boundSq);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.partFaces = 1u << 30;
		params.checkEdgeRecordsForTest = true;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		ASSERT_LT(output.faces.size(), input.faces.size() / 2);
		EXPECT_GT(output.maxError, 0.f);
		EXPECT_LE(output.maxError, 1.f);
		// the first phase under the quadric bound was measured whole
		EXPECT_GT(output.counters.numPhasedParts, 0u);
		// an input edge that passes over a face which holds neither of its ends
		// is on record there, and is tested again when that face changes
		EXPECT_GT(output.counters.numThroughEdges, 0u);
		EXPECT_EQ(output.numEdgePointsAdrift, 0u);
		Mesh mesh;
		mesh.vertices = output.vertices;
		mesh.faces = output.faces;
		const double limit = std::sqrt(boundSq) * 1.001;
		const Deviation toOutput = DeviationFrom(input, mesh), toInput = DeviationFrom(mesh, input);
		EXPECT_LE(toOutput.vertices, limit);
		EXPECT_LE(toInput.vertices, limit);
		EXPECT_LE(toInput.edges, limit);
		EXPECT_LE(toInput.centroids, limit);
		// the kernel holds the input's edges whole; the inside of a face follows
		// from that on these shapes
		EXPECT_LE(toOutput.middles, limit);
		EXPECT_LE(toOutput.edges, limit);
		EXPECT_LE(toOutput.centroids, limit * 1.25);
		ASSERT_EQ(output.vertexError.size(), output.vertices.size());
		for (size_t v = 0; v < output.vertices.size(); ++v)
			EXPECT_LE(output.vertexError[v], boundSq * 1.001f);
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
	}
}

// On a rough scan the first phase leaves places out of tolerance: it is run
// again with the input vertices around them held, and the bound holds.
TEST(SimplifyDistance, AFirstPhaseThatStraysIsRunAgainWithThePlaceHeld)
{
	Mesh file;
	const std::string path = TestMeshPath();
	if (!file.Load(path))
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	const Mesh& input = file;
	const float size = 1e-3f * static_cast<float>(BBoxDiag(input));
	const std::vector<float> bound(input.vertices.size(), size * size);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	params.partFaces = 4096;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_GT(output.counters.numPhasedParts, 0u);
	EXPECT_GT(output.counters.numPhaseRuns, output.counters.numPhasedParts);
	// (the edges on record at the faces of a part go with them into the next round)
	EXPECT_GT(output.numThroughCarried, 0u);
	EXPECT_LT(output.faces.size(), input.faces.size() / 2);
	Mesh mesh;
	mesh.vertices = output.vertices;
	mesh.faces = output.faces;
	const double limit = size * 1.001;
	const Deviation toOutput = DeviationFrom(input, mesh), toInput = DeviationFrom(mesh, input);
	EXPECT_LE(toOutput.vertices, limit);
	EXPECT_LE(toOutput.edges, limit);
	EXPECT_LE(toInput.vertices, limit);
	EXPECT_LE(toInput.edges, limit);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

// A face at an open edge that is turned against the input is tested whole only
// where the input ends under it; the edges and vertices of the two surfaces
// speak for the inside of any other. A steep sheet with a slot about as wide as
// the bound cut into its outline: both kinds occur, and every face at an open
// edge stays within the bound all over.
TEST(SimplifyDistance, AFaceIsTestedWholeWhereTheInputEndsUnderIt)
{
	const unsigned n = 80;
	Mesh input = WavySheet(n, 13);
	for (Mesh::Vertex& v : input.vertices)
		v.z() *= 4;
	std::vector<Mesh::Face> kept;
	for (const Mesh::Face& face : input.faces) {
		const Mesh::Vertex middle = (input.vertices[face[0]] + input.vertices[face[1]] + input.vertices[face[2]]) / 3.f;
		if (!(std::abs(middle.x() - 0.5f) < 0.5f / n && middle.y() < 0.4f))
			kept.push_back(face);
	}
	input.faces = kept;
	const float boundSq = 1e-4f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	params.partFaces = 1u << 30;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	ASSERT_LT(output.faces.size(), input.faces.size() / 2);
	EXPECT_GT(output.counters.numWholeFaces, 0u);
	EXPECT_LT(output.counters.numWholeFaces, output.counters.numTurnedFaces);
	Mesh mesh;
	mesh.vertices = output.vertices;
	mesh.faces = output.faces;
	std::vector<bool> open(mesh.vertices.size(), false);
	for (const auto& [a, b] : OpenEdges(mesh))
		open[a] = open[b] = true;
	const TriangleBVH bvh(input);
	const int steps = 16;
	double furthest = 0;
	for (const Mesh::Face& face : mesh.faces) {
		if (!open[face[0]] && !open[face[1]] && !open[face[2]])
			continue;
		for (int i = 0; i <= steps; ++i)
			for (int j = 0; i + j <= steps; ++j) {
				const Mesh::Vertex p = (mesh.vertices[face[0]] * static_cast<float>(i) + mesh.vertices[face[1]] * static_cast<float>(j) + mesh.vertices[face[2]] * static_cast<float>(steps - i - j)) / static_cast<float>(steps);
				furthest = std::max(furthest, static_cast<double>(bvh.NearestPoint(p).dist));
			}
	}
	EXPECT_LE(furthest, std::sqrt(boundSq) * 1.001);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

// SimplifyParams::wholeFaces: the inside of every face is within the bound of
// the input too. Without it a face can cut through a body a few tolerances
// thick, with its edges and the input around it within the bound.
TEST(SimplifyDistance, WholeFacesHoldTheInsideOfEachFace)
{
	const std::string path = TestMeshPath();
	if (!std::filesystem::exists(path))
		GTEST_SKIP() << "tests/data/mesh.ply not found at: " << path;
	Mesh input;
	ASSERT_TRUE(input.Load(path));
	std::vector<float> lengths;
	for (const Mesh::Face& face : input.faces)
		for (int c = 0; c < 3; ++c)
			lengths.push_back((input.vertices[face[c]] - input.vertices[face[(c + 1) % 3]]).norm());
	std::nth_element(lengths.begin(), lengths.begin() + lengths.size() / 2, lengths.end());
	const float tolerance = 2 * lengths[lengths.size() / 2];
	const std::vector<float> bound(input.vertices.size(), tolerance * tolerance);
	const TriangleBVH bvh(input);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	// the furthest point of a grid over each face of the output from the input
	const auto Furthest = [&](const SimplifyArraysResult& output) {
		const int steps = 16;
		double furthest = 0;
		for (const Mesh::Face& face : output.faces)
			for (int i = 0; i <= steps; ++i)
				for (int j = 0; i + j <= steps; ++j) {
					const Mesh::Vertex p = (output.vertices[face[0]] * static_cast<float>(i) + output.vertices[face[1]] * static_cast<float>(j) + output.vertices[face[2]] * static_cast<float>(steps - i - j)) / static_cast<float>(steps);
					furthest = std::max(furthest, static_cast<double>(bvh.NearestPoint(p).dist));
				}
		return furthest;
	};
	const SimplifyArraysResult plain = SimplifyArrays(input.vertices, input.faces, params);
	params.wholeFaces = true;
	const SimplifyArraysResult whole = SimplifyArrays(input.vertices, input.faces, params);
	// what the option is for: on this mesh the edges alone leave a face out
	EXPECT_GT(Furthest(plain), tolerance * 1.05);
	EXPECT_LE(Furthest(whole), tolerance * 1.001);
	// most faces have the input straight under them; the rest are cut in pieces
	EXPECT_GT(whole.counters.numCutFaces, 0u);
	EXPECT_LT(whole.counters.numCutFaces, whole.counters.numFollowedFaces);
	EXPECT_NEAR(static_cast<double>(whole.faces.size()), static_cast<double>(plain.faces.size()), 0.05 * plain.faces.size());
	EXPECT_LE(whole.maxError, 1.f);
	Mesh mesh;
	mesh.vertices = whole.vertices;
	mesh.faces = whole.faces;
	EXPECT_LE(DeviationFrom(input, mesh).vertices, tolerance * 1.001);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	// the parts and their borders decide the same for any thread count
	params.threads = 1;
	const SimplifyArraysResult serial = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_EQ(serial.faces.size(), whole.faces.size());
	EXPECT_TRUE(std::equal(serial.vertices.begin(), serial.vertices.end(), whole.vertices.begin(), whole.vertices.end()));
}

// The slivers around a vertex of many faces only graze a face next to it: the
// input under the face is still found, and few faces are cut in pieces.
TEST(SimplifyDistance, WholeFacesFollowTheInputAroundAVertexOfManyFaces)
{
	const unsigned rim = 600;
	Mesh input;
	input.vertices = {{0, 0, 1}, {0, 0, -1}};
	for (unsigned i = 0; i < rim; ++i) {
		const float angle = 2 * std::numbers::pi_v<float> * i / rim;
		input.vertices.emplace_back(std::cos(angle), std::sin(angle), 0.f);
	}
	for (unsigned i = 0; i < rim; ++i) {
		const Mesh::VIndex a = 2 + i, b = 2 + (i + 1) % rim;
		input.faces.emplace_back(0u, a, b);
		input.faces.emplace_back(1u, b, a);
	}
	const std::vector<float> bound(input.vertices.size(), 1e-6f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	params.wholeFaces = true;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_LT(output.faces.size(), input.faces.size() / 4);
	EXPECT_LT(output.counters.numCutFaces, output.counters.numFollowedFaces);
}

// The quadric bound does not hold the distance: the distance bound is what
// makes the difference, at the price of some faces.
TEST(SimplifyDistance, HoldsWhereTheQuadricBoundDoesNot)
{
	const Mesh input = BumpySphere(33);
	const float boundSq = 4e-6f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.partFaces = 1u << 30;
	Mesh quadric, distance;
	{
		SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		quadric.vertices = std::move(output.vertices);
		quadric.faces = std::move(output.faces);
		params.bound = ErrorBound::Distance;
		output = SimplifyArrays(input.vertices, input.faces, params);
		distance.vertices = std::move(output.vertices);
		distance.faces = std::move(output.faces);
	}
	EXPECT_GT(DeviationFrom(input, quadric).vertices, std::sqrt(boundSq));
	EXPECT_LE(DeviationFrom(input, distance).vertices, std::sqrt(boundSq) * 1.001);
	EXPECT_GT(distance.faces.size(), quadric.faces.size());
}

// Cut into parts, the second round is measured against the input too.
TEST(SimplifyDistance, HoldsAcrossThePartBordersForAnyThreadCount)
{
	const Mesh input = BumpySphere(35);
	const float boundSq = 4e-6f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	Mesh::SimplifyParams params = PartitionedParams(bound, 1);
	params.bound = ErrorBound::Distance;
	params.checkEdgeRecordsForTest = true;
	const SimplifyArraysResult one = SimplifyArrays(input.vertices, input.faces, params);
	// an edge two pieces of the second round hold between them is held whole
	EXPECT_EQ(one.numEdgePointsAdrift, 0u);
	for (const unsigned threads : {2u, 8u}) {
		params.threads = threads;
		const SimplifyArraysResult more = SimplifyArrays(input.vertices, input.faces, params);
		ASSERT_EQ(more.vertices.size(), one.vertices.size());
		ASSERT_EQ(more.faces.size(), one.faces.size());
		EXPECT_EQ(std::memcmp(more.vertices.data(), one.vertices.data(), one.vertices.size() * sizeof(Mesh::Vertex)), 0);
		EXPECT_EQ(std::memcmp(more.faces.data(), one.faces.data(), one.faces.size() * sizeof(Mesh::Face)), 0);
		EXPECT_EQ(more.vertexError, one.vertexError);
	}
	Mesh mesh;
	mesh.vertices = one.vertices;
	mesh.faces = one.faces;
	const double limit = std::sqrt(boundSq) * 1.001;
	// the lists of edge points cross the stitch with those of the vertices
	const Deviation toOutput = DeviationFrom(input, mesh);
	EXPECT_LE(toOutput.vertices, limit);
	EXPECT_LE(toOutput.middles, limit);
	const Deviation toInput = DeviationFrom(mesh, input);
	EXPECT_LE(toInput.vertices, limit);
	EXPECT_LE(toInput.edges, limit);
	EXPECT_LE(one.maxError, 1.f);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	// Cutting costs few faces. (over several meshes: a small one may gain or lose more
	// by the order of its collapses)
	params.threads = 0;
	params.checkEdgeRecordsForTest = false;
	double numWhole = 0, numParts = 0;
	for (const uint32_t seed : {35u, 36u, 37u}) {
		const Mesh sphere = BumpySphere(seed);
		params.partFaces = 1u << 30;
		numWhole += SimplifyArrays(sphere.vertices, sphere.faces, params).faces.size();
		params.partFaces = 8192;
		numParts += SimplifyArrays(sphere.vertices, sphere.faces, params).faces.size();
	}
	EXPECT_NEAR(numParts, numWhole, 0.04 * numWhole);
}

// where a run against a reference is the same contract
static std::vector<SimplifyDevice> Devices()
{
	return GpuAvailable() ? std::vector<SimplifyDevice>{SimplifyDevice::Cpu, SimplifyDevice::Gpu} : std::vector<SimplifyDevice>{SimplifyDevice::Cpu};
}

// what the error against a reference may come to
static float ErrorLimit(SimplifyDevice device) { return device == SimplifyDevice::Gpu ? 1.0003f : 1.f; }

// A later pass measured against the first input has the whole bound again and
// stays within it; where the reference does not reach, the mesh stays as it is.
TEST(SimplifyDistance, AReferenceMeasuresALaterPassAgainstTheFirstInput)
{
	const Mesh raw = BumpySphere(37);
	const float boundSq = 4e-6f;
	const std::vector<float> rawBound(raw.vertices.size(), boundSq), quarter(raw.vertices.size(), boundSq / 4); // half the distance
	SimplifyParams params;
	params.vertexMaxError = quarter;
	params.bound = ErrorBound::Distance;
	const SimplifyArraysResult first = SimplifyArrays(raw.vertices, raw.faces, params);
	ASSERT_LT(first.faces.size(), raw.faces.size() / 2);
	const std::vector<float> full(first.vertices.size(), boundSq);
	params.vertexMaxError = full;
	params.reference = {raw.vertices, raw.faces, rawBound};
	params.checkEdgeRecordsForTest = true;
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		params.reference.faces = raw.faces;
		const SimplifyArraysResult second = SimplifyArrays(first.vertices, first.faces, params);
		ASSERT_FALSE(second.unchanged);
		// the edges of the reference that pass over a face are on record from the start
		EXPECT_EQ(second.counters.numThroughEdges > 0, device == SimplifyDevice::Cpu);
		EXPECT_EQ(second.numEdgePointsAdrift, 0u);
		EXPECT_LT(second.faces.size(), first.faces.size());
		EXPECT_GT(second.maxError, 0.f);
		EXPECT_LE(second.maxError, ErrorLimit(params.device));
		Mesh mesh;
		mesh.vertices = second.vertices;
		mesh.faces = second.faces;
		const double limit = std::sqrt(boundSq) * 1.001;
		const Deviation toResult = DeviationFrom(raw, mesh), toRaw = DeviationFrom(mesh, raw);
		EXPECT_LE(toResult.vertices, limit);
		EXPECT_LE(toResult.edges, limit);
		EXPECT_LE(toRaw.vertices, limit);
		EXPECT_LE(toRaw.edges, limit);
		for (const float value : second.vertexError)
			EXPECT_LE(value, boundSq * 1.001f);
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
		// the thread count changes nothing
		params.threads = 1;
		const SimplifyArraysResult single = SimplifyArrays(first.vertices, first.faces, params);
		EXPECT_EQ(single.faces.size(), second.faces.size());
		EXPECT_TRUE(single.vertices == second.vertices);
		// with the upper half of the reference alone, the lower half is left alone
		std::vector<Mesh::Face> upper;
		for (const Mesh::Face& face : raw.faces)
			if (raw.vertices[face[0]].z() + raw.vertices[face[1]].z() + raw.vertices[face[2]].z() > 0)
				upper.push_back(face);
		params.reference.faces = upper;
		const SimplifyArraysResult half = SimplifyArrays(first.vertices, first.faces, params);
		ASSERT_FALSE(half.unchanged);
		EXPECT_LT(half.faces.size(), first.faces.size());
		const auto Below = [](const std::vector<Mesh::Vertex>& vertices, const std::vector<Mesh::Face>& faces) {
			std::multiset<std::array<float, 9>> below;
			for (const Mesh::Face& face : faces) {
				if (!(vertices[face[0]].z() < -0.1f && vertices[face[1]].z() < -0.1f && vertices[face[2]].z() < -0.1f))
					continue;
				std::array<float, 9> key;
				for (int c = 0; c < 3; ++c)
					for (int axis = 0; axis < 3; ++axis)
						key[3 * c + axis] = vertices[face[c]][axis];
				below.insert(key);
			}
			return below;
		};
		EXPECT_TRUE(Below(first.vertices, first.faces) == Below(half.vertices, half.faces));
	}
}

// An edge of the reference that is not followed over the faces of the mesh as it
// comes, here a crumpled sheet with holes, is held by the faces that hold a piece
// of it.
TEST(SimplifyDistance, AReferenceEdgeThatIsNotFollowedIsHeldInPieces)
{
	const unsigned n = 64;
	const float tolerance = 1.2f / n;
	for (const uint32_t seed : {44u, 45u}) {
		SCOPED_TRACE(seed);
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> noise(-1.f, 1.f);
		Mesh raw = corpus::GridPlane(n);
		for (Mesh::Vertex& v : raw.vertices) {
			v /= static_cast<float>(n);
			for (int axis = 2; axis >= 0; --axis)
				v[axis] += 0.8f * tolerance * noise(rng);
		}
		std::erase_if(raw.faces, [&](const Mesh::Face&) { return noise(rng) < -0.96f; });
		const std::vector<float> rawBound(raw.vertices.size(), tolerance * tolerance);
		SimplifyParams params;
		params.vertexMaxError = rawBound;
		params.bound = ErrorBound::Distance;
		const SimplifyArraysResult first = SimplifyArrays(raw.vertices, raw.faces, params);
		const std::vector<float> bound(first.vertices.size(), tolerance * tolerance);
		params.vertexMaxError = bound;
		params.reference = {raw.vertices, raw.faces, rawBound};
		params.checkEdgeRecordsForTest = true;
		for (const SimplifyDevice device : Devices()) {
			SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
			params.device = device;
			const SimplifyArraysResult second = SimplifyArrays(first.vertices, first.faces, params);
			ASSERT_FALSE(second.unchanged);
			EXPECT_LT(second.faces.size(), first.faces.size());
			EXPECT_EQ(second.numEdgePointsAdrift, 0u);
			Mesh mesh;
			mesh.vertices = second.vertices;
			mesh.faces = second.faces;
			EXPECT_LE(DeviationFrom(raw, mesh).edges, tolerance * 1.001);
		}
	}
}

// The largest distance between a mesh and its reference, both ways, over the
// vertices and along the edges of either.
static double LargestDeviation(const Mesh& mesh, const Mesh& reference)
{
	const Deviation toReference = DeviationFrom(mesh, reference), toMesh = DeviationFrom(reference, mesh);
	return std::max({toReference.vertices, toReference.edges, toMesh.vertices, toMesh.edges});
}

static Mesh MeshOf(const SimplifyArraysResult& result)
{
	Mesh mesh;
	mesh.vertices = result.vertices;
	mesh.faces = result.faces;
	return mesh;
}

// A grid of nx by ny cells over a rectangle, its inside vertices moved about and
// its cells cut either way.
static Mesh ScatteredGrid(unsigned nx, unsigned ny, float width, float depth, std::mt19937& rng)
{
	std::uniform_real_distribution<float> shift(-0.35f, 0.35f);
	Mesh mesh;
	for (unsigned j = 0; j <= ny; ++j)
		for (unsigned i = 0; i <= nx; ++i) {
			const float x = i + (i > 0 && i < nx ? shift(rng) : 0.f), y = j + (j > 0 && j < ny ? shift(rng) : 0.f);
			mesh.vertices.emplace_back(x * width / nx, y * depth / ny, 0.f);
		}
	for (unsigned j = 0; j < ny; ++j)
		for (unsigned i = 0; i < nx; ++i) {
			const unsigned a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
			if (rng() & 1) {
				mesh.faces.emplace_back(a, b, c);
				mesh.faces.emplace_back(b, d, c);
			} else {
				mesh.faces.emplace_back(a, b, d);
				mesh.faces.emplace_back(a, d, c);
			}
		}
	return mesh;
}

// The ridge of a thin roof is one edge of the reference, from the held outline of
// the mesh, or from next to it, over the mesh and out at its other end: it does
// not count as gone where it starts.
TEST(SimplifyDistance, AnEdgeOfTheReferenceLeavesOnlyWhereItIsGoneForGood)
{
	const std::vector<Mesh::Vertex> refVertices{{0, -0.15f, 0}, {0, 0, 1}, {0, 0.15f, 0}, {10, -0.15f, 0}, {10, 0, 1}, {10, 0.15f, 0}};
	const std::vector<Mesh::Face> refFaces{{0, 3, 4}, {0, 4, 1}, {1, 4, 5}, {1, 5, 2}};
	const float tolerance = 0.2f;
	const std::vector<float> refBound(refVertices.size(), tolerance * tolerance);
	for (const float from : {0.f, -0.1f}) {
		SCOPED_TRACE(from);
		Mesh input = corpus::GridPlane(24);
		for (Mesh::Vertex& v : input.vertices)
			v = Mesh::Vertex(from + (6 - from) * v.x() / 24, 0.15f * (v.y() / 12 - 1), 1 - std::abs(v.y() / 12 - 1));
		const std::vector<float> bound(input.vertices.size(), tolerance * tolerance);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.reference = {refVertices, refFaces, refBound};
		params.lockBoundary = true;
		params.maxNormalChange = 0; // the distance alone keeps the ridge
		params.minAngle = 0;
		params.checkEdgeRecordsForTest = true;
		for (const SimplifyDevice device : Devices()) {
			SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
			params.device = device;
			const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
			EXPECT_LT(output.faces.size(), input.faces.size() / 2);
			EXPECT_EQ(output.numEdgePointsAdrift, 0u);
			const Mesh mesh = MeshOf(output);
			const TriangleBVH bvh(mesh);
			for (int i = 0; i <= 60; ++i)
				EXPECT_LE(bvh.NearestPoint(Mesh::Vertex(i * 0.1f, 0, 1)).dist, tolerance * 1.001f) << i;
		}
	}
}

// The outline of a mesh is decimated also where its vertices sit on none of the
// reference: here the rim of a disc against the same disc, turned by half a step.
TEST(SimplifyDistance, AnOpenEdgeNeedsNoVertexOfTheReference)
{
	constexpr unsigned kRim = 120, kRings = 12;
	const auto Disc = [](float phase) {
		Mesh disc;
		disc.vertices.emplace_back(0.f, 0.f, 0.f);
		for (unsigned ring = 1; ring <= kRings; ++ring)
			for (unsigned i = 0; i < kRim; ++i) {
				const float angle = 6.2831853f * (static_cast<float>(i) + phase) / kRim, radius = 10.f * static_cast<float>(ring) / kRings;
				disc.vertices.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0.f);
			}
		for (unsigned i = 0; i < kRim; ++i) {
			const unsigned next = (i + 1) % kRim;
			disc.faces.emplace_back(0u, 1 + i, 1 + next);
			for (unsigned ring = 0; ring + 1 < kRings; ++ring) {
				const unsigned a = 1 + ring * kRim + i, b = 1 + ring * kRim + next;
				disc.faces.emplace_back(a, a + kRim, b);
				disc.faces.emplace_back(b, a + kRim, b + kRim);
			}
		}
		return disc;
	};
	const Mesh input = Disc(0.5f), reference = Disc(0);
	const float tolerance = 0.1f;
	const std::vector<float> bound(input.vertices.size(), tolerance * tolerance);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		params.reference = {};
		const size_t numAlone = SimplifyArrays(input.vertices, input.faces, params).faces.size();
		params.reference = {reference.vertices, reference.faces, bound};
		params.checkEdgeRecordsForTest = true;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		EXPECT_LT(output.faces.size(), numAlone + numAlone / 2);
		EXPECT_EQ(output.numEdgePointsAdrift, 0u);
		EXPECT_LE(LargestDeviation(MeshOf(output), reference), tolerance * 1.001);
	}
}

// How far an edge of the reference is from the mesh is told to a share of that
// distance: where it is next to nothing, not in ever smaller pieces.
TEST(SimplifyDistance, AReferenceNextToTheMeshTakesNoLonger)
{
	const auto Seconds = [](float slope) {
		// a grid that misses the ridge of a roof of four triangles
		Mesh input = corpus::GridPlane(41);
		std::mt19937 rng(1);
		for (Mesh::Vertex& v : input.vertices) {
			const bool inside = v.x() > 0 && v.x() < 41 && v.y() > 0 && v.y() < 41;
			const float y = (v.y() + (inside ? 0.3f * (static_cast<float>(rng() % 2001) / 1000 - 1) : 0.f)) / 41 - 0.5f;
			v = Mesh::Vertex(v.x() / 41, y, -slope * std::abs(y));
		}
		const float low = -slope / 2;
		const std::vector<Mesh::Vertex> refVertices{{0, -0.5f, low}, {1, -0.5f, low}, {0, 0, 0}, {1, 0, 0}, {0, 0.5f, low}, {1, 0.5f, low}};
		const std::vector<Mesh::Face> refFaces{{0, 1, 3}, {0, 3, 2}, {2, 3, 5}, {2, 5, 4}};
		const std::vector<float> bound(input.vertices.size(), 1e-4f), refBound(refVertices.size(), 1e-4f);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.reference = {refVertices, refFaces, refBound};
		const auto start = std::chrono::steady_clock::now();
		EXPECT_LE(SimplifyArrays(input.vertices, input.faces, params).maxError, 1.f);
		return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	};
	const double apart = Seconds(0.1f);
	EXPECT_LT(Seconds(1e-7f), 30 * apart);
}

// The repair may leave nothing to measure or to decimate.
TEST(SimplifyDistance, AReferenceForAMeshWithoutAFace)
{
	const std::vector<Mesh::Vertex> vertices{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
	const std::vector<Mesh::Face> degenerate{{0, 0, 1}, {1, 1, 2}}, face{{0, 1, 2}};
	const std::vector<float> bound(3, 1e-2f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	params.reference = {vertices, face, bound};
	for (const float target : {1.f, 0.5f, 100.f}) {
		SCOPED_TRACE(target);
		params.target = target;
		const SimplifyArraysResult output = SimplifyArrays(vertices, degenerate, params);
		EXPECT_FALSE(output.unchanged);
		EXPECT_TRUE(output.faces.empty());
		EXPECT_TRUE(output.vertices.empty());
	}
}

// Edges of the reference longer than the faces of the mesh pass over many of them,
// from part to part: all of each is held.
TEST(SimplifyPartitioned, TheEdgesOfACoarserReferenceAreHeldFromPartToPart)
{
	for (const uint32_t seed : {3u, 7u}) {
		SCOPED_TRACE(seed);
		std::mt19937 rng(seed);
		Mesh reference = ScatteredGrid(16, 32, 20, 20, rng), input = ScatteredGrid(64, 64, 20, 20, rng);
		for (Mesh::Vertex& v : reference.vertices)
			v.z() = 0.6f * std::sin(1.3f * v.x()) * std::cos(v.y());
		const TriangleBVH surface(reference);
		for (Mesh::Vertex& v : input.vertices)
			v.z() = 10 - surface.IntersectedPoint(Eigen::ParametrizedLine<float, 3>(Mesh::Vertex(v.x(), v.y(), 10), Mesh::Vertex(0, 0, -1))).dist;
		const float tolerance = 0.2f;
		const std::vector<float> bound(input.vertices.size(), tolerance * tolerance), refBound(reference.vertices.size(), tolerance * tolerance);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.reference = {reference.vertices, reference.faces, refBound};
		params.lockBoundary = true;
		params.partFaces = 300;
		params.checkEdgeRecordsForTest = true;
		for (const SimplifyDevice device : Devices()) {
			SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
			params.device = device;
			const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
			EXPECT_EQ(output.numChunks > 1, device == SimplifyDevice::Cpu);
			EXPECT_LT(output.faces.size(), input.faces.size() * 3 / 4);
			EXPECT_EQ(output.numEdgePointsAdrift, 0u);
			EXPECT_LE(output.maxError, ErrorLimit(device));
			EXPECT_LE(LargestDeviation(MeshOf(output), reference), tolerance * 1.001);
		}
	}
}

// With wholeFaces a face in a part is held to the reference all over, also where
// the reference has holes under it.
TEST(SimplifyPartitioned, WholeFacesHoldAgainstAReferenceInParts)
{
	for (const uint32_t seed : {0u, 1u}) {
		SCOPED_TRACE(seed);
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> place(0, 60);
		const unsigned n = 120;
		Mesh reference = corpus::GridPlane(n);
		std::vector<Mesh::Vertex> holes(40);
		for (Mesh::Vertex& hole : holes)
			hole = Mesh::Vertex(place(rng), place(rng), 0);
		for (Mesh::Vertex& v : reference.vertices)
			v = Mesh::Vertex(v.x() / 2, v.y() / 2, 0);
		std::erase_if(reference.faces, [&](const Mesh::Face& face) {
			return std::any_of(holes.begin(), holes.end(), [&](const Mesh::Vertex& hole) {
				for (int c = 0; c < 3; ++c)
					if ((reference.vertices[face[c]] - hole).norm() < 0.95f)
						return true;
				return false;
			});
		});
		const Mesh input = ScatteredGrid(15, 60, 60, 60, rng);
		const float tolerance = 1;
		const std::vector<float> bound(input.vertices.size(), tolerance), refBound(reference.vertices.size(), tolerance);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.wholeFaces = true;
		params.reference = {reference.vertices, reference.faces, refBound};
		params.partFaces = 300;
		const Mesh mesh = MeshOf(SimplifyArrays(input.vertices, input.faces, params));
		EXPECT_LT(mesh.faces.size(), input.faces.size() / 2);
		// the faces that are new, all over
		std::set<std::array<float, 9>> given;
		const auto KeyOf = [](const Mesh& of, const Mesh::Face& face) {
			std::array<float, 9> key;
			for (int c = 0; c < 3; ++c)
				for (int axis = 0; axis < 3; ++axis)
					key[3 * c + axis] = of.vertices[face[c]][axis];
			return key;
		};
		for (const Mesh::Face& face : input.faces)
			for (int c = 0; c < 3; ++c)
				given.insert(KeyOf(input, Mesh::Face(face[c], face[(c + 1) % 3], face[(c + 2) % 3])));
		const TriangleBVH surface(reference);
		float most = 0;
		for (const Mesh::Face& face : mesh.faces) {
			if (given.count(KeyOf(mesh, face)))
				continue;
			for (int i = 1; i < 20; ++i)
				for (int j = 1; i + j < 20; ++j)
					most = std::max(most, surface.NearestPoint((mesh.vertices[face[0]] * float(20 - i - j) + mesh.vertices[face[1]] * float(i) + mesh.vertices[face[2]] * float(j)) / 20.f).dist);
		}
		EXPECT_LE(most, tolerance * 1.001f);
	}
}

// With a reference there are two bounds at a place, that of the mesh and that of
// the reference under it: the smaller one holds. A triangle of the reference may
// be larger than the mesh.
TEST(SimplifyDistance, TheSmallerOfTheTwoBoundsHolds)
{
	const Mesh raw = WavySheet(60, 5);
	const float boundSq = 4e-6f;
	const std::vector<float> rawBound(raw.vertices.size(), boundSq), quarter(raw.vertices.size(), boundSq / 4), wide(raw.vertices.size(), boundSq * 16);
	SimplifyParams params;
	params.vertexMaxError = quarter;
	params.bound = ErrorBound::Distance;
	const SimplifyArraysResult first = SimplifyArrays(raw.vertices, raw.faces, params);
	const std::vector<float> bound(first.vertices.size(), boundSq), wideBound(first.vertices.size(), boundSq * 16);
	const auto Second = [&](const std::vector<float>& ofMesh, const std::vector<float>& ofReference) {
		params.vertexMaxError = ofMesh;
		params.reference = {raw.vertices, raw.faces, ofReference};
		const SimplifyArraysResult second = SimplifyArrays(first.vertices, first.faces, params);
		EXPECT_FALSE(second.unchanged);
		EXPECT_LT(second.faces.size(), first.faces.size());
		EXPECT_LE(second.maxError, ErrorLimit(params.device));
		EXPECT_EQ(second.vertexMaxError.front(), ofMesh.front());
		return second;
	};
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		const SimplifyArraysResult agreeing = Second(bound, rawBound);
		const double limit = std::sqrt(boundSq) * 1.001;
		EXPECT_LE(LargestDeviation(MeshOf(agreeing), raw), limit);
		// four times the distance for the reference: held to the bound of the mesh
		EXPECT_LE(LargestDeviation(MeshOf(Second(bound, wide)), raw), limit);
		// four times the distance for the mesh: held to the bound of the reference
		EXPECT_TRUE(MeshOf(Second(wideBound, rawBound)).vertices == agreeing.vertices);
		// for both: neither holds it back
		EXPECT_GT(LargestDeviation(MeshOf(Second(wideBound, wide)), raw), limit);
	}

	Mesh flat = WavySheet(40, 5);
	for (Mesh::Vertex& v : flat.vertices)
		v.z() = 0;
	const std::vector<float> flatBound(flat.vertices.size(), 1e-5f), cornerBound(3, 1e-5f);
	const std::vector<Mesh::Vertex> corners{{-1, -1, 0}, {4, -1, 0}, {-1, 4, 0}};
	const std::vector<Mesh::Face> one{{0u, 1u, 2u}};
	params.vertexMaxError = flatBound;
	params.reference = {corners, one, cornerBound};
	for (const SimplifyDevice device : Devices()) {
		params.device = device;
		EXPECT_LT(SimplifyArrays(flat.vertices, flat.faces, params).faces.size(), 20u);
	}
}

// What is reported is the distance to the reference, also of what no collapse
// touched: here every vertex is locked and nothing is removed.
TEST(SimplifyDistance, WithAReferenceTheErrorIsThatOfTheWholeOutput)
{
	const Mesh raw = WavySheet(60, 5);
	const float boundSq = 4e-6f;
	const std::vector<float> rawBound(raw.vertices.size(), boundSq), quarter(raw.vertices.size(), boundSq / 4);
	SimplifyParams params;
	params.vertexMaxError = quarter;
	params.bound = ErrorBound::Distance;
	const SimplifyArraysResult first = SimplifyArrays(raw.vertices, raw.faces, params);
	const std::vector<float> bound(first.vertices.size(), boundSq);
	const std::vector<uint8_t> all(first.vertices.size(), 1);
	params.vertexMaxError = bound;
	params.locked = all;
	params.reference = {raw.vertices, raw.faces, rawBound};
	const double sampled = LargestDeviation(MeshOf(first), raw) / std::sqrt(boundSq);
	ASSERT_GT(sampled, 0.3);
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		for (const unsigned partFaces : {1u << 30, 64u}) { // in one part, and in several
			SCOPED_TRACE(partFaces);
			params.partFaces = partFaces;
			const SimplifyArraysResult held = SimplifyArrays(first.vertices, first.faces, params);
			EXPECT_EQ(held.faces.size(), first.faces.size());
			// (on the GPU to the face that holds a place, which another may be nearer than)
			const double slack = device == SimplifyDevice::Gpu ? 1 - sampled : 0.05 * sampled;
			EXPECT_LE(held.maxError, sampled + slack);
			EXPECT_GE(held.maxError, 0.95 * sampled);
			ASSERT_EQ(held.vertexError.size(), held.vertices.size());
			const float largest = *std::max_element(held.vertexError.begin(), held.vertexError.end());
			EXPECT_LE(std::sqrt(largest / boundSq), sampled + slack + 1e-4);
			EXPECT_GE(std::sqrt(largest / boundSq), 0.95 * sampled);
		}
	}
}

// The distance of a vertex that its own bound puts out of reach of the reference is
// not among the errors, of which the edges next to it leave no more than that bound.
// Nothing moves here.
TEST(SimplifyDistance, TheErrorLeavesOutWhatIsOutOfReach)
{
	const Mesh reference = corpus::GridPlane(20);
	Mesh input = reference;
	const unsigned away = 10 * 21 + 10;
	input.vertices[away].z() = 0.3f;
	const std::vector<float> refBound(input.vertices.size(), 0.25f);
	std::vector<float> bound(refBound);
	bound[away] = 0.01f;
	const std::vector<uint8_t> all(input.vertices.size(), 1);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	params.locked = all;
	params.reference = {reference.vertices, reference.faces, refBound};
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		const float limit = ErrorLimit(device);
		EXPECT_EQ(output.faces.size(), input.faces.size());
		EXPECT_LE(output.maxError, limit);
		EXPECT_LE(*std::max_element(output.vertexError.begin(), output.vertexError.end()), bound[away] * limit * limit * 1.00001f);
	}
}

// A run against a reference in parts: the same for any thread count, and within
// the bound across the borders, for a whole mesh and for a piece of a larger one
// whose outline is held, where the reference goes on.
TEST(SimplifyPartitioned, AReferenceIsSharedByTheParts)
{
	const Mesh raw = WavySheet(100, 21);
	const float boundSq = 1.2e-7f;
	const std::vector<float> rawBound(raw.vertices.size(), boundSq), quarter(raw.vertices.size(), boundSq / 4);
	SimplifyParams firstParams;
	firstParams.bound = ErrorBound::Distance;
	firstParams.vertexMaxError = quarter;
	const Mesh whole = MeshOf(SimplifyArrays(raw.vertices, raw.faces, firstParams));
	for (const bool cut : {false, true}) {
		SCOPED_TRACE(cut ? "a piece" : "the whole");
		Mesh start = whole, rest = whole;
		const auto Beyond = [&](const Mesh::Face& face) {
			return whole.vertices[face[0]].x() + whole.vertices[face[1]].x() + whole.vertices[face[2]].x() > 2.4f;
		};
		if (cut)
			std::erase_if(start.faces, Beyond);
		std::erase_if(rest.faces, [&](const Mesh::Face& face) { return !cut || !Beyond(face); });
		start.RemoveUnreferencedVertices();
		const std::vector<float> bound(start.vertices.size(), boundSq);
		SimplifyParams params;
		params.bound = ErrorBound::Distance;
		params.vertexMaxError = bound;
		params.lockBoundary = cut;
		params.reference = {raw.vertices, raw.faces, rawBound};
		params.partFaces = 512;
		params.checkEdgeRecordsForTest = true;
		params.threads = 1;
		const SimplifyArraysResult one = SimplifyArrays(start.vertices, start.faces, params);
		EXPECT_GT(one.numChunks, 0u); // of the round over the borders: it ran in parts
		EXPECT_LT(one.faces.size(), start.faces.size() * 9 / 10);
		EXPECT_GT(one.counters.numThroughEdges, 0u);
		EXPECT_EQ(one.numEdgePointsAdrift, 0u);
		EXPECT_LE(one.maxError, 1.f);
		Mesh mesh = MeshOf(one);
		const double limit = std::sqrt(boundSq) * 1.001;
		const Deviation toRaw = DeviationFrom(mesh, raw);
		EXPECT_LE(toRaw.vertices, limit);
		EXPECT_LE(toRaw.edges, limit);
		// with what the piece was cut from around it again
		const Mesh::VIndex base = static_cast<Mesh::VIndex>(rest.vertices.size());
		rest.vertices.insert(rest.vertices.end(), mesh.vertices.begin(), mesh.vertices.end());
		for (const Mesh::Face& face : mesh.faces)
			rest.faces.emplace_back(face[0] + base, face[1] + base, face[2] + base);
		const Deviation toResult = DeviationFrom(raw, rest);
		EXPECT_LE(toResult.vertices, limit);
		EXPECT_LE(toResult.edges, limit);
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
		params.threads = 8;
		const SimplifyArraysResult more = SimplifyArrays(start.vertices, start.faces, params);
		EXPECT_TRUE(more.vertices == one.vertices);
		EXPECT_TRUE(more.faces == one.faces);
		EXPECT_EQ(more.vertexError, one.vertexError);
		EXPECT_EQ(more.maxError, one.maxError);
		params.partFaces = 1u << 30;
		const size_t numWhole = SimplifyArrays(start.vertices, start.faces, params).faces.size();
		EXPECT_NEAR(static_cast<double>(one.faces.size()), static_cast<double>(numWhole), 0.06 * numWhole);
	}
}

// Far from the origin a tolerance can be finer than the coordinates: a piece of an
// edge is then not cut between two neighboring floats without end.
TEST(SimplifyDistance, AReferenceWithATolerancePastTheCoordinatesTerminates)
{
	Mesh raw = WavySheet(40, 5);
	for (Mesh::Vertex& v : raw.vertices)
		v = v * 100.f + Mesh::Vertex(1e6f, 1e6f, 1e6f);
	Mesh moved = raw;
	std::mt19937 rng(3);
	for (Mesh::Vertex& v : moved.vertices)
		v[rng() % 3] += 0.0625f * static_cast<float>(rng() % 3); // the floats next to it
	for (const float boundSq : {1e-6f, 1e-3f, 5e-3f, 2e-2f}) {
		SCOPED_TRACE(boundSq);
		const std::vector<float> bound(raw.vertices.size(), boundSq);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = ErrorBound::Distance;
		params.reference = {raw.vertices, raw.faces, bound};
		for (const SimplifyDevice device : Devices()) {
			SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
			params.device = device;
			for (const unsigned partFaces : {1u << 30, 512u}) {
				params.partFaces = partFaces;
				// (the GPU measures in floats, which are 1/16 apart here)
				const float limit = device == SimplifyDevice::Gpu ? 1 + 0.0625f / std::sqrt(boundSq) : 1.f;
				EXPECT_LE(SimplifyArrays(moved.vertices, moved.faces, params).maxError, limit);
			}
		}
	}
}

// A mesh further from its reference than the bound stays as it is, also where
// the reference is so far that no part of it is gathered.
TEST(SimplifyDistance, AReferenceOutOfReachLeavesTheMeshAsItIs)
{
	const Mesh input = WavySheet(40, 5);
	const std::vector<float> bound(input.vertices.size(), 1e-4f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	for (const SimplifyDevice device : Devices()) {
		SCOPED_TRACE(device == SimplifyDevice::Gpu ? "GPU" : "CPU");
		params.device = device;
		for (const float away : {0.2f, 50.f}) {
			SCOPED_TRACE(away);
			std::vector<Mesh::Vertex> reference = input.vertices;
			for (Mesh::Vertex& v : reference)
				v.z() += away;
			params.reference = {reference, input.faces, bound};
			Mesh mesh = input;
			mesh.Simplify(params);
			EXPECT_EQ(mesh.faces.size(), input.faces.size());
			EXPECT_EQ(mesh.vertices.size(), input.vertices.size());
			EXPECT_TRUE(mesh.BuildHalfEdges());
			EXPECT_TRUE(mesh.ValidateHalfMesh());
		}
	}
}

// The quadric bound works with what an earlier pass left of it: less is left,
// so less is removed.
TEST(SimplifyParams, SpentErrorLeavesLessOfTheQuadricBound)
{
	const Mesh input = BumpySphere(39);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	std::vector<float> spent(input.vertices.size(), 3e-6f);
	for (const unsigned partFaces : {1u << 30, 2048u}) {
		SCOPED_TRACE(partFaces);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.partFaces = partFaces;
		const SimplifyArraysResult fresh = SimplifyArrays(input.vertices, input.faces, params);
		params.vertexError = spent;
		const SimplifyArraysResult carried = SimplifyArrays(input.vertices, input.faces, params);
		EXPECT_GT(carried.faces.size(), fresh.faces.size());
		ASSERT_EQ(carried.vertexError.size(), carried.vertices.size());
		for (size_t v = 0; v < carried.vertices.size(); ++v)
			EXPECT_GE(carried.vertexError[v], 3e-6f * 0.999f); // never below what came in
		// what a fresh run reports is what the bound is tested against
		for (size_t v = 0; v < fresh.vertices.size(); ++v)
			EXPECT_LE(fresh.vertexError[v], 4e-6f * 1.001f);
	}
}

TEST(SimplifyParams, DistanceBoundAndSpentErrorNeedABoundAndExcludeEachOther)
{
	const Mesh input = BumpySphere(41);
	Mesh mesh = input;
	Mesh::SimplifyParams params;
	params.target = 0.5f;
	params.bound = ErrorBound::Distance;
	mesh.Simplify(params);
	EXPECT_EQ(mesh.faces.size(), input.faces.size());
	const std::vector<float> spent(input.vertices.size(), 1e-6f);
	params.bound = ErrorBound::Quadric;
	params.vertexError = spent;
	mesh.Simplify(params);
	EXPECT_EQ(mesh.faces.size(), input.faces.size());
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	mesh.Simplify(params);
	EXPECT_EQ(mesh.faces.size(), input.faces.size());
	// with a bound it goes through, and the result reports what was spent
	params.vertexError = {};
	Mesh::SimplifyResult result;
	mesh.Simplify(params, &result);
	EXPECT_LT(mesh.faces.size(), input.faces.size());
	EXPECT_EQ(result.vertexError.size(), mesh.vertices.size());
	EXPECT_LE(result.maxError, 1.f);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
}

// A part can be one face, with nothing to collapse: it still goes through the
// stitch, whether its vertices are its own or all on the border.
TEST(SimplifyPartitioned, APartOfOneFaceGoesThroughTheStitch)
{
	Mesh input = corpus::UVSphere(48, 72);
	const Mesh::VIndex stray = static_cast<Mesh::VIndex>(input.vertices.size());
	input.vertices.push_back({3.f, 3.f, 3.f});
	input.vertices.push_back({3.1f, 3.f, 3.f});
	input.vertices.push_back({3.f, 3.1f, 3.f});
	input.faces.push_back({stray, stray + 1, stray + 2});
	const std::vector<float> bound(input.vertices.size(), 1e-4f);
	for (const ErrorBound mode : {ErrorBound::Quadric, ErrorBound::Distance})
		for (const unsigned partFaces : {1u, 256u}) { // 1: every occupied cell is a part
			SCOPED_TRACE(partFaces);
			Mesh::SimplifyParams params = PartitionedParams(bound, 1);
			params.bound = mode;
			params.partFaces = partFaces;
			const SimplifyArraysResult one = SimplifyArrays(input.vertices, input.faces, params);
			params.threads = 4;
			const SimplifyArraysResult four = SimplifyArrays(input.vertices, input.faces, params);
			ASSERT_EQ(four.vertices.size(), one.vertices.size());
			ASSERT_EQ(four.faces.size(), one.faces.size());
			EXPECT_EQ(std::memcmp(four.vertices.data(), one.vertices.data(), one.vertices.size() * sizeof(Mesh::Vertex)), 0);
			EXPECT_EQ(std::memcmp(four.faces.data(), one.faces.data(), one.faces.size() * sizeof(Mesh::Face)), 0);
			EXPECT_LT(one.faces.size(), input.faces.size() / 2);
			size_t numStray = 0;
			for (const Mesh::Face& face : one.faces) {
				bool all = true;
				for (int k = 0; k < 3; ++k)
					all = all && one.vertexOrigins[face[k]] != math::NO_ID && one.vertexOrigins[face[k]] >= stray;
				numStray += all;
			}
			EXPECT_EQ(numStray, 1u);
			Mesh mesh;
			mesh.vertices = one.vertices;
			mesh.faces = one.faces;
			EXPECT_TRUE(mesh.BuildHalfEdges());
			EXPECT_TRUE(mesh.ValidateHalfMesh());
		}
}

// An infinite bound leaves a vertex to the guards alone, in every vertex or in some.
TEST(SimplifyDistance, AnInfiniteBoundLeavesOnlyTheGuards)
{
	Mesh input = corpus::UVSphere(48, 72);
	for (Mesh::Vertex& v : input.vertices)
		v *= 1.f + 0.02f * std::sin(9.f * v.x()) * std::cos(7.f * v.y());
	const float boundSq = 4e-6f;
	for (const bool everywhere : {true, false})
		for (const unsigned partFaces : {1u << 30, 512u}) {
			SCOPED_TRACE(partFaces);
			std::vector<float> bound(input.vertices.size(), std::numeric_limits<float>::infinity());
			if (!everywhere)
				for (size_t v = 0; v < bound.size(); ++v)
					if (input.vertices[v].z() < 0)
						bound[v] = boundSq;
			SimplifyParams params;
			params.vertexMaxError = bound;
			params.bound = ErrorBound::Distance;
			params.partFaces = partFaces;
			const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
			EXPECT_LT(output.faces.size(), input.faces.size() / 4);
			EXPECT_LE(output.maxError, 1.f);
			Mesh mesh;
			mesh.vertices = output.vertices;
			mesh.faces = output.faces;
			EXPECT_TRUE(mesh.BuildHalfEdges());
			EXPECT_TRUE(mesh.ValidateHalfMesh());
			if (everywhere)
				continue;
			// where the bound is finite it still holds
			double worst = 0;
			const TriangleBVH bvh(mesh);
			for (size_t v = 0; v < input.vertices.size(); ++v)
				if (std::isfinite(bound[v]))
					worst = std::max(worst, static_cast<double>(bvh.NearestPoint(input.vertices[v]).dist));
			EXPECT_LE(worst, std::sqrt(boundSq) * 1.001);
		}
}

// The vertex that stays takes over the tighter bound of the one merged into it.
TEST(SimplifyParams, TheSurvivorHoldsTheTighterBound)
{
	const Mesh input = corpus::GridPlane(24); // flat: every inner vertex goes, whatever its bound
	Mesh probe = input;
	probe.ListHalfEdges();
	const float tight = 1e-2f, loose = 1.f; // of the size of a cell, for the distance bound to certify the long edges
	std::vector<float> bound(input.vertices.size());
	for (size_t v = 0; v < bound.size(); ++v)
		bound[v] = probe.halfMesh.VIsBoundary(static_cast<Mesh::VIndex>(v)) ? loose : tight;
	for (const ErrorBound mode : {ErrorBound::Quadric, ErrorBound::Distance}) {
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = mode;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		ASSERT_LT(output.faces.size(), input.faces.size() / 4);
		ASSERT_EQ(output.vertexMaxError.size(), output.vertices.size());
		for (size_t v = 0; v < output.vertices.size(); ++v) { // only outline vertices are left
			ASSERT_NE(output.vertexOrigins[v], math::NO_ID);
			ASSERT_EQ(bound[output.vertexOrigins[v]], loose);
		}
		EXPECT_EQ(*std::min_element(output.vertexMaxError.begin(), output.vertexMaxError.end()), tight);
	}
}

// A bound far below the length of the edges still lets flat ground go: a new
// edge is cut down to the tolerance before it is refused.
TEST(SimplifyDistance, ABoundFarBelowTheEdgeLengthFlattensAPlane)
{
	const Mesh input = corpus::GridPlane(24);
	const std::vector<float> bound(input.vertices.size(), 1e-6f); // a thousandth of a cell
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.bound = ErrorBound::Distance;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_LE(output.faces.size(), 4u);
	Mesh mesh;
	mesh.vertices = output.vertices;
	mesh.faces = output.faces;
	EXPECT_LE(DeviationFrom(input, mesh).vertices, 1e-3 * 1.001);
	EXPECT_LE(DeviationFrom(mesh, input).edges, 1e-3 * 1.001);
}

// What a run reports as spent at a vertex covers how far the edges at it are
// from the input, whatever happened to their faces since they were measured:
// the next pass takes it from the bound of what it finds there.
TEST(SimplifyDistance, TheErrorReportedCoversTheEdgesOfTheVertex)
{
	// under a bound this short most faces outlive several collapses around them
	const Mesh input = BumpySphere(7);
	const std::vector<float> bound(input.vertices.size(), 1e-7f);
	for (const bool parts : {false, true}) {
		SCOPED_TRACE(parts);
		Mesh::SimplifyParams params = PartitionedParams(bound, 1);
		params.bound = ErrorBound::Distance;
		if (!parts)
			params.partFaces = 1u << 30;
		const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		ASSERT_LT(output.faces.size(), input.faces.size() / 2);
		const TriangleBVH bvh(input);
		size_t numShort = 0;
		double worst = 0;
		for (const Mesh::Face& face : output.faces)
			for (int c = 0; c < 3; ++c) {
				const Mesh::VIndex from = face[c], to = face[(c + 1) % 3];
				const double reported = std::sqrt(std::min(output.vertexError[from], output.vertexError[to]));
				for (int step = 0; step <= 8; ++step) {
					const Mesh::Vertex at = output.vertices[from] + (output.vertices[to] - output.vertices[from]) * (step / 8.f);
					const double away = bvh.NearestPoint(at).dist;
					// the point is built in float: a few ulps of its coordinates
					if (away > reported * 1.001 + 1e-6) {
						++numShort;
						worst = std::max(worst, away - reported);
					}
				}
			}
		EXPECT_EQ(numShort, 0u) << "short by up to " << worst;
	}
}

// A vertex locked by a mask stands for what merged onto it like any survivor,
// and is no longer locked in a pass that follows: it reports the tightest
// bound. One locked by its own bound reports that.
TEST(SimplifyParams, ALockedVertexReportsTheTightestBoundMergedOntoIt)
{
	const unsigned n = 8;
	const Mesh input = corpus::GridPlane(n);
	const Mesh::VIndex middle = (n / 2) * (n + 1) + n / 2, corner = 0;
	std::vector<float> bound(input.vertices.size(), 1.f);
	bound[middle] = 4.f;
	bound[corner] = 0.f;
	std::vector<uint8_t> locked(input.vertices.size(), 0);
	locked[middle] = 1;
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.locked = locked;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	ASSERT_LT(output.faces.size(), input.faces.size() / 4);
	bool foundMiddle = false, foundCorner = false;
	for (size_t v = 0; v < output.vertices.size(); ++v) {
		if (output.vertexOrigins[v] == middle) {
			foundMiddle = true;
			EXPECT_EQ(output.vertices[v], input.vertices[middle]);
			EXPECT_EQ(output.vertexMaxError[v], 1.f);
		} else if (output.vertexOrigins[v] == corner) {
			foundCorner = true;
			EXPECT_EQ(output.vertexMaxError[v], 0.f);
		} else {
			EXPECT_EQ(output.vertexMaxError[v], 1.f);
		}
	}
	EXPECT_TRUE(foundMiddle);
	EXPECT_TRUE(foundCorner);
}

// The second round runs in chunks and comes back for the vertices they shared:
// an open outline that crosses parts and chunks is held as in one piece, for
// any thread count, and the cut costs next to nothing in faces. Under the
// distance bound the chunks share the input for a reference.
TEST(SimplifyPartitioned, AnOpenSheetGoesThroughTheChunksOfTheSecondRound)
{
	const Mesh input = WavySheet(160, 21);
	const float boundSq = 4e-7f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	const auto openIn = OpenEdges(input);
	for (const ErrorBound mode : {ErrorBound::Quadric, ErrorBound::Distance}) {
		SCOPED_TRACE(mode == ErrorBound::Distance ? "distance" : "quadric");
		Mesh::SimplifyParams params = PartitionedParams(bound, 1);
		params.bound = mode;
		// parts large enough for the first round to leave few faces
		params.partFaces = 8192;
		params.checkEdgeRecordsForTest = true;
		const SimplifyArraysResult one = SimplifyArrays(input.vertices, input.faces, params);
		EXPECT_EQ(one.numEdgePointsAdrift, 0u);
		EXPECT_GT(one.numChunks, 1u);
		EXPECT_GE(one.numJointChunks, 1u);
		EXPECT_EQ(one.numSharedPasses, mode == ErrorBound::Distance ? 1u : 0u);
		params.threads = 8;
		const SimplifyArraysResult more = SimplifyArrays(input.vertices, input.faces, params);
		ASSERT_EQ(more.vertices.size(), one.vertices.size());
		ASSERT_EQ(more.faces.size(), one.faces.size());
		EXPECT_EQ(std::memcmp(more.vertices.data(), one.vertices.data(), one.vertices.size() * sizeof(Mesh::Vertex)), 0);
		EXPECT_EQ(std::memcmp(more.faces.data(), one.faces.data(), one.faces.size() * sizeof(Mesh::Face)), 0);
		EXPECT_EQ(more.vertexError, one.vertexError);
		Mesh mesh;
		mesh.vertices = one.vertices;
		mesh.faces = one.faces;
		const auto openOut = OpenEdges(mesh);
		ASSERT_LT(openOut.size(), openIn.size());
		double worst = 0;
		for (const auto& [a, b] : openIn)
			for (const Mesh::VIndex v : {a, b}) {
				double nearest = std::numeric_limits<double>::max();
				for (const auto& [c, d] : openOut)
					nearest = std::min(nearest, DistanceToSegment(input.vertices[v], mesh.vertices[c], mesh.vertices[d]));
				worst = std::max(worst, nearest);
			}
		EXPECT_LE(worst, std::sqrt(boundSq) * 1.0001);
		if (mode == ErrorBound::Distance) {
			const double limit = std::sqrt(boundSq) * 1.001;
			EXPECT_LE(DeviationFrom(input, mesh).vertices, limit);
			const Deviation toInput = DeviationFrom(mesh, input);
			EXPECT_LE(toInput.edges, limit);
			EXPECT_LE(toInput.centroids, limit);
		}
		params.partFaces = 1u << 30;
		const size_t numWhole = SimplifyArrays(input.vertices, input.faces, params).faces.size();
		EXPECT_NEAR(static_cast<double>(one.faces.size()), static_cast<double>(numWhole), 0.1 * numWhole);
		EXPECT_TRUE(mesh.BuildHalfEdges());
		EXPECT_TRUE(mesh.ValidateHalfMesh());
	}
}

// Where many faces are left, those around the vertices the chunks shared hang
// together: such an island is cut too, over some more passes, and the result is
// as within the bound and as independent of the thread count.
TEST(SimplifyPartitioned, ALargeIslandBetweenTheChunksIsCut)
{
	const Mesh input = WavySheet(200, 21);
	const float boundSq = 1e-8f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	Mesh::SimplifyParams params = PartitionedParams(bound, 8);
	params.bound = ErrorBound::Distance;
	params.checkEdgeRecordsForTest = true;
	const SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_GT(output.numJointPasses, 1u);
	EXPECT_EQ(output.numEdgePointsAdrift, 0u);
	EXPECT_LE(output.maxError, 1.f);
	Mesh mesh = MeshOf(output);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	params.threads = 1;
	const SimplifyArraysResult serial = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_TRUE(serial.vertices == output.vertices);
	EXPECT_TRUE(serial.faces == output.faces);
}

// --- DecimatePiece: the four stages of a piece in one call -------------------

// A wavy sheet with a hole in the middle and a loose pair of faces above it;
// the vertices the hole leaves unreferenced are still listed.
static Mesh PieceWithDefects(unsigned n, uint32_t seed)
{
	Mesh mesh = WavySheet(n, seed);
	std::vector<Mesh::Face> kept;
	for (const Mesh::Face& face : mesh.faces) {
		const Mesh::Vertex centroid = (mesh.vertices[face[0]] + mesh.vertices[face[1]] + mesh.vertices[face[2]]) / 3.f;
		if (std::hypot(centroid.x() - 0.5f, centroid.y() - 0.5f) >= 2.5f / static_cast<float>(n))
			kept.push_back(face);
	}
	mesh.faces = kept;
	const Mesh::VIndex base = static_cast<Mesh::VIndex>(mesh.vertices.size());
	for (int corner = 0; corner < 4; ++corner)
		mesh.vertices.emplace_back(0.2f + 0.01f * static_cast<float>(corner & 1), 0.2f + 0.01f * static_cast<float>(corner >> 1), 0.3f);
	mesh.faces.emplace_back(base, base + 1, base + 2);
	mesh.faces.emplace_back(base + 1, base + 3, base + 2);
	mesh.InvalidateHalfMesh();
	return mesh;
}

static void ExpectSameMesh(const Mesh& a, const Mesh& b)
{
	ASSERT_EQ(a.vertices.size(), b.vertices.size());
	ASSERT_EQ(a.faces.size(), b.faces.size());
	for (size_t v = 0; v < a.vertices.size(); ++v)
		ASSERT_EQ(a.vertices[v], b.vertices[v]) << v;
	for (size_t f = 0; f < a.faces.size(); ++f)
		for (int c = 0; c < 3; ++c)
			ASSERT_EQ(a.faces[f][c], b.faces[f][c]) << f;
}

// The quadric bound holds a mean over the planes a vertex merged, and one
// collapse may still move the surface past the tolerance: a limit on the step
// takes the largest of those away, at the price of some faces. The distance
// bound refuses it.
TEST(SimplifyParams, AStepLimitShortensTheTailOfTheQuadricBound)
{
	const Mesh input = BumpySphere(33);
	const float boundSq = 4e-6f;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	SimplifyParams params;
	params.vertexMaxError = bound;
	const auto Run = [&]() {
		SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
		Mesh mesh;
		mesh.vertices = std::move(output.vertices);
		mesh.faces = std::move(output.faces);
		return mesh;
	};
	const Mesh plain = Run();
	params.maxStep = 1;
	Mesh limited = Run();
	EXPECT_GT(limited.faces.size(), plain.faces.size());
	EXPECT_LT(limited.faces.size(), input.faces.size() / 2);
	const Deviation plainTo = DeviationFrom(input, plain), limitedTo = DeviationFrom(input, limited);
	EXPECT_LT(limitedTo.vertices, plainTo.vertices);
	EXPECT_LT(limitedTo.edges, plainTo.edges);
	EXPECT_LT(DeviationFrom(limited, input).edges, DeviationFrom(plain, input).edges);
	EXPECT_TRUE(limited.BuildHalfEdges());
	EXPECT_TRUE(limited.ValidateHalfMesh());
	EXPECT_FALSE(params.Conflict());
	params.bound = ErrorBound::Distance;
	EXPECT_TRUE(params.Conflict());
}

// The step is compared over all the faces around it, however many: on a flat
// disc with a hub of high degree the limit changes nothing. Turned, so that the
// middle of a collapsed edge is rounded to either side of it.
TEST(SimplifyParams, AStepLimitTakesAVertexOfAnyDegree)
{
	for (const unsigned n : {12u, 60u})
		for (unsigned turn = 0; turn < 40; ++turn) {
			SCOPED_TRACE(testing::Message() << "degree " << n << " turn " << turn);
			Mesh disc;
			disc.vertices.emplace_back(0.f, 0.f, 0.f);
			for (const float radius : {1.f, 2.f})
				for (unsigned i = 0; i < n; ++i) {
					const float angle = 6.2831853f * static_cast<float>(i) / n + 0.013f * static_cast<float>(turn);
					disc.vertices.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0.f);
				}
			for (unsigned i = 0; i < n; ++i) {
				const unsigned a = 1 + i, b = 1 + (i + 1) % n;
				disc.faces.emplace_back(0u, a, b);
				disc.faces.emplace_back(a, a + n, b + n);
				disc.faces.emplace_back(a, b + n, b);
			}
			const std::vector<float> bound(disc.vertices.size(), 1e-6f);
			SimplifyParams params;
			params.vertexMaxError = bound;
			params.lockBoundary = true;
			params.maxNormalChange = params.minAngle = 0;
			Mesh plain = disc, limited = disc;
			plain.Simplify(params);
			params.maxStep = 1;
			limited.Simplify(params);
			EXPECT_LT(limited.faces.size(), disc.faces.size() / 2);
			ExpectSameMesh(limited, plain);
			EXPECT_TRUE(limited.BuildHalfEdges());
			EXPECT_TRUE(limited.ValidateHalfMesh());
		}
}

TEST(DecimatePiece, EqualsTheFourCallsInARow)
{
	const Mesh input = PieceWithDefects(60, 3);
	const float boundSq = 4e-6f;
	Mesh::PieceParams params;
	params.holes.maxHoleEdges = 40;
	// no vertex added, so that a uniform bound follows the stages by itself
	params.holes.fill = Mesh::CloseHolesParams::Fill::Triangulate;
	params.components.minFaces = 8;
	const std::vector<float> bound(input.vertices.size(), boundSq);
	params.simplify.vertexMaxError = bound;
	Mesh piece = input;
	Mesh::PieceResult result;
	piece.DecimatePiece(params, &result);
	EXPECT_EQ(result.holesClosed, 1u);
	EXPECT_EQ(result.componentsRemoved, 1u);
	EXPECT_LT(piece.faces.size(), input.faces.size() / 2);
	EXPECT_EQ(result.vertexMaxError.size(), piece.vertices.size());
	EXPECT_EQ(result.vertexError.size(), piece.vertices.size());
	EXPECT_FALSE(piece.TracksOrigins());

	Mesh staged = input;
	staged.Repair(params.repair);
	EXPECT_EQ(staged.CloseHoles(params.holes), 1u);
	EXPECT_EQ(staged.RemoveSmallComponents(params.components), 1u);
	const std::vector<float> stagedBound(staged.vertices.size(), boundSq);
	SimplifyParams simplify;
	simplify.vertexMaxError = stagedBound;
	staged.Simplify(simplify);
	ExpectSameMesh(piece, staged);
	EXPECT_TRUE(piece.BuildHalfEdges());
	EXPECT_TRUE(piece.ValidateHalfMesh());
}

TEST(DecimatePiece, EveryArgumentFollowsItsVertices)
{
	const Mesh input = PieceWithDefects(60, 5);
	const size_t numInput = input.vertices.size();
	std::vector<uint8_t> referenced(numInput, 0), locked(numInput, 0), keep(numInput, 0), rim(numInput, 0);
	for (const Mesh::Face& face : input.faces)
		for (int c = 0; c < 3; ++c)
			referenced[face[c]] = 1;
	for (size_t v = 0; v < numInput; ++v)
		locked[v] = input.vertices[v].x() == 0.25f; // a line of the sheet, clear of the hole
	keep[numInput - 1] = 1; // a vertex of the loose pair
	for (const auto& [a, b] : OpenEdges(input))
		if (std::hypot(input.vertices[a].x() - 0.5f, input.vertices[a].y() - 0.5f) < 0.1f) {
			rim[a] = rim[b] = 1;
			break; // one edge of the hole's rim is enough to hold it open
		}
	const std::vector<float> bound(numInput, 4e-6f);
	Mesh::PieceParams params;
	params.holes.maxHoleEdges = 40;
	params.components.minFaces = 8;
	params.components.keep = keep;
	params.simplify.vertexMaxError = bound;
	params.simplify.locked = locked;
	Mesh piece = input;
	piece.TrackOrigins();
	Mesh::PieceResult result;
	piece.DecimatePiece(params, &result);
	EXPECT_EQ(result.holesClosed, 1u);
	EXPECT_EQ(result.componentsRemoved, 0u); // kept by its mask
	EXPECT_LT(piece.faces.size(), input.faces.size() / 2);
	// the maps name the input: a mapped vertex is where its input vertex was
	ASSERT_EQ(piece.vertexOrigins.size(), piece.vertices.size());
	ASSERT_EQ(piece.faceOrigins.size(), piece.faces.size());
	std::vector<uint8_t> present(numInput, 0);
	bool loosePair = false;
	for (size_t v = 0; v < piece.vertices.size(); ++v) {
		loosePair = loosePair || piece.vertices[v].z() > 0.2f;
		const Mesh::VIndex origin = piece.vertexOrigins[v];
		if (origin == math::NO_ID)
			continue;
		ASSERT_LT(origin, numInput);
		EXPECT_EQ(piece.vertices[v], input.vertices[origin]);
		present[origin] = 1;
	}
	EXPECT_TRUE(loosePair);
	size_t numLocked = 0;
	for (size_t v = 0; v < numInput; ++v)
		if (locked[v] && referenced[v]) {
			EXPECT_TRUE(present[v]) << v;
			++numLocked;
		}
	EXPECT_EQ(numLocked, 61u);
	for (const Mesh::FIndex origin : piece.faceOrigins)
		EXPECT_TRUE(origin == math::NO_ID || origin < input.faces.size());
	ASSERT_EQ(result.vertexMaxError.size(), piece.vertices.size());
	for (const float value : result.vertexMaxError)
		EXPECT_EQ(value, 4e-6f); // a fill vertex took the bound of its rim
	EXPECT_TRUE(piece.BuildHalfEdges());
	EXPECT_TRUE(piece.ValidateHalfMesh());

	// a rim vertex in `exclude` holds the hole open; without the mask on the
	// loose pair it goes
	params.holes.exclude = rim;
	params.components.keep = {};
	Mesh open = input;
	open.DecimatePiece(params, &result);
	EXPECT_EQ(result.holesClosed, 0u);
	EXPECT_EQ(result.componentsRemoved, 1u);
	for (const Mesh::Vertex& v : open.vertices)
		EXPECT_LT(v.z(), 0.2f);

	// with every vertex locked the fill is all that changes: its faces, and
	// the vertices it adds, are in the maps as new
	const std::vector<uint8_t> all(numInput, 1);
	params.holes.exclude = {};
	params.simplify.locked = all;
	Mesh filled = input;
	filled.TrackOrigins();
	filled.DecimatePiece(params, &result);
	EXPECT_EQ(result.holesClosed, 1u);
	size_t fillFaces = 0;
	for (size_t f = 0; f < filled.faces.size(); ++f) {
		if (filled.faceOrigins[f] != math::NO_ID)
			continue;
		++fillFaces;
		for (int c = 0; c < 3; ++c)
			EXPECT_LT(std::hypot(filled.vertices[filled.faces[f][c]].x() - 0.5f, filled.vertices[filled.faces[f][c]].y() - 0.5f), 0.1f);
	}
	EXPECT_GE(fillFaces, 3u);
	EXPECT_EQ(filled.faces.size(), input.faces.size() - 2 + fillFaces);
	for (size_t v = 0; v < filled.vertices.size(); ++v)
		if (filled.vertexOrigins[v] == math::NO_ID)
			EXPECT_LT(std::hypot(filled.vertices[v].x() - 0.5f, filled.vertices[v].y() - 0.5f), 0.1f);
}

TEST(DecimatePiece, RefusesAnArgumentOfTheWrongSize)
{
	const Mesh input = PieceWithDefects(20, 1);
	const std::vector<float> bound(input.vertices.size(), 4e-6f), shortBound(input.vertices.size() - 1, 4e-6f);
	const std::vector<uint8_t> shortMask(input.vertices.size() - 1, 0);
	for (int which = 0; which < 6; ++which) {
		SCOPED_TRACE(which);
		Mesh::PieceParams params;
		params.simplify.vertexMaxError = bound;
		if (which == 5)
			params.simplify.target = -1.f; // refused before the repair, not after it
		else if (which == 0)
			params.simplify.vertexMaxError = shortBound;
		else if (which == 1)
			params.holes.only = shortMask;
		else if (which == 2)
			params.components.keep = shortMask;
		else if (which == 3)
			params.simplify.locked = shortMask;
		else {
			params.simplify.vertexMaxError = {};
			params.simplify.bound = ErrorBound::Distance; // needs a bound
		}
		Mesh piece = input;
		Mesh::PieceResult result;
		result.holesClosed = 7;
		piece.DecimatePiece(params, &result);
		ExpectSameMesh(piece, input);
		EXPECT_EQ(result.holesClosed, 0u);
	}
}

// The two halves of `whole` at x = 0.5, each decimated with the cut locked, and
// welded along the cut again. `spent` takes what the two passes spent at each
// vertex.
static Mesh WeldedPieces(const Mesh& whole, ErrorBound mode, float pieceBoundSq, std::vector<float>& spent)
{
	const size_t numWhole = whole.vertices.size();
	const std::vector<float> bound(numWhole, pieceBoundSq);
	std::vector<uint8_t> cut(numWhole, 0);
	for (size_t v = 0; v < numWhole; ++v)
		cut[v] = whole.vertices[v].x() == 0.5f;
	Mesh joined;
	spent.clear();
	std::map<std::tuple<float, float, float>, Mesh::VIndex> onCut;
	for (int side = 0; side < 2; ++side) {
		Mesh piece;
		piece.vertices = whole.vertices;
		for (const Mesh::Face& face : whole.faces)
			if (((whole.vertices[face[0]].x() + whole.vertices[face[1]].x() + whole.vertices[face[2]].x()) / 3.f < 0.5f) == (side == 0))
				piece.faces.push_back(face);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.lockBoundaryMask = cut;
		params.bound = mode;
		Mesh::SimplifyResult result;
		piece.Simplify(params, &result);
		EXPECT_EQ(result.vertexError.size(), piece.vertices.size());
		// weld: a cut vertex is in both pieces, where it was
		std::vector<Mesh::VIndex> index(piece.vertices.size());
		for (size_t v = 0; v < piece.vertices.size(); ++v) {
			const Mesh::Vertex& p = piece.vertices[v];
			const auto found = p.x() == 0.5f ? onCut.find({p.x(), p.y(), p.z()}) : onCut.end();
			if (found != onCut.end()) {
				index[v] = found->second;
				continue;
			}
			index[v] = static_cast<Mesh::VIndex>(joined.vertices.size());
			if (p.x() == 0.5f)
				onCut[{p.x(), p.y(), p.z()}] = index[v];
			joined.vertices.push_back(p);
			spent.push_back(result.vertexError[v]);
		}
		for (const Mesh::Face& face : piece.faces)
			joined.faces.emplace_back(index[face[0]], index[face[1]], index[face[2]]);
	}
	return joined;
}

static size_t CountOnCut(const Mesh& mesh)
{
	size_t count = 0;
	for (const Mesh::Vertex& v : mesh.vertices)
		count += v.x() == 0.5f;
	return count;
}

// Two pieces decimated with their cut locked, welded, and finished as one
// strip under the quadric bound, with what the pieces spent of it.
TEST(DecimatePiece, FinishesTheSeamOfTwoPieces)
{
	const float boundSq = 4e-6f;
	std::vector<float> spent;
	const Mesh joined = WeldedPieces(WavySheet(64, 7), ErrorBound::Quadric, boundSq / 4, spent);
	const size_t cutBefore = CountOnCut(joined);
	EXPECT_EQ(cutBefore, 65u); // locked: all of it is still there
	const std::vector<float> full(joined.vertices.size(), boundSq);
	Mesh::PieceParams params;
	params.closeHoles = false;
	params.simplify.vertexMaxError = full;
	params.simplify.vertexError = spent;
	Mesh finished = joined, forgetful = joined;
	Mesh::PieceResult result;
	finished.DecimatePiece(params, &result);
	EXPECT_LT(finished.faces.size(), joined.faces.size());
	EXPECT_LT(CountOnCut(finished), cutBefore / 2);
	EXPECT_LE(OpenEdges(finished).size(), 4u * 64u); // nothing opened along the cut
	ASSERT_EQ(result.vertexError.size(), finished.vertices.size());
	for (const float value : result.vertexError)
		EXPECT_LE(value, boundSq * 1.001f);
	EXPECT_TRUE(finished.BuildHalfEdges());
	EXPECT_TRUE(finished.ValidateHalfMesh());
	params.simplify.vertexError = {};
	forgetful.DecimatePiece(params);
	EXPECT_LT(forgetful.faces.size(), finished.faces.size());
}

// Measured against the mesh the pieces were cut from, the strip around the cut
// is decimated to the bound the pieces already spent, and stays within it.
TEST(DecimatePiece, AReferenceGivesTheSeamTheWholeBound)
{
	const Mesh whole = WavySheet(64, 7);
	const float boundSq = 1e-6f;
	std::vector<float> spent;
	const Mesh joined = WeldedPieces(whole, ErrorBound::Distance, boundSq, spent);
	// the strip: the faces with a vertex near the cut; the others of its
	// vertices are what the rest of the mesh hangs on
	Mesh strip, rest;
	rest.vertices = joined.vertices;
	std::vector<uint8_t> held;
	std::vector<Mesh::VIndex> index(joined.vertices.size(), math::NO_ID);
	const auto Near = [](const Mesh::Vertex& v) { return std::abs(v.x() - 0.5f) < 0.1f; };
	for (const Mesh::Face& face : joined.faces) {
		if (!Near(joined.vertices[face[0]]) && !Near(joined.vertices[face[1]]) && !Near(joined.vertices[face[2]])) {
			rest.faces.push_back(face);
			continue;
		}
		Mesh::Face local;
		for (int c = 0; c < 3; ++c) {
			if (index[face[c]] == math::NO_ID) {
				index[face[c]] = static_cast<Mesh::VIndex>(strip.vertices.size());
				strip.vertices.push_back(joined.vertices[face[c]]);
				held.push_back(!Near(joined.vertices[face[c]]));
			}
			local[c] = index[face[c]];
		}
		strip.faces.push_back(local);
	}
	ASSERT_GT(rest.faces.size(), 50u);
	const size_t cutBefore = CountOnCut(strip);
	EXPECT_EQ(cutBefore, 65u);
	const std::vector<float> full(strip.vertices.size(), boundSq), wholeBound(whole.vertices.size(), boundSq);
	Mesh::PieceParams params;
	params.closeHoles = false;
	params.simplify.vertexMaxError = full;
	params.simplify.locked = held;
	params.simplify.bound = ErrorBound::Distance;
	params.simplify.reference = {whole.vertices, whole.faces, wholeBound};
	Mesh measured = strip;
	Mesh::PieceResult result;
	measured.DecimatePiece(params, &result);
	EXPECT_LT(measured.faces.size(), strip.faces.size());
	EXPECT_LT(CountOnCut(measured), cutBefore / 2);
	// the held vertices are all there, where they were
	std::set<std::tuple<float, float, float>> left;
	for (const Mesh::Vertex& v : measured.vertices)
		left.insert({v.x(), v.y(), v.z()});
	for (size_t v = 0; v < strip.vertices.size(); ++v)
		if (held[v])
			EXPECT_TRUE(left.count({strip.vertices[v].x(), strip.vertices[v].y(), strip.vertices[v].z()})) << v;
	const double limit = std::sqrt(boundSq) * 1.001;
	const Deviation toWhole = DeviationFrom(measured, whole);
	EXPECT_LE(toWhole.vertices, limit);
	EXPECT_LE(toWhole.edges, limit);
	// with the rest of the mesh around it again
	Mesh::VIndex base = static_cast<Mesh::VIndex>(rest.vertices.size());
	rest.vertices.insert(rest.vertices.end(), measured.vertices.begin(), measured.vertices.end());
	for (const Mesh::Face& face : measured.faces)
		rest.faces.emplace_back(face[0] + base, face[1] + base, face[2] + base);
	const Deviation toResult = DeviationFrom(whole, rest);
	EXPECT_LE(toResult.vertices, limit);
	EXPECT_LE(toResult.edges, limit);
	EXPECT_GT(result.maxError, 0.f);
	EXPECT_LE(result.maxError, 1.f);
	ASSERT_EQ(result.vertexError.size(), measured.vertices.size());
	for (const float value : result.vertexError)
		EXPECT_LE(value, boundSq * 1.001f);
	EXPECT_TRUE(measured.BuildHalfEdges());
	EXPECT_TRUE(measured.ValidateHalfMesh());
	// the edges of the reference that run out of the strip are followed to
	// its held outline before the first collapse, and leave there after
	params.simplify.checkEdgeRecordsForTest = true;
	const SimplifyArraysResult counted = SimplifyArrays(strip.vertices, strip.faces, params.simplify);
	EXPECT_EQ(counted.faces.size(), measured.faces.size());
	EXPECT_GT(counted.counters.numOutlineExits, 0u);
	EXPECT_EQ(counted.numEdgePointsAdrift, 0u);
}

// A hole across the cut is closed by the seam pass, and the reference has the
// hole: the fill is measured against itself and decimated with the rest.
TEST(DecimatePiece, TheFillOfAHoleJoinsTheReference)
{
	Mesh whole = WavySheet(64, 7);
	const auto InHole = [](const Mesh::Vertex& p) { return std::hypot(p.x() - 0.5f, p.y() - 0.5f) < 0.05f; };
	{
		std::vector<Mesh::Face> kept;
		for (const Mesh::Face& face : whole.faces)
			if (!InHole((whole.vertices[face[0]] + whole.vertices[face[1]] + whole.vertices[face[2]]) / 3.f))
				kept.push_back(face);
		whole.faces = kept;
	}
	const float boundSq = 4e-6f;
	std::vector<float> spent;
	const Mesh joined = WeldedPieces(whole, ErrorBound::Distance, boundSq, spent);
	const std::vector<float> full(joined.vertices.size(), boundSq), wholeBound(whole.vertices.size(), boundSq);
	Mesh::PieceParams params;
	params.holes.maxHoleEdges = 40;
	params.holes.fill = Mesh::CloseHolesParams::Fill::Refine;
	params.simplify.vertexMaxError = full;
	params.simplify.bound = ErrorBound::Distance;
	params.simplify.target = static_cast<float>(joined.faces.size() * 2); // closed only
	Mesh closed = joined;
	Mesh::PieceResult result;
	closed.DecimatePiece(params, &result);
	ASSERT_EQ(result.holesClosed, 1u);
	const auto FacesInHole = [&InHole](const Mesh& mesh) {
		size_t count = 0;
		for (const Mesh::Face& face : mesh.faces)
			count += InHole((mesh.vertices[face[0]] + mesh.vertices[face[1]] + mesh.vertices[face[2]]) / 3.f);
		return count;
	};
	const size_t fillFaces = FacesInHole(closed);
	ASSERT_GT(fillFaces, 20u);
	params.simplify.target = 1.f;
	params.simplify.reference = {whole.vertices, whole.faces, wholeBound};
	Mesh finished = joined;
	finished.DecimatePiece(params, &result);
	EXPECT_EQ(result.holesClosed, 1u);
	EXPECT_LT(FacesInHole(finished), fillFaces / 2);
	EXPECT_LT(CountOnCut(finished), CountOnCut(joined) / 2);
	EXPECT_LE(DeviationFrom(whole, finished).vertices, std::sqrt(boundSq) * 1.001);
	EXPECT_LE(result.maxError, 1.f);
	EXPECT_TRUE(finished.BuildHalfEdges());
	EXPECT_TRUE(finished.ValidateHalfMesh());
	// a bound on the rim that locks its vertex, or is no limit, is one to the fill too
	const size_t rim = std::min_element(joined.vertices.begin(), joined.vertices.end(), [](const Mesh::Vertex& a, const Mesh::Vertex& b) {
		                   return (a - Mesh::Vertex(0.5f, 0.5f, a.z())).norm() < (b - Mesh::Vertex(0.5f, 0.5f, b.z())).norm();
	                   })
	                   - joined.vertices.begin();
	for (const float value : {0.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
		SCOPED_TRACE(value);
		std::vector<float> uneven = full;
		uneven[rim] = value;
		params.simplify.vertexMaxError = uneven;
		Mesh taken = joined;
		taken.DecimatePiece(params, &result);
		EXPECT_EQ(result.holesClosed, 1u);
		EXPECT_LT(taken.faces.size(), joined.faces.size());
		EXPECT_LE(DeviationFrom(whole, taken).vertices, std::sqrt(boundSq) * 1.001);
	}
}

// An option of the one bound is refused with the other, where it would do
// nothing.
TEST(SimplifyParams, AnOptionOfTheOtherBoundIsRefused)
{
	const Mesh input = WavySheet(16, 3);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	for (const bool distance : {false, true}) {
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.bound = distance ? ErrorBound::Distance : ErrorBound::Quadric;
		Mesh taken = input;
		taken.Simplify(params);
		EXPECT_LT(taken.faces.size(), input.faces.size());
		if (distance)
			params.maxStep = 1.5f;
		else
			params.wholeFaces = true;
		Mesh refused = input;
		refused.Simplify(params);
		ExpectSameMesh(refused, input);
	}
}

// A reference is all three arrays, with a bound that is positive somewhere and
// finite everywhere, under the distance bound and without a spent error: anything
// else leaves the mesh as it is.
TEST(DecimatePiece, AReferenceThatDoesNotFitIsRefused)
{
	const Mesh input = WavySheet(16, 3);
	const std::vector<float> bound(input.vertices.size(), 4e-6f), shortBound(input.vertices.size() - 1, 4e-6f), none(input.vertices.size(), 0.f), negative(input.vertices.size(), -1.f);
	std::vector<float> oneNaN(bound), oneInfinite(bound);
	oneNaN[7] = std::numeric_limits<float>::quiet_NaN();
	oneInfinite[7] = std::numeric_limits<float>::infinity();
	std::vector<Mesh::Face> outside(input.faces);
	outside.back()[1] = static_cast<Mesh::VIndex>(input.vertices.size());
	for (int which = 0; which < 9; ++which) {
		SCOPED_TRACE(which);
		Mesh::PieceParams params;
		params.simplify.vertexMaxError = bound;
		params.simplify.bound = which == 0 ? ErrorBound::Quadric : ErrorBound::Distance;
		params.simplify.reference = {input.vertices, input.faces, bound};
		if (which == 1)
			params.simplify.vertexError = none;
		else if (which == 2)
			params.simplify.reference.maxError = shortBound;
		else if (which == 3)
			params.simplify.reference.faces = outside;
		else if (which == 4)
			params.simplify.reference.faces = {};
		else if (which >= 5) // no bound to hold anything to, or one that is no distance
			params.simplify.reference.maxError = which == 5 ? none : which == 6 ? negative
			                                                     : which == 7   ? oneNaN
			                                                                    : oneInfinite;
		Mesh piece = input, mesh = input;
		Mesh::PieceResult result;
		piece.DecimatePiece(params, &result);
		ExpectSameMesh(piece, input);
		EXPECT_TRUE(result.vertexMaxError.empty());
		mesh.Simplify(params.simplify, &result);
		ExpectSameMesh(mesh, input);
		EXPECT_TRUE(result.vertexMaxError.empty());
	}
}

TEST(DecimatePiece, WithoutHolesAndComponentsEqualsSimplify)
{
	const Mesh input = PieceWithDefects(40, 9);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	Mesh::PieceParams params;
	params.closeHoles = false;
	params.simplify.vertexMaxError = bound;
	Mesh piece = input, simplified = input;
	piece.DecimatePiece(params);
	// the piece's repair drops the vertices no face uses, as Simplify does
	simplified.Simplify(params.simplify);
	EXPECT_LT(piece.faces.size(), input.faces.size());
	ExpectSameMesh(piece, simplified);
	EXPECT_TRUE(piece.BuildHalfEdges());
	EXPECT_TRUE(piece.ValidateHalfMesh());
}

TEST(DecimatePiece, AcceptsAMeshWithoutFaces)
{
	for (const bool drop : {true, false}) {
		SCOPED_TRACE(drop);
		Mesh piece;
		piece.vertices = {Mesh::Vertex(0, 0, 0), Mesh::Vertex(1, 0, 0), Mesh::Vertex(0, 1, 0)};
		const std::vector<float> bound(piece.vertices.size(), 4e-6f);
		Mesh::PieceParams params;
		params.repair.dropUnreferencedVertices = drop;
		params.components.minFaces = 8;
		params.simplify.vertexMaxError = bound;
		Mesh::PieceResult result;
		piece.DecimatePiece(params, &result);
		EXPECT_TRUE(piece.faces.empty());
		EXPECT_EQ(piece.vertices.size(), drop ? 0u : 3u);
		EXPECT_EQ(result.holesClosed, 0u);
		EXPECT_EQ(result.componentsRemoved, 0u);
	}
}

// a flat grid of unit cells
static Mesh FlatGrid(unsigned nx, unsigned ny)
{
	Mesh mesh;
	for (unsigned x = 0; x < nx; ++x)
		for (unsigned y = 0; y < ny; ++y)
			mesh.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.f);
	for (unsigned x = 0; x + 1 < nx; ++x)
		for (unsigned y = 0; y + 1 < ny; ++y) {
			const Mesh::VIndex a = x * ny + y, b = a + ny;
			mesh.faces.emplace_back(a, b, b + 1);
			mesh.faces.emplace_back(a, b + 1, a + 1);
		}
	return mesh;
}

// SimplifyDevice::Gpu. The distances are those of the CPU run, held in another
// order of collapses, so each test checks the contract and not the mesh.
static SimplifyArraysResult SimplifyOnGpu(const Mesh& input, SimplifyParams params)
{
	params.bound = ErrorBound::Distance;
	params.device = SimplifyDevice::Gpu;
	params.checkEdgeRecordsForTest = true;
	EXPECT_EQ(params.Conflict(), nullptr);
	SimplifyArraysResult output = SimplifyArrays(input.vertices, input.faces, params);
	EXPECT_LE(output.maxError, params.reference.Given() ? ErrorLimit(params.device) : 1.f);
	EXPECT_EQ(output.numEdgePointsAdrift, 0u);
	EXPECT_EQ(output.vertexOrigins.size(), output.vertices.size());
	EXPECT_EQ(output.faceOrigins.size(), output.faces.size());
	EXPECT_EQ(output.vertexMaxError.size(), output.vertices.size());
	EXPECT_EQ(output.vertexError.size(), output.vertices.size());
	Mesh mesh = MeshOf(output);
	EXPECT_TRUE(mesh.BuildHalfEdges());
	EXPECT_TRUE(mesh.ValidateHalfMesh());
	return output;
}

#define SKIP_WITHOUT_GPU() \
	if (!GpuAvailable())   \
	GTEST_SKIP() << "no GPU, or a build without HALFMESH_CUDA"

TEST(SimplifyGpu, BothSurfacesStayWithinTheBound)
{
	SKIP_WITHOUT_GPU();
	for (int shape = 0; shape < 4; ++shape) {
		SCOPED_TRACE(shape);
		Mesh input = shape == 0 ? BumpySphere(31) : shape == 1 ? WavySheet(80, 9)
		                                                       : corpus::CubeMesh(1.f);
		float tolerance = 2e-3f;
		if (shape == 1) // with a slot about as wide as the bound
			std::erase_if(input.faces, [&](const Mesh::Face& face) {
				const Mesh::Vertex middle = (input.vertices[face[0]] + input.vertices[face[1]] + input.vertices[face[2]]) / 3.f;
				return std::abs(middle.x() - 0.5f) < 0.5f / 80 && middle.y() < 0.4f;
			});
		if (shape == 2)
			for (int level = 0; level < 5; ++level)
				input.SubdivideFaces(std::vector<bool>(input.faces.size(), true));
		if (shape == 3) {
			if (!std::filesystem::exists(TestMeshPath()))
				continue;
			ASSERT_TRUE(input.Load(TestMeshPath()));
			tolerance = 1e-3f * static_cast<float>(BBoxDiag(input));
		}
		const std::vector<float> bound(input.vertices.size(), tolerance * tolerance);
		SimplifyParams params;
		params.vertexMaxError = bound;
		const SimplifyArraysResult output = SimplifyOnGpu(input, params);
		const double limit = tolerance * 1.001;
		EXPECT_LE(LargestDeviation(MeshOf(output), input), limit);
		for (const float error : output.vertexError)
			EXPECT_LE(error, limit * limit);
		// an order of its own, but no worse than that of the CPU
		params.bound = ErrorBound::Distance;
		const SimplifyArraysResult onCpu = SimplifyArrays(input.vertices, input.faces, params);
		EXPECT_LE(output.faces.size(), onCpu.faces.size() * 1.1 + 8);
		// and the same one each time
		const SimplifyArraysResult again = SimplifyOnGpu(input, params);
		ExpectSameMesh(MeshOf(again), MeshOf(output));
	}
}

// Narrow strips and holes about as wide as the tolerance: a new open edge is held
// by the one it stands for, not by the far side of a strip, so the outline of the
// output stays near that of the input too.
TEST(SimplifyGpu, TheNewOutlineStaysAtTheOldOne)
{
	SKIP_WITHOUT_GPU();
	const float tolerance = .6f; // of a cell
	for (uint32_t seed = 0; seed < 114; seed += 12) {
		SCOPED_TRACE(seed);
		const unsigned n = 10 + seed % 16;
		Mesh input = corpus::GridPlane(n);
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> unit(0.f, 1.f);
		for (Mesh::Vertex& v : input.vertices)
			v += Mesh::Vertex(.6f * unit(rng) - .3f, .6f * unit(rng) - .3f, 0.f);
		std::erase_if(input.faces, [&](const Mesh::Face&) { return unit(rng) < .3f; });
		input.InvalidateHalfMesh();
		input.Repair();
		const std::vector<float> bound(input.vertices.size(), tolerance * tolerance);
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.minAngle = 0;
		const SimplifyArraysResult output = SimplifyOnGpu(input, params);
		const Mesh mesh = MeshOf(output);
		EXPECT_LT(mesh.faces.size(), input.faces.size());
		for (const auto& [a, b] : OpenEdges(mesh))
			EXPECT_EQ(mesh.vertices[a], input.vertices[output.vertexOrigins[a]]); // none of them moves
		const auto Furthest = [](const Mesh& from, const Mesh& to) {
			const auto edges = OpenEdges(to);
			double furthest = 0;
			for (const auto& [a, b] : OpenEdges(from))
				for (int i = 0; i <= 4; ++i) {
					const Mesh::Vertex p = from.vertices[a] + (from.vertices[b] - from.vertices[a]) * (i / 4.f);
					double nearest = std::numeric_limits<double>::max();
					for (const auto& [c, d] : edges)
						nearest = std::min(nearest, DistanceToSegment(p, to.vertices[c], to.vertices[d]));
					furthest = std::max(furthest, nearest);
				}
			return furthest;
		};
		EXPECT_LE(Furthest(mesh, input), tolerance * 1.001);
		EXPECT_LE(Furthest(input, mesh), tolerance * 1.001);
	}
}

TEST(SimplifyGpu, LocksHold)
{
	SKIP_WITHOUT_GPU();
	Mesh input = WavySheet(60, 5);
	std::vector<uint8_t> locked(input.vertices.size(), 0);
	std::vector<float> bound(input.vertices.size(), 4e-6f);
	std::vector<uint8_t> all = locked;
	for (size_t v = 0; v < locked.size(); ++v) {
		if (v % 11 == 0)
			locked[v] = 1;
		if (std::abs(input.vertices[v].x() - 0.5f) < 0.02f)
			bound[v] = 0;
		all[v] = locked[v] || !(bound[v] > 0);
	}
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.locked = locked;
	const SimplifyArraysResult output = SimplifyOnGpu(input, params);
	EXPECT_LT(output.faces.size(), input.faces.size());
	Mesh mesh = MeshOf(output);
	mesh.vertexOrigins = output.vertexOrigins;
	ExpectLockedContract(input, mesh, all);
	for (size_t v = 0; v < mesh.vertices.size(); ++v)
		if (output.vertexOrigins[v] != math::NO_ID && !(bound[output.vertexOrigins[v]] > 0))
			EXPECT_EQ(output.vertexMaxError[v], 0.f);

	params.locked = {};
	std::fill(bound.begin(), bound.end(), 4e-6f);
	params.lockBoundary = true;
	const size_t numOpen = OpenEdges(input).size();
	EXPECT_EQ(OpenEdges(MeshOf(SimplifyOnGpu(input, params))).size(), numOpen);
	params.lockBoundary = false;
	std::vector<uint8_t> mask(input.vertices.size());
	for (size_t v = 0; v < mask.size(); ++v)
		mask[v] = input.vertices[v].x() == 0;
	params.lockBoundaryMask = mask;
	size_t numMasked = 0;
	const SimplifyArraysResult masked = SimplifyOnGpu(input, params);
	for (const Mesh::Vertex& v : masked.vertices)
		numMasked += v.x() == 0;
	EXPECT_EQ(numMasked, static_cast<size_t>(std::count(mask.begin(), mask.end(), 1)));
	EXPECT_LT(OpenEdges(MeshOf(masked)).size(), numOpen);

	// where only a few edges may go there are few of them in every round
	const Mesh grid = FlatGrid(250, 250);
	const std::vector<float> ample(grid.vertices.size(), 0.01f);
	const auto Free = [](float at) { return at >= 100 && at < 110; };
	std::vector<uint8_t> most(grid.vertices.size());
	for (size_t v = 0; v < most.size(); ++v)
		most[v] = !(Free(grid.vertices[v].x()) && Free(grid.vertices[v].y()));
	SimplifyParams few;
	few.vertexMaxError = ample;
	few.locked = most;
	EXPECT_LE(SimplifyOnGpu(grid, few).faces.size(), grid.faces.size() - 180);
}

// What the repair does for the CPU is done for the device too: a vertex of two
// fans and an edge of three faces are split, and a face that repeats a vertex or
// another face goes, as does a vertex without a face.
TEST(SimplifyGpu, DefectiveInputIsRepairedOrRefused)
{
	SKIP_WITHOUT_GPU();
	for (const bool faces : {false, true}) {
		SCOPED_TRACE(faces);
		Mesh input = WavySheet(40, 3);
		const Mesh::VIndex base = static_cast<Mesh::VIndex>(input.vertices.size());
		input.vertices.emplace_back(0.5f, 0.5f, 0.3f);
		input.vertices.emplace_back(0.6f, 0.5f, 0.3f);
		input.vertices.emplace_back(9.f, 9.f, 9.f); // no face has it
		const Mesh::Face on = input.faces[input.faces.size() / 2];
		input.faces.emplace_back(on[0], on[1], base); // a third face on an edge
		input.faces.emplace_back(Mesh::VIndex(700), base, base + 1); // a second fan
		if (faces) {
			input.faces.push_back(on);
			input.faces.emplace_back(on[0], on[1], on[1]);
		}
		const std::vector<float> bound(input.vertices.size(), 4e-6f);
		SimplifyParams params;
		params.vertexMaxError = bound;
		const SimplifyArraysResult output = SimplifyOnGpu(input, params);
		EXPECT_FALSE(output.refused);
		ASSERT_LT(output.faces.size(), input.faces.size() / 2);
		for (size_t v = 0; v < output.vertices.size(); ++v)
			if (output.vertexOrigins[v] != math::NO_ID)
				EXPECT_EQ(output.vertices[v], input.vertices[output.vertexOrigins[v]]);
		for (const Mesh::FIndex origin : output.faceOrigins)
			EXPECT_LT(origin, input.faces.size());
		EXPECT_EQ(std::count(output.vertexOrigins.begin(), output.vertexOrigins.end(), base + 2), 0);
		params.repair = false;
		const SimplifyArraysResult refused = SimplifyOnGpu(input, params);
		EXPECT_TRUE(refused.refused);
		EXPECT_TRUE(refused.faces.empty());
	}
}

// Two closed surfaces with an edge in common are two closed surfaces once its vertices
// are split: nothing of them is open.
TEST(SimplifyGpu, AnEdgeOfFourFacesIsTwoEdgesOnceSplit)
{
	SKIP_WITHOUT_GPU();
	const Mesh sphere = BumpySphere(3);
	Mesh input = sphere;
	const Mesh::Face on = sphere.faces[0];
	const Mesh::VIndex base = static_cast<Mesh::VIndex>(sphere.vertices.size());
	const Mesh::Vertex middle = (sphere.vertices[on[0]] + sphere.vertices[on[1]]) / 2;
	for (const Mesh::Vertex& v : sphere.vertices) { // half a turn about the edge's middle and the way out
		const Mesh::Vertex out = middle.normalized(), along = (sphere.vertices[on[1]] - sphere.vertices[on[0]]).normalized();
		const Mesh::Vertex offset = v - middle;
		input.vertices.push_back(middle + offset - 2 * out.dot(offset) * out - 2 * along.dot(offset) * along);
	}
	for (const Mesh::Face& face : sphere.faces) {
		Mesh::Face other;
		for (int c = 0; c < 3; ++c)
			other[c] = face[c] == on[0] ? on[1] : face[c] == on[1] ? on[0]
			                                                       : base + face[c];
		input.faces.push_back(other);
	}
	const std::vector<float> bound(input.vertices.size(), 1e-4f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	const SimplifyArraysResult free = SimplifyOnGpu(input, params);
	params.lockBoundary = true;
	const SimplifyArraysResult locked = SimplifyOnGpu(input, params);
	EXPECT_LT(free.faces.size(), input.faces.size() / 2);
	EXPECT_EQ(locked.faces, free.faces);
	EXPECT_EQ(locked.vertices, free.vertices);
	EXPECT_TRUE(OpenEdges(MeshOf(free)).empty());
}

// The error is a share of the bound that was given, however much larger than the mesh,
// and a mesh that came a little beyond it is not said to be within it.
TEST(SimplifyGpu, TheErrorIsAShareOfTheBound)
{
	SKIP_WITHOUT_GPU();
	const Mesh input = BumpySphere(3);
	for (const float boundSq : {1.f, 100.f, 1e8f, 1e30f}) {
		SCOPED_TRACE(boundSq);
		const std::vector<float> bound(input.vertices.size(), boundSq);
		SimplifyParams params;
		params.vertexMaxError = bound;
		const SimplifyArraysResult output = SimplifyOnGpu(input, params);
		const float largestSq = *std::max_element(output.vertexError.begin(), output.vertexError.end());
		EXPECT_GT(largestSq, 0.f);
		EXPECT_NEAR(output.maxError / std::sqrt(largestSq / boundSq), 1.f, 1e-3f);
	}

	const Mesh reference = FlatGrid(20, 20);
	Mesh beyond = reference;
	for (Mesh::Vertex& vertex : beyond.vertices)
		vertex.z() = 1.0001f;
	const std::vector<float> bound(beyond.vertices.size(), 1.f);
	const std::vector<uint8_t> locked(beyond.vertices.size(), 1);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.locked = locked;
	params.reference = {reference.vertices, reference.faces, bound};
	const SimplifyArraysResult output = SimplifyOnGpu(beyond, params);
	EXPECT_EQ(output.faces.size(), beyond.faces.size());
	EXPECT_GT(output.maxError, 1.00005f);
	EXPECT_GT(std::sqrt(output.vertexError[0]), 1.00005f);
}

// Where the nearest of the reference is too far no new edge ends, whatever else of the
// reference is within a larger bound there.
TEST(SimplifyGpu, NothingEndsAtAVertexOutOfReach)
{
	SKIP_WITHOUT_GPU();
	const Mesh input = FlatGrid(40, 40);
	Mesh reference = input; // below all of it, and nearer but held to less below a corner
	for (Mesh::Vertex& v : reference.vertices)
		v.z() = -0.3f;
	std::vector<float> referenceBound(reference.vertices.size(), 0.25f);
	const Mesh::VIndex base = static_cast<Mesh::VIndex>(reference.vertices.size());
	for (const Mesh::Vertex corner : {Mesh::Vertex(-1.f, -1.f, -0.1f), Mesh::Vertex(15.5f, -1.f, -0.1f), Mesh::Vertex(-1.f, 15.5f, -0.1f)}) {
		reference.vertices.push_back(corner);
		referenceBound.push_back(0.0025f);
	}
	reference.faces.emplace_back(base, base + 1, base + 2);
	const std::vector<float> bound(input.vertices.size(), 0.25f);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.reference = {reference.vertices, reference.faces, referenceBound};
	const SimplifyArraysResult output = SimplifyOnGpu(input, params);
	EXPECT_LT(output.faces.size(), input.faces.size() * 3 / 4);
	std::set<std::pair<Mesh::VIndex, Mesh::VIndex>> edges;
	for (const Mesh::Face& face : input.faces)
		for (int c = 0; c < 3; ++c) {
			edges.emplace(face[c], face[(c + 1) % 3]);
			edges.emplace(face[(c + 1) % 3], face[c]);
		}
	size_t numOut = 0;
	for (const Mesh::Face& face : output.faces)
		for (int c = 0; c < 3; ++c) {
			const Mesh::Vertex& v = output.vertices[face[c]];
			if (v.x() + v.y() > 14)
				continue;
			++numOut;
			for (const int other : {1, 2})
				EXPECT_TRUE(edges.contains({output.vertexOrigins[face[c]], output.vertexOrigins[face[(c + other) % 3]]}));
		}
	EXPECT_GT(numOut, 300u);
}

TEST(SimplifyGpu, SmallAndOddShapes)
{
	SKIP_WITHOUT_GPU();
	const float infinity = std::numeric_limits<float>::infinity();
	const auto Run = [](const Mesh& input, float boundSq) {
		const std::vector<float> bound(input.vertices.size(), boundSq);
		SimplifyParams params;
		params.vertexMaxError = bound;
		return SimplifyOnGpu(input, params);
	};
	EXPECT_EQ(Run(corpus::Triangle(), 1.f).faces.size(), 1u);
	EXPECT_EQ(Run(corpus::TetrahedronMesh(), infinity).faces.size(), 4u);
	Mesh two = corpus::TetrahedronMesh(); // through one point: split, and with no open edge
	for (int v = 1; v < 4; ++v)
		two.vertices.push_back(2 * two.vertices[0] - two.vertices[v]);
	for (int f = 0; f < 4; ++f)
		two.faces.push_back(two.faces[f].unaryExpr([](Mesh::VIndex v) { return v ? v + 3 : 0; }).reverse());
	EXPECT_EQ(Run(two, 1e-6f).vertices.size(), 8u);
	// edges of many thousand tolerances, in no plane of the axes
	Mesh plane = corpus::GridPlane(48);
	for (Mesh::Vertex& v : plane.vertices)
		v = Mesh::Vertex(.8f * v.x() - .36f * v.y(), .6f * v.x() + .48f * v.y(), .8f * v.y());
	EXPECT_LE(Run(plane, 1e-6f).faces.size(), 16u);
	// nothing to do is nothing spent
	const SimplifyArraysResult untouched = Run(BumpySphere(4), 0.f);
	EXPECT_EQ(untouched.maxError, 0.f);
	EXPECT_EQ(*std::max_element(untouched.vertexError.begin(), untouched.vertexError.end()), 0.f);
	Mesh degenerate = corpus::Triangle();
	degenerate.faces[0][1] = degenerate.faces[0][0];
	EXPECT_TRUE(Run(degenerate, 1.f).faces.empty());
	// only the guards are left under no bound at all
	const Mesh sphere = BumpySphere(2);
	EXPECT_LT(Run(sphere, infinity).faces.size(), sphere.faces.size() / 4);
	// more faces at the apex than are taken at a time
	const Mesh cone = corpus::Cone(3000);
	const SimplifyArraysResult output = Run(cone, 1e-6f);
	EXPECT_LE(output.faces.size(), cone.faces.size());
	EXPECT_LE(LargestDeviation(MeshOf(output), cone), 1e-3 * 1.001);
}

// A piece cut from a larger mesh, whose outline is held and which the reference goes on
// beyond: with the rest around it again nothing is further than the bound. Faces of the
// reference that only lie next to each other, without a vertex in common, are one
// surface too.
TEST(SimplifyGpu, APieceAgainstAReferenceThatGoesOn)
{
	if (!GpuAvailable())
		GTEST_SKIP() << "no GPU";
	const Mesh raw = WavySheet(100, 21);
	Mesh apart;
	for (const Mesh::Face& face : raw.faces) {
		const Mesh::VIndex first = static_cast<Mesh::VIndex>(apart.vertices.size());
		for (int c = 0; c < 3; ++c)
			apart.vertices.push_back(raw.vertices[face[c]]);
		apart.faces.emplace_back(first, first + 1, first + 2);
	}
	// each copy moved by next to nothing
	Mesh loose = apart;
	for (size_t v = 0; v < loose.vertices.size(); ++v)
		loose.vertices[v].z() += 1e-7f * static_cast<float>(v % 3);
	const float boundSq = 1.2e-7f;
	const double limit = std::sqrt(boundSq) * 1.001;
	const std::vector<float> rawBound(raw.vertices.size(), boundSq), quarter(raw.vertices.size(), boundSq / 4), apartBound(apart.vertices.size(), boundSq);
	SimplifyParams first;
	first.bound = ErrorBound::Distance;
	first.vertexMaxError = quarter;
	const Mesh whole = MeshOf(SimplifyArrays(raw.vertices, raw.faces, first));
	Mesh piece = whole, rest = whole;
	const auto Beyond = [&](const Mesh::Face& face) { return whole.vertices[face[0]].x() + whole.vertices[face[1]].x() + whole.vertices[face[2]].x() > 2.4f; };
	std::erase_if(piece.faces, Beyond);
	std::erase_if(rest.faces, [&](const Mesh::Face& face) { return !Beyond(face); });
	piece.RemoveUnreferencedVertices();
	const std::vector<float> bound(piece.vertices.size(), boundSq);
	size_t numWelded = 0;
	for (const Mesh* reference : {&raw, static_cast<const Mesh*>(&apart), static_cast<const Mesh*>(&loose)}) {
		SCOPED_TRACE(reference == &raw ? "welded" : reference == &apart ? "apart"
		                                                                : "loose");
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.lockBoundary = true;
		params.reference = {reference->vertices, reference->faces, reference == &raw ? rawBound : apartBound};
		const SimplifyArraysResult output = SimplifyOnGpu(piece, params);
		EXPECT_LT(output.faces.size(), piece.faces.size() * 9 / 10);
		if (reference == &raw)
			numWelded = output.faces.size();
		EXPECT_NEAR(static_cast<double>(output.faces.size()), static_cast<double>(numWelded), 0.06 * static_cast<double>(numWelded));
		const Deviation toRaw = DeviationFrom(MeshOf(output), raw);
		EXPECT_LE(toRaw.vertices, limit);
		EXPECT_LE(toRaw.edges, limit);
		Mesh around = rest;
		around.Join(MeshOf(output));
		const Deviation toResult = DeviationFrom(raw, around);
		EXPECT_LE(toResult.vertices, limit);
		EXPECT_LE(toResult.edges, limit);
	}
}

// A sheet with holes, some of them through one vertex, loose parts, repeated faces,
// vertices without one and, with `threeFaces`, edges of three faces.
static Mesh PieceWithDefects(uint32_t seed, bool threeFaces)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> share(0, 1);
	Mesh mesh = ScatteredGrid(24, 24, 24, 24, rng);
	for (Mesh::Vertex& vertex : mesh.vertices)
		vertex.z() = std::sin(0.4f * vertex.x()) + 0.2f * share(rng);
	const float torn = seed % 2 ? 0.02f : 0.3f;
	std::erase_if(mesh.faces, [&](const Mesh::Face&) { return share(rng) < torn; });
	const size_t numFaces = mesh.faces.size();
	for (int i = 0; i < 12; ++i) {
		const Mesh::Face face = mesh.faces[rng() % numFaces];
		const Mesh::VIndex next = static_cast<Mesh::VIndex>(mesh.vertices.size());
		const Mesh::Vertex away(0.f, 0.f, 3.f + i);
		switch (i % 4) {
		case 0: mesh.faces.emplace_back(face[1], face[2], face[0]); break;
		case 1: mesh.faces.emplace_back(face[0], face[1], face[0]); break;
		case 2:
			mesh.vertices.push_back(mesh.vertices[face[2]] + away);
			if (threeFaces)
				mesh.faces.emplace_back(face[0], face[1], next);
			break;
		default:
			for (int c = 0; c < 3; ++c)
				mesh.vertices.push_back(mesh.vertices[face[c]] + away);
			mesh.faces.emplace_back(next, next + 1, next + 2);
			mesh.vertices.push_back(away);
		}
	}
	std::shuffle(mesh.faces.begin(), mesh.faces.end(), rng);
	return mesh;
}

// What is left of a piece, whatever the order: each face by the places and the sources
// of its corners and its own source, turned to begin with the least of them.
static std::vector<std::vector<float>> ContentOf(const Mesh& mesh)
{
	std::vector<std::vector<float>> content;
	for (size_t f = 0; f < mesh.faces.size(); ++f) {
		std::array<std::array<float, 4>, 3> corners;
		for (int c = 0; c < 3; ++c) {
			const Mesh::VIndex v = mesh.faces[f][c];
			const Mesh::Vertex& at = mesh.vertices[v];
			corners[c] = {at.x(), at.y(), at.z(), mesh.vertexOrigins[v] == math::NO_ID ? -1.f : static_cast<float>(mesh.vertexOrigins[v])};
		}
		std::rotate(corners.begin(), std::min_element(corners.begin(), corners.end()), corners.end());
		std::vector<float>& row = content.emplace_back();
		for (const auto& corner : corners)
			row.insert(row.end(), corner.begin(), corner.end());
		row.push_back(mesh.faceOrigins[f] == math::NO_ID ? -1.f : static_cast<float>(mesh.faceOrigins[f]));
	}
	std::sort(content.begin(), content.end());
	return content;
}

// A hole whose rim passes a point twice, as two vertices that are both next to one away
// from the rim: made one vertex, they would leave an edge of four faces.
static Mesh HoleThroughOnePointTwice()
{
	Mesh input;
	for (const auto& [x, y, z] : std::initializer_list<std::array<float, 3>>{{0, 0, 0}, {0, 0, 0}, {1, -.5f, 0}, {1, .5f, 0}, {-1, .5f, 0}, {-1, -.5f, 0}, {2, -.7f, .1f}, {2, .7f, .1f}, {3, 0, 1}})
		input.vertices.emplace_back(x, y, z);
	for (int i = 0; i < 10; ++i)
		input.vertices.emplace_back(6 * std::cos(.2f * i * std::numbers::pi_v<float>), 6 * std::sin(.2f * i * std::numbers::pi_v<float>), 0.f);
	for (const auto& [a, b, c] : std::initializer_list<std::array<uint32_t, 3>>{{0, 2, 6}, {2, 3, 6}, {3, 7, 6}, {3, 1, 7}, {8, 0, 6}, {8, 6, 7}, {8, 7, 1}})
		input.faces.emplace_back(a, b, c);
	const uint32_t around[]{8, 1, 4, 5, 0, 8};
	for (uint32_t i = 0; i < 5; ++i) {
		const uint32_t out = 9 + 2 * i, next = 9 + (2 * i + 2) % 10;
		input.faces.emplace_back(around[i], around[i + 1], out + 1);
		input.faces.emplace_back(around[i], out + 1, out);
		input.faces.emplace_back(out + 1, around[i + 1], next);
	}
	return input;
}

// With nothing that may be decimated, a piece shows what its other stages made of it.
// (an edge of three faces may be cut in another way there)
TEST(SimplifyGpu, TheStagesOfAPieceAreThoseOfTheCpu)
{
	SKIP_WITHOUT_GPU();
	unsigned numClosed = 0, numRemoved = 0;
	constexpr uint32_t kSeeds = 12, kPoint = kSeeds, kNothingLeft = kSeeds + 1;
	for (uint32_t seed = 0; seed <= kNothingLeft; ++seed) {
		SCOPED_TRACE(seed);
		const Mesh input = seed == kPoint ? HoleThroughOnePointTwice() : PieceWithDefects(seed, false);
		std::mt19937 rng(seed);
		const auto Some = [&](unsigned oneIn) {
			std::vector<uint8_t> mask(input.vertices.size());
			for (uint8_t& set : mask)
				set = rng() % oneIn == 0;
			return mask;
		};
		const std::vector<float> bound(input.vertices.size(), 0.f);
		const std::vector<uint8_t> exclude = Some(60), keep = Some(20);
		std::vector<uint8_t> only = Some(40);
		for (uint8_t& set : only)
			set = !set;
		Mesh::PieceParams params;
		params.holes.maxHoleEdges = seed % 3 ? 20 : 0;
		params.holes.maxPerimeter = seed % 5 == 1 ? 12.f : 0.f;
		if (seed % 4 == 1)
			params.holes.exclude = exclude;
		if (seed % 4 == 2)
			params.holes.only = only;
		params.components.minFaces = seed % 3 == 1 ? 0 : 5;
		params.components.minArea = seed % 3 == 2 ? 0.f : 2.f;
		if (seed % 4 == 3)
			params.components.keep = keep;
		if (seed == kNothingLeft)
			params.components = {.minFaces = 1u << 30};
		params.simplify.vertexMaxError = bound;
		params.simplify.bound = ErrorBound::Distance;
		std::vector<std::vector<float>> content[2];
		Mesh::PieceResult result[2];
		for (const int there : {0, 1}) {
			params.simplify.device = there ? SimplifyDevice::Gpu : SimplifyDevice::Cpu;
			Mesh piece = input;
			piece.TrackOrigins();
			piece.DecimatePiece(params, &result[there]);
			EXPECT_TRUE(piece.ValidateInvariants());
			content[there] = ContentOf(piece);
		}
		EXPECT_EQ(result[1].holesClosed, result[0].holesClosed);
		EXPECT_EQ(result[1].componentsRemoved, result[0].componentsRemoved);
		EXPECT_TRUE(content[1] == content[0]);
		EXPECT_EQ(content[1].empty(), seed == kNothingLeft);
		EXPECT_TRUE(seed != kPoint || result[1].holesClosed == 1);
		numClosed += result[1].holesClosed;
		numRemoved += result[1].componentsRemoved;
	}
	EXPECT_GT(numClosed, 50u);
	EXPECT_GT(numRemoved, 50u);
}

#ifdef HALFMESH_CUDA
// A row in device memory for the time of a test.
template <typename T>
class DeviceRow
{
	public:
	explicit DeviceRow(const std::vector<T>& from) :
	    size(from.size())
	{
		EXPECT_EQ(cudaMalloc(&data, std::max<size_t>(1, size * sizeof(T))), cudaSuccess);
		EXPECT_EQ(cudaMemcpy(data, static_cast<const void*>(from.data()), size * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
	}
	~DeviceRow() { cudaFree(data); }
	DeviceRow(const DeviceRow&) = delete;
	DeviceRow& operator=(const DeviceRow&) = delete;
	operator std::span<const T>() const { return {static_cast<const T*>(data), size}; }

	private:
	void* data{nullptr};
	size_t size;
};

template <typename T>
static std::vector<T> FromDevice(const std::shared_ptr<T>& row, size_t size)
{
	std::vector<T> values(size);
	EXPECT_EQ(cudaMemcpy(static_cast<void*>(values.data()), row.get(), size * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
	return values;
}

// A mesh that is in the memory of the GPU gives what the same mesh gives from the host.
TEST(SimplifyGpu, APieceInDeviceMemoryIsDecimatedThere)
{
	SKIP_WITHOUT_GPU();
	for (const bool against : {false, true}) {
		SCOPED_TRACE(against);
		const Mesh input = PieceWithDefects(7, true), reference = PieceWithDefects(7, true);
		std::vector<float> bound(input.vertices.size(), 0.01f);
		std::vector<uint8_t> locked(input.vertices.size(), 0), exclude(locked), keep(locked);
		for (size_t v = 0; v < bound.size(); v += 17) {
			bound[v] = -2.f;
			locked[(v + 5) % bound.size()] = 1;
			exclude[v / 9] = 1;
			keep[bound.size() - 1 - v / 40] = 1;
		}
		const std::vector<float> refBound(reference.vertices.size(), 0.01f);
		Mesh::PieceParams params;
		params.holes.maxHoleEdges = 30;
		params.holes.exclude = exclude;
		params.components.minFaces = 6;
		params.components.keep = keep;
		params.simplify.vertexMaxError = bound;
		params.simplify.locked = locked;
		params.simplify.bound = ErrorBound::Distance;
		params.simplify.device = SimplifyDevice::Gpu;
		if (against)
			params.simplify.reference = {reference.vertices, reference.faces, refBound};
		Mesh piece = input;
		piece.TrackOrigins();
		Mesh::PieceResult expected;
		piece.DecimatePiece(params, &expected);
		EXPECT_LT(piece.faces.size(), input.faces.size());

		const DeviceRow vertices(input.vertices), refVertices(reference.vertices);
		const DeviceRow faces(input.faces), refFaces(reference.faces);
		const DeviceRow bounds(bound), refBounds(refBound);
		const DeviceRow lockedThere(locked), excludeThere(exclude), keepThere(keep);
		params.holes.exclude = excludeThere;
		params.components.keep = keepThere;
		params.simplify.vertexMaxError = bounds;
		params.simplify.locked = lockedThere;
		if (against)
			params.simplify.reference = {refVertices, refFaces, refBounds};
		const Mesh::GpuPieceResult there = Mesh::DecimatePieceOnGpu(vertices, faces, params);
		EXPECT_TRUE(FromDevice(there.vertices, there.numVertices) == piece.vertices);
		EXPECT_TRUE(FromDevice(there.faces, there.numFaces) == piece.faces);
		EXPECT_EQ(FromDevice(there.vertexOrigins, there.numVertices), piece.vertexOrigins);
		EXPECT_EQ(FromDevice(there.faceOrigins, there.numFaces), piece.faceOrigins);
		EXPECT_EQ(FromDevice(there.vertexMaxError, there.numVertices), expected.vertexMaxError);
		EXPECT_EQ(FromDevice(there.vertexError, there.numVertices), expected.vertexError);
		EXPECT_EQ(there.maxError, expected.maxError);
		EXPECT_EQ(there.holesClosed, expected.holesClosed);
		EXPECT_EQ(there.componentsRemoved, expected.componentsRemoved);
		EXPECT_GT(there.holesClosed, 0u);

		// without faces nothing is left (an empty row has no place)
		std::vector<Mesh::Face> none;
		none.reserve(1);
		const Mesh::GpuPieceResult nothing = Mesh::DecimatePieceOnGpu(vertices, none, params);
		EXPECT_EQ(nothing.numVertices + nothing.numFaces, 0u);
		EXPECT_TRUE(nothing.vertices && nothing.faces);

		// what does not fit is refused, with faces and without
		params.simplify.vertexMaxError = bound;
		EXPECT_THROW(Mesh::DecimatePieceOnGpu(vertices, faces, params), std::invalid_argument);
		EXPECT_THROW(Mesh::DecimatePieceOnGpu(vertices, none, params), std::invalid_argument);
		params.simplify.vertexMaxError = bounds;
		std::vector<Mesh::Face> outside = input.faces;
		outside.back()[1] = static_cast<uint32_t>(input.vertices.size());
		EXPECT_THROW(Mesh::DecimatePieceOnGpu(vertices, DeviceRow(outside), params), std::invalid_argument);
		params.simplify.repair = false;
		EXPECT_THROW(Mesh::DecimatePieceOnGpu(vertices, faces, params), std::invalid_argument);
		EXPECT_THROW(Mesh::DecimatePieceOnGpu(vertices, none, params), std::invalid_argument);
	}
}
#endif

static double AreaOf(const Mesh& mesh)
{
	double area = 0;
	for (const Mesh::Face& face : mesh.faces)
		area += 0.5 * (mesh.vertices[face[1]] - mesh.vertices[face[0]]).cross(mesh.vertices[face[2]] - mesh.vertices[face[0]]).cast<double>().norm();
	return area;
}

// An edge of the reference that runs over thousands of faces of the mesh is held to its
// end: the mesh draws back from it only behind a long stretch where it lies under it.
TEST(SimplifyGpu, ALongEdgeOfTheReferenceIsHeldToItsEnd)
{
	SKIP_WITHOUT_GPU();
	constexpr unsigned kLead = 2300, kLength = kLead + 500;
	Mesh strip = FlatGrid(kLength, 3);
	for (Mesh::Vertex& vertex : strip.vertices) {
		const float along = (vertex.x() - kLead) / 250 * 3.14159265f;
		const float top = along < 0 ? 2.f : 0.75f + 1.25f * std::cos(2 * along);
		vertex.y() = vertex.y() == 0 ? -1.f : vertex.y() == 1 ? (top - 1) / 2
		                                                      : top;
	}
	Mesh reference;
	reference.vertices = {{-10.f, 0.f, 0.f}, {kLength + 10.f, 0.f, 0.f}, {kLength / 2.f, -9000.f, 0.f}, {kLength / 2.f, 9000.f, 0.f}};
	reference.faces = {{0, 2, 1}, {0, 1, 3}};
	constexpr float kBound = 0.1f;
	const std::vector<float> bound(strip.vertices.size(), kBound * kBound), referenceBound(4, kBound * kBound);
	SimplifyParams params;
	params.vertexMaxError = bound;
	params.reference = {reference.vertices, reference.faces, referenceBound};
	const Mesh output = MeshOf(SimplifyOnGpu(strip, params));
	EXPECT_LT(output.faces.size(), strip.faces.size() / 10);
	const TriangleBVH before(strip), after(output);
	float largest = 0;
	for (unsigned i = 0; i < 4 * kLength; ++i) {
		const Mesh::Vertex point(static_cast<float>(i) / 4, 0.f, 0.f);
		if (before.NearestPoint(point).dist <= kBound)
			largest = std::max(largest, after.NearestPoint(point).dist);
	}
	EXPECT_LE(largest, kBound * 1.001f);
}

// Where the reference goes on beyond the mesh, or is one face under all of it, it says
// nothing of where the mesh ends.
TEST(SimplifyDistance, TheOutlineOfTheMeshIsHeldAgainstAReferenceThatGoesOn)
{
	const Mesh grid = FlatGrid(41, 41);
	Mesh square;
	square.vertices = {{0.f, 0.f, 0.f}, {40.f, 0.f, 0.f}, {40.f, 40.f, 0.f}, {0.f, 40.f, 0.f}};
	square.faces = {{0, 1, 2}, {0, 2, 3}};
	Mesh notched = grid;
	std::erase_if(notched.faces, [&](const Mesh::Face& face) {
		const Mesh::Vertex center = (grid.vertices[face[0]] + grid.vertices[face[1]] + grid.vertices[face[2]]) / 3;
		return center.x() > 15 && center.x() < 25 && center.y() > 10;
	});
	notched.RemoveUnreferencedVertices();
	constexpr float kBound = 0.1f;
	for (const SimplifyDevice device : Devices())
		for (const Mesh* mesh : {&grid, static_cast<const Mesh*>(&notched)})
			for (const Mesh* reference : {&grid, static_cast<const Mesh*>(&square)}) {
				SCOPED_TRACE(std::string(device == SimplifyDevice::Gpu ? "GPU" : "CPU") + (mesh == &grid ? ", whole" : ", notched") + (reference == &grid ? ", fine" : ", coarse"));
				const std::vector<float> bound(mesh->vertices.size(), kBound * kBound), referenceBound(reference->vertices.size(), kBound * kBound);
				SimplifyParams params;
				params.bound = ErrorBound::Distance;
				params.device = device;
				params.vertexMaxError = bound;
				params.reference = {reference->vertices, reference->faces, referenceBound};
				const Mesh output = MeshOf(SimplifyArrays(mesh->vertices, mesh->faces, params));
				EXPECT_LT(output.faces.size(), mesh->faces.size() / 2);
				EXPECT_NEAR(AreaOf(output), AreaOf(*mesh), 1.0);
			}
}

// With or without a GPU: what it does not do is refused, not done another way.
TEST(SimplifyGpu, WhatItCannotDoIsRefused)
{
	const Mesh input = WavySheet(16, 3);
	const std::vector<float> bound(input.vertices.size(), 4e-6f);
	for (int option = 0; option < 4; ++option) {
		SCOPED_TRACE(option);
		if (option == 3 && GpuAvailable())
			continue;
		SimplifyParams params;
		params.vertexMaxError = bound;
		params.device = SimplifyDevice::Gpu;
		params.bound = option == 0 ? ErrorBound::Quadric : ErrorBound::Distance;
		params.wholeFaces = option == 1;
		if (option == 2)
			params.target = 0.5f;
		EXPECT_NE(params.Conflict(), nullptr);
#ifdef NDEBUG // (else it is an assertion)
		if (option == 3)
			EXPECT_THROW(SimplifyArrays(input.vertices, input.faces, params), std::runtime_error);
#endif
		Mesh refused = input;
		refused.Simplify(params);
		ExpectSameMesh(refused, input);
	}
}

} // namespace
} // namespace halfmesh
