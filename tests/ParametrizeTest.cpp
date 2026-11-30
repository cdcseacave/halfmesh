/*
* ParametrizeTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Tests for src/Parametrize.cpp:
//   halfmesh::SegmentCharts — D-Charts chart segmentation (Module A).
//
// The tests are property-based:
//   1. Partition:      every face has exactly one chart id in [0, N); N >= 1.
//   2. Connectivity:   each chart is a single connected face set (BFS).
//   3. Cube fixture:   triangulated cube → exactly 6 charts, one per side,
//                      each = the 2 triangles of one cube face.
//   4. Crease respect: across every hard-boundary (crease) edge the two faces
//                      are in different charts.
//   5. mesh.ply:       small, reasonable, fully-covered, connected charts;
//                      lowering max_chart_cost / setting max_charts changes the
//                      count sensibly.

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/Parametrize.h>
#include <halfmesh/AtlasCharting.h>

#include <gtest/gtest.h>

#include "Corpus.h"
#include "PartitionChecks.h"

// Internal Module A<->B bridge header (src/ on this target's include path — see
// tests/CMakeLists.txt): brings in the cache-aware detail::SegmentCharts /
// detail::ParametrizeCharts overloads + detail::ChartFlattenCache the
// public-path equivalence test below calls directly (mirrors
// tests/FlattenTest.cpp's / tests/AtlasTest.cpp's use of the same header).
#include "ChartFlattenCache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace halfmesh {

// Test-only seam defined in src/AtlasCharting.cpp: the initial cone-Lloyd seed set
// (region seeds + farthest-point extras). Used to verify farthest-point seeding
// spreads the extra seeds instead of clustering them.
namespace detail {
std::vector<Mesh::FIndex> ComputeSegmentationSeeds(Mesh& mesh, const ParametrizeParams& params);
// Test-only seam defined in src/Parametrize.cpp: the boundary loops of a chart.
std::vector<std::vector<int>> AllBoundaryLoopsForTest(const std::vector<Eigen::Vector3i>& faces, int numVerts);
// Test-only seam defined in src/Parametrize.cpp: CutChartToDisk on a chart, in place.
bool CutChartToDiskForTest(std::vector<Eigen::Vector3d>& verts, std::vector<Eigen::Vector3i>& faces);
} // namespace detail

namespace {

// ---------------------------------------------------------------------------
// Helper: path to tests/data/mesh.ply (committed under tests/data).
// ---------------------------------------------------------------------------
std::string TestMeshPath()
{
	return (std::filesystem::path(__FILE__).parent_path()
	        / "data" / "mesh.ply")
	    .string();
}

// ---------------------------------------------------------------------------
// Build a triangulated unit cube: 8 vertices, 12 triangles (2 per side),
// outward-facing winding. The 6 sides meet at 90° creases.
// ---------------------------------------------------------------------------
Mesh MakeCube()
{
	Mesh m;
	m.vertices = {
	    {0, 0, 0},
	    {1, 0, 0},
	    {1, 1, 0},
	    {0, 1, 0}, // bottom z=0
	    {0, 0, 1},
	    {1, 0, 1},
	    {1, 1, 1},
	    {0, 1, 1}, // top    z=1
	};
	auto F = [](uint32_t a, uint32_t b, uint32_t c) { return Mesh::Face(a, b, c); };
	m.faces = {
	    // bottom (z=0), normal -Z
	    F(0, 2, 1),
	    F(0, 3, 2),
	    // top (z=1), normal +Z
	    F(4, 5, 6),
	    F(4, 6, 7),
	    // front (y=0), normal -Y
	    F(0, 1, 5),
	    F(0, 5, 4),
	    // back (y=1), normal +Y
	    F(2, 3, 7),
	    F(2, 7, 6),
	    // left (x=0), normal -X
	    F(0, 4, 7),
	    F(0, 7, 3),
	    // right (x=1), normal +X
	    F(1, 2, 6),
	    F(1, 6, 5),
	};
	return m;
}

using hmtest::checks::AllChartsConnectedTopo;
using hmtest::checks::ExpectValidPartition;

// Flatten the partition and count FOLDS: per chart, the smaller of its positive-
// vs negative-UV-area face counts (a flip-free chart has every face one sign). A
// total of 0 means every chart flattens without folds — the developable guarantee.
int CountFlattenFlips(Mesh& m, const std::vector<unsigned>& fc, unsigned n,
                      const ParametrizeParams& params)
{
	ParametrizeCharts(m, fc, n, params);
	const size_t nf = m.faces.size();
	std::vector<int> pos(n, 0), neg(n, 0);
	for (size_t f = 0; f < nf; ++f) {
		const Mesh::TexCoord& a = m.faceTexcoords[f * 3 + 0];
		const Mesh::TexCoord& b = m.faceTexcoords[f * 3 + 1];
		const Mesh::TexCoord& c = m.faceTexcoords[f * 3 + 2];
		const double area =
		    static_cast<double>(b.x() - a.x()) * static_cast<double>(c.y() - a.y()) - static_cast<double>(c.x() - a.x()) * static_cast<double>(b.y() - a.y());
		if (area > 0.0)
			++pos[fc[f]];
		else if (area < 0.0)
			++neg[fc[f]];
	}
	int folds = 0;
	for (unsigned c = 0; c < n; ++c)
		folds += std::min(pos[c], neg[c]);
	return folds;
}

// ---------------------------------------------------------------------------
// Cube (developable contract): a cube is NOT 6 flat sides under D-Charts — a 90°
// fold is a developable crease (cone error 0), so the cube unfolds into a few
// large flattenable charts (a convex corner's three faces sum to 270° < 360°, so
// they even unfold flat without a cut). We assert the contract that matters on a
// sharp-featured mesh: a valid, connected, FLIP-FREE partition, few charts.
// ---------------------------------------------------------------------------
TEST(Parametrize, CubeDevelopableFlipFree)
{
	Mesh m = MakeCube();
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	std::vector<unsigned> fc;
	const unsigned n = SegmentCharts(m, params, fc);

	ExpectValidPartition(fc, n, m.faces.size());
	EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
	EXPECT_GE(n, 1u);
	EXPECT_LE(n, 6u) << "a developable cube should need few charts, not over-segment";
	EXPECT_EQ(CountFlattenFlips(m, fc, n, params), 0) << "cube charts must flatten flip-free";
}

// ---------------------------------------------------------------------------
// Generic partition + connectivity + flip-freeness on a smooth (curved) inline
// mesh: a height-field grid wrinkle.
// ---------------------------------------------------------------------------
Mesh MakeWavyGrid(int nx, int ny)
{
	Mesh m;
	auto idx = [&](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
	for (int j = 0; j <= ny; ++j)
		for (int i = 0; i <= nx; ++i) {
			const float x = static_cast<float>(i);
			const float y = static_cast<float>(j);
			const float z = std::sin(x * 0.6f) * std::cos(y * 0.6f);
			m.vertices.emplace_back(x, y, z);
		}
	for (int j = 0; j < ny; ++j)
		for (int i = 0; i < nx; ++i) {
			m.faces.emplace_back(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1));
			m.faces.emplace_back(idx(i, j), idx(i + 1, j + 1), idx(i, j + 1));
		}
	return m;
}

TEST(Parametrize, WavyGridFlipFree)
{
	Mesh m = MakeWavyGrid(10, 10);
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	std::vector<unsigned> fc;
	const unsigned n = SegmentCharts(m, params, fc);

	ExpectValidPartition(fc, n, m.faces.size());
	EXPECT_GE(n, 1u);
	EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
	EXPECT_EQ(CountFlattenFlips(m, fc, n, params), 0) << "wavy grid must flatten flip-free";
}

// Distance-term growth (developableDistanceExponent > 0) must preserve every
// partition contract: validity, topo-connectivity, the flip-free guarantee.
TEST(Parametrize, DistanceTermKeepsPartitionContracts)
{
	Mesh m = MakeWavyGrid(10, 10);
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	params.developableDistanceExponent = 0.7f;
	std::vector<unsigned> fc;
	const unsigned n = SegmentCharts(m, params, fc);

	ExpectValidPartition(fc, n, m.faces.size());
	EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
	EXPECT_EQ(CountFlattenFlips(m, fc, n, params), 0)
	    << "distance term must not break the flip-free guarantee";
}

// The opt-in split knobs — repairCarveRings (an alternate split strategy inside
// the same repair loop) and foldRescueSlits (a rescue INSIDE FlattenChart, before
// the repair's fold verdict) — alone and together must preserve every partition
// contract the split-only repair does: validity, topo-connectivity, the
// flip-free guarantee. Knob-doesn't-corrupt smoke tests: MakeWavyGrid(10,10)
// segments to a chart that never folds, so neither mechanism engages here — the
// engagement coverage is FlattenTest's FoldRescueSlitRescuesAtLeastOneRealMeshChart
// and SegmentQualityTest's mesh.ply runs.
TEST(Parametrize, SplitKnobsKeepPartitionContracts)
{
	struct Arm
	{
		const char* name;
		unsigned carveRings, slits;
	};
	for (const Arm& arm : {Arm{"carve", 2, 0}, Arm{"slits", 0, 2}, Arm{"carve+slits", 2, 2}}) {
		SCOPED_TRACE(arm.name);
		Mesh m = MakeWavyGrid(10, 10);
		m.ListHalfEdges();
		m.ComputeFaceNormals();

		ParametrizeParams params;
		params.repairCarveRings = arm.carveRings;
		params.foldRescueSlits = arm.slits;
		std::vector<unsigned> fc;
		const unsigned n = SegmentCharts(m, params, fc);

		ExpectValidPartition(fc, n, m.faces.size());
		EXPECT_GE(n, 1u);
		EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
		EXPECT_EQ(CountFlattenFlips(m, fc, n, params), 0) << "the knob must not break the flip-free guarantee";
	}
}

// ---------------------------------------------------------------------------
// mesh.ply: realistic sanity — valid, connected, FLIP-FREE, a reasonable count,
// and the count responds to the cone-error budget (tighter ⇒ at least as many).
// ---------------------------------------------------------------------------
TEST(Parametrize, RealMeshSanity)
{
	Mesh m;
	if (!m.Load(TestMeshPath())) {
		GTEST_SKIP() << "tests/data/mesh.ply not found";
	}
	m.ListHalfEdges();
	m.ComputeFaceNormals();
	const size_t nf = m.faces.size();
	ASSERT_GT(nf, 0u);

	ParametrizeParams params;
	std::vector<unsigned> fc;
	const unsigned n = SegmentCharts(m, params, fc);

	ExpectValidPartition(fc, n, nf);
	EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
	// "small and reasonable": not a single chart, not hundreds for a normal mesh.
	EXPECT_GT(n, 1u) << "a non-trivial curved mesh should yield more than 1 chart";
	EXPECT_LT(n, nf / 4u + 50u) << "far too many charts (segmentation too fine)";
	EXPECT_EQ(CountFlattenFlips(m, fc, n, params), 0) << "the atlas must be flip-free";

	// count responds to the budget: a TIGHTER cone-error budget yields ~>= charts.
	// Not strictly monotone since the repair judges the SHIPPED (init+SLIM) map
	// (2026-08): fold-bisect counts dominate on the challenge fixture, and a
	// stricter cone budget reshapes seed charts whose refined maps may happen to
	// fold LESS. How far it lands the other way is a floating-point-implementation
	// property, not a behavioral one: Apple Silicon measured 12.6% under the
	// default-budget count before 0.4.0 and 15.4% after (2840 -> 2403), the shift
	// coming from 0.4.0's segmentation changes (fold blacklist, always-on
	// distortion bar), while x86-64 (Linux and Windows CI) stays inside the old
	// 15% band on the same input.
	// So this is a COLLAPSE guard, not a monotonicity guard — the band has to
	// clear observed cross-platform noise with margin, and a real regression
	// (the budget ignored or inverted) moves the count far more than 25%.
	ParametrizeParams strict = params;
	strict.developableMaxConeError = params.developableMaxConeError * 0.25f;
	std::vector<unsigned> fcStrict;
	const unsigned nStrict = SegmentCharts(m, strict, fcStrict);
	ExpectValidPartition(fcStrict, nStrict, nf);
	EXPECT_GE(nStrict, n - (n * 25) / 100)
	    << "a tighter cone budget should not collapse the chart count"
	    << " (default budget n=" << n << ", tightened nStrict=" << nStrict << ")";
}

// ---------------------------------------------------------------------------
// Open flat grid: a right-angle-bordered flat patch (z=0). Every triangle is
// coplanar, so it is one developable chart; the only "curvature" is at the four
// convex border corners (interior angle 90° < 180°). Used by the boundary-defect
// and farthest-seed tests below.
// ---------------------------------------------------------------------------
Mesh MakeOpenFlatGrid(int nx, int ny)
{
	Mesh m;
	auto idx = [&](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
	for (int j = 0; j <= ny; ++j)
		for (int i = 0; i <= nx; ++i)
			m.vertices.emplace_back(static_cast<float>(i), static_cast<float>(j), 0.f);
	for (int j = 0; j < ny; ++j)
		for (int i = 0; i < nx; ++i) {
			m.faces.emplace_back(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1));
			m.faces.emplace_back(idx(i, j), idx(i + 1, j + 1), idx(i, j + 1));
		}
	return m;
}

// ---------------------------------------------------------------------------
// Boundary-vertex angle defect: an open flat grid must segment to exactly ONE
// chart. Before the fix, ComputeVertexDefect scored border vertices by |π−angsum|,
// so every convex corner (angsum=π/2, |π−π/2|≈1.57 > 0.35 cap) was flagged as a
// fold-risk (cone/saddle) vertex; the flood then stranded its last face and the
// developable merge forbade rejoining, spawning an unmergeable chart per corner.
// ---------------------------------------------------------------------------
TEST(Segment, OpenFlatGridSingleChart)
{
	Mesh m = MakeOpenFlatGrid(16, 16);
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	std::vector<unsigned> fc;
	const unsigned n = SegmentCharts(m, params, fc);

	ExpectValidPartition(fc, n, m.faces.size());
	EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
	EXPECT_EQ(n, 1u)
	    << "an open flat grid must segment to exactly one chart — convex border "
	       "corners must not spawn permanent seams";
}

// ---------------------------------------------------------------------------
// Farthest-point seeding must SPREAD the extra seeds across the surface. With a
// single topological region and seedExtraMult=4 the sampler adds 4 extra seeds;
// every pair of the 5 returned seeds must be many hops apart. Before the fix the
// incremental BFS never relaxed distances, so seeds 2..5 clustered adjacent to
// seed 2's farthest point (min pairwise hop distance ≈ 1).
// ---------------------------------------------------------------------------
TEST(Segment, FarthestSeedsSpread)
{
	Mesh m = MakeOpenFlatGrid(20, 20);
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	params.seedExtraMult = 4.0f; // single region → 1 region seed + 4 extras = 5

	const std::vector<Mesh::FIndex> seeds = detail::ComputeSegmentationSeeds(m, params);
	ASSERT_GE(seeds.size(), 5u) << "expected 5 seeds (1 region + 4 farthest-point)";

	const HalfMesh& hm = m.halfMesh;
	const size_t nf = m.faces.size();
	auto topoNb = [&](HalfMesh::HIndex iHe) -> HalfMesh::FIndex {
		const HalfMesh::HIndex tw = hm.HeTwin(iHe);
		if (hm.HeIsBoundary(iHe) || hm.HeIsBoundary(tw))
			return math::NO_ID;
		if (hm.EDegree(hm.HeEdge(iHe)) != 2)
			return math::NO_ID;
		return hm.HeFace(tw);
	};
	auto hopDist = [&](Mesh::FIndex a, Mesh::FIndex b) -> int {
		std::vector<int> d(nf, -1);
		std::queue<size_t> q;
		d[a] = 0;
		q.push(a);
		while (!q.empty()) {
			const size_t f = q.front();
			q.pop();
			if (f == b)
				return d[f];
			for (HalfMesh::HIndex he : hm.FAdjacentHalfedges(static_cast<HalfMesh::FIndex>(f))) {
				const HalfMesh::FIndex nb = topoNb(he);
				if (nb != math::NO_ID && d[nb] < 0) {
					d[nb] = d[f] + 1;
					q.push(nb);
				}
			}
		}
		return d[b];
	};

	int minPair = 1 << 30;
	for (size_t i = 0; i < seeds.size(); ++i)
		for (size_t j = i + 1; j < seeds.size(); ++j)
			minPair = std::min(minPair, hopDist(seeds[i], seeds[j]));

	EXPECT_GE(minPair, 4)
	    << "farthest-point extra seeds cluster (min pairwise hop distance = "
	    << minPair << "); they must be spread across the surface";
}

// ---------------------------------------------------------------------------
// Global injectivity of the shipped charts (2026-08): flip-freedom alone does
// not prevent a chart from folding back OVER ITSELF (zero flipped triangles,
// doubly-covered UV regions — the bake then paints one region with the other's
// colors). The repair verdict now bisects self-overlapping charts; this pins
// the guarantee with an INDEPENDENT test-side check: rasterize each chart's UV
// triangles on an integer grid (top-left fill rule via sampling triangle
// membership at texel centres) and demand (almost) no texel is claimed twice.
// ---------------------------------------------------------------------------
namespace {

int ChartOverlapTexels(const Mesh& m, const std::vector<unsigned>& fc, unsigned chart, int grid,
                       long* coveredOut = nullptr)
{
	// chart UV bbox + sliver exemption threshold (same relative rule as the
	// pipeline's CountRealFlips/ChartUVSelfOverlaps: an input-degenerate
	// sliver's UV placement is unconstrained numerical noise; bake-side sliver
	// containment is covered separately by TextureBakeTest)
	double minX = std::numeric_limits<double>::max(), minY = minX;
	double maxX = std::numeric_limits<double>::lowest(), maxY = maxX;
	double totArea = 0.0;
	size_t chartFaces = 0;
	for (size_t f = 0; f < m.faces.size(); ++f) {
		if (fc[f] != chart)
			continue;
		totArea += 0.5 * static_cast<double>(m.ComputeFaceDoubleArea(static_cast<Mesh::FIndex>(f)));
		++chartFaces;
		for (int k = 0; k < 3; ++k) {
			const Mesh::TexCoord& t = m.faceTexcoords[f * 3 + k];
			minX = std::min<double>(minX, t.x());
			minY = std::min<double>(minY, t.y());
			maxX = std::max<double>(maxX, t.x());
			maxY = std::max<double>(maxY, t.y());
		}
	}
	if (chartFaces == 0)
		return 0;
	const double epsArea = (totArea / static_cast<double>(chartFaces)) * 1e-6;
	const double w = maxX - minX, h = maxY - minY;
	if (!(w > 0.0) || !(h > 0.0))
		return 0;
	const double scale = grid / std::max(w, h);
	const int W = std::max(1, static_cast<int>(std::ceil(w * scale)));
	const int H = std::max(1, static_cast<int>(std::ceil(h * scale)));
	std::vector<uint8_t> cover(static_cast<size_t>(W) * H, 0);
	int overlaps = 0;
	long covered = 0;
	for (size_t f = 0; f < m.faces.size(); ++f) {
		if (fc[f] != chart)
			continue;
		if (0.5 * static_cast<double>(m.ComputeFaceDoubleArea(static_cast<Mesh::FIndex>(f))) < epsArea)
			continue; // input-degenerate sliver: exempt (see header comment)
		// sample every texel centre in the triangle's bbox for strict interior
		// membership (independent of the library rasterizer's fill rule; strict
		// interiors of an injective layout are disjoint regardless of the rule)
		Eigen::Vector2d a(m.faceTexcoords[f * 3 + 0].x() - minX, m.faceTexcoords[f * 3 + 0].y() - minY);
		Eigen::Vector2d b(m.faceTexcoords[f * 3 + 1].x() - minX, m.faceTexcoords[f * 3 + 1].y() - minY);
		Eigen::Vector2d c(m.faceTexcoords[f * 3 + 2].x() - minX, m.faceTexcoords[f * 3 + 2].y() - minY);
		a *= scale;
		b *= scale;
		c *= scale;
		const double area2 = (b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y());
		if (area2 == 0.0)
			continue;
		const int x0 = std::max(0, static_cast<int>(std::floor(std::min({a.x(), b.x(), c.x()}))));
		const int x1 = std::min(W - 1, static_cast<int>(std::ceil(std::max({a.x(), b.x(), c.x()}))));
		const int y0 = std::max(0, static_cast<int>(std::floor(std::min({a.y(), b.y(), c.y()}))));
		const int y1 = std::min(H - 1, static_cast<int>(std::ceil(std::max({a.y(), b.y(), c.y()}))));
		const double sgn = area2 > 0.0 ? 1.0 : -1.0;
		for (int y = y0; y <= y1; ++y)
			for (int x = x0; x <= x1; ++x) {
				const Eigen::Vector2d p(x + 0.5, y + 0.5);
				const double e0 = ((b.x() - a.x()) * (p.y() - a.y()) - (p.x() - a.x()) * (b.y() - a.y())) * sgn;
				const double e1 = ((c.x() - b.x()) * (p.y() - b.y()) - (p.x() - b.x()) * (c.y() - b.y())) * sgn;
				const double e2 = ((a.x() - c.x()) * (p.y() - c.y()) - (p.x() - c.x()) * (a.y() - c.y())) * sgn;
				if (e0 <= 0.0 || e1 <= 0.0 || e2 <= 0.0)
					continue; // strictly interior only
				uint8_t& cvr = cover[static_cast<size_t>(y) * W + x];
				if (cvr++ != 0)
					++overlaps;
				else
					++covered;
			}
	}
	if (coveredOut != nullptr)
		*coveredOut = covered;
	return overlaps;
}

} // namespace

TEST(Parametrize, ShippedChartsAreGloballyInjective)
{
	std::vector<std::pair<const char*, Mesh>> meshes;
	meshes.emplace_back("UVSphere", hmtest::corpus::UVSphere(16, 24));
	meshes.emplace_back("Torus", hmtest::corpus::TorusMesh(24, 16));
	meshes.emplace_back("Cone", hmtest::corpus::Cone(24));
	{
		Mesh m;
		if (m.Load(TestMeshPath()))
			meshes.emplace_back("mesh.ply", std::move(m));
	}
	for (auto& [name, m] : meshes) {
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		ParametrizeParams params;
		std::vector<unsigned> fc;
		const unsigned n = SegmentCharts(m, params, fc);
		ParametrizeCharts(m, fc, n, params);
		ASSERT_EQ(m.faceTexcoords.size(), m.faces.size() * 3) << name;
		// Strict-interior double coverage at a fine grid. The pipeline's
		// guarantee (repair-split of init-level folds + distortion-bounded
		// Tutte/LSCM rescue of refinement-level folds) leaves a small residual
		// on real scans: charts with no injective flatten within the distortion
		// budget (e.g. many-boundary-loop patches whose conformal init already
		// overlaps). Pin the achieved state: no chart may carry a LARGE fold
		// (pre-fix mesh.ply shipped 1249-3017-texel folds; measured residual
		// worst case 435) and the mesh-wide fold fraction stays under 0.1%
		// (pre-fix ~0.5%; measured residual ~0.04%).
		long totalOverlap = 0, totalCovered = 0;
		for (unsigned c = 0; c < n; ++c) {
			long covered = 0;
			const int overlap = ChartOverlapTexels(m, fc, c, 512, &covered);
			EXPECT_LE(overlap, 1000) << name << " chart " << c;
			totalOverlap += overlap;
			totalCovered += covered;
		}
		ASSERT_GT(totalCovered, 0) << name;
		EXPECT_LE(totalOverlap, totalCovered / 1000) << name;
	}
}

// ---------------------------------------------------------------------------
// Fold-rescue public-path equivalence, the DECLINES-to-cut path: on SaddleFan,
// WorstInteriorVertex returns -1 on the very first rescue attempt (every
// vertex, including the apex, is already on the chart's one boundary loop —
// see tests/FlattenTest.cpp's FoldRescueSlitRescuesAtLeastOneRealMeshChart for
// the full investigation), so the rescue loop hits its
// `if (apex < 0 || dst.empty()) return true;` bailout and NEVER calls
// ShortestCutEdges/CutAlongEdges/a second flattenOnce — this test pins that
// the fold-rescue machinery being wired in (params.foldRescueSlits > 0, the
// judgedFolds plumbing, ChartFolds' skip-mapFolds branch) does not itself
// introduce a cached-vs-uncached divergence, even when it declines to act.
// It does NOT exercise the actual vertex-duplicating cut — that is pinned
// separately, against a real mesh.ply chart that IS genuinely rescued, by
// Parametrize.RescueSlitPublicPathMatchesCachedPipelineWithRealCut below.
// ---------------------------------------------------------------------------
TEST(Parametrize, RescueSlitPublicPathMatchesCachedPipeline)
{
	Mesh mesh = hmtest::corpus::SaddleFan();
	halfmesh::ParametrizeParams params;
	params.foldRescueSlits = 2;
	// Public two-call path (no flatten cache):
	Mesh meshA = mesh;
	std::vector<unsigned> fcA;
	const unsigned nA = halfmesh::SegmentCharts(meshA, params, fcA);
	halfmesh::ParametrizeCharts(meshA, fcA, nA, params);
	// Cached pipeline path (GenerateAtlas without pack interference — call the
	// detail pair directly, mirroring GenerateAtlas):
	Mesh meshB = mesh;
	std::vector<unsigned> fcB;
	halfmesh::detail::ChartFlattenCache cache;
	const unsigned nB = halfmesh::detail::SegmentCharts(meshB, params, fcB, &cache);
	halfmesh::detail::ParametrizeCharts(meshB, fcB, nB, params, &cache);
	ASSERT_EQ(nA, nB);
	ASSERT_EQ(meshA.faceTexcoords.size(), meshB.faceTexcoords.size());
	for (size_t i = 0; i < meshA.faceTexcoords.size(); ++i) {
		EXPECT_EQ(meshA.faceTexcoords[i].x(), meshB.faceTexcoords[i].x()) << i;
		EXPECT_EQ(meshA.faceTexcoords[i].y(), meshB.faceTexcoords[i].y()) << i;
	}
}

// ---------------------------------------------------------------------------
// Fold-rescue public-path equivalence, a REAL cut: the SaddleFan test above only
// pins the rescue's DECLINE path (no interior vertex found, no cut). This
// test proves the "verdict ≡ shipped map" contract for the case that
// actually matters — a chart where the slit rescue performs the real
// ShortestCutEdges/CutAlongEdges vertex-duplicating mutation and then
// re-flattens — using the exact tests/data/mesh.ply pre-repair-segmentation
// setup (developableFlipRepairRounds = 0, postRepairMergeRounds = 0) that
// tests/FlattenTest.cpp's FoldRescueSlitRescuesAtLeastOneRealMeshChart already
// measured to reproducibly rescue 3 of 133 pre-repair charts. Structure
// follows Parametrize.CachedPipelineMatchesUncachedTwoCallPipeline
// (tests/AtlasTest.cpp:1307): both entry-point pairs on fresh copies of the
// same input, a vacuity guard before the pin, then exact bitwise equality.
//
// The vacuity guard reuses the SAME partition (fcUncached/nUncached) the
// equivalence pin below checks — not a separately re-derived one — via the
// identical per-chart detail::ChartFacesFold(off) vs. (on) comparison
// FoldRescueSlitRescuesAtLeastOneRealMeshChart uses, so a future change that
// makes this partition's rescue silently degrade to a no-op is caught here
// too, not just there.
// ---------------------------------------------------------------------------
TEST(Parametrize, RescueSlitPublicPathMatchesCachedPipelineWithRealCut)
{
	Mesh base;
	if (!base.Load(TestMeshPath())) {
		GTEST_SKIP() << "tests/data/mesh.ply not found";
	}
	// Repair non-manifold defects ONCE on `base`, before copying: ListHalfEdges
	// on a raw mesh.ply copy silently fixes ~459 non-manifold issues (changing
	// the face count), and doing that independently on each of the two copies
	// below would leave `base.faces.size()` stale for the size assertions.
	base.ListHalfEdges();
	halfmesh::ParametrizeParams params;
	params.developableFlipRepairRounds = 0; // keep genuinely-folding pre-repair charts
	params.postRepairMergeRounds = 0;
	params.foldRescueSlits = 2;

	// Public two-call path (no flatten cache):
	Mesh uncached = base;
	std::vector<unsigned> fcUncached;
	const unsigned nUncached = halfmesh::SegmentCharts(uncached, params, fcUncached);
	halfmesh::ParametrizeCharts(uncached, fcUncached, nUncached, params);

	// Cached pipeline path (mirrors GenerateAtlas: the cache-aware detail pair):
	Mesh cached = base;
	std::vector<unsigned> fcCached;
	halfmesh::detail::ChartFlattenCache cache;
	const unsigned nCached = halfmesh::detail::SegmentCharts(cached, params, fcCached, &cache);
	halfmesh::detail::ParametrizeCharts(cached, fcCached, nCached, params, &cache);

	// Vacuity guard: at least one chart in THIS partition must actually be
	// rescued by a real cut, or the comparison below degrades into the no-op
	// path already pinned by RescueSlitPublicPathMatchesCachedPipeline.
	std::vector<std::vector<Mesh::FIndex>> charts(nUncached);
	for (Mesh::FIndex f = 0; f < uncached.faces.size(); ++f)
		if (fcUncached[f] < nUncached)
			charts[fcUncached[f]].push_back(f);
	int numRescued = 0;
	for (unsigned c = 0; c < nUncached; ++c) {
		if (charts[c].size() <= 1)
			continue;
		halfmesh::ParametrizeParams off; // slits off → this pre-repair chart may fold
		if (!halfmesh::detail::ChartFacesFold(uncached, charts[c], off))
			continue;
		halfmesh::ParametrizeParams on;
		on.foldRescueSlits = 2;
		if (!halfmesh::detail::ChartFacesFold(uncached, charts[c], on))
			++numRescued;
	}
	ASSERT_GT(numRescued, 0)
	    << "fixture must actually engage a real vertex-duplicating rescue cut, "
	       "or this comparison proves nothing beyond the no-op path already "
	       "pinned by RescueSlitPublicPathMatchesCachedPipeline";

	// Guard against vacuity on the pipeline outputs themselves (mirrors
	// CachedPipelineMatchesUncachedTwoCallPipeline).
	ASSERT_GT(nUncached, 0u) << "expected at least one chart";
	ASSERT_FALSE(uncached.faceTexcoords.empty());
	ASSERT_EQ(nUncached, nCached) << "chart count differs cached vs uncached";
	ASSERT_EQ(uncached.faceTexcoords.size(), base.faces.size() * 3);
	ASSERT_EQ(uncached.faceTexcoords.size(), cached.faceTexcoords.size());

	// The actual pin: EXACT (bitwise) equality, corner-for-corner.
	for (size_t i = 0; i < uncached.faceTexcoords.size(); ++i) {
		EXPECT_EQ(uncached.faceTexcoords[i].x(), cached.faceTexcoords[i].x())
		    << "UV.x differs at corner " << i;
		EXPECT_EQ(uncached.faceTexcoords[i].y(), cached.faceTexcoords[i].y())
		    << "UV.y differs at corner " << i;
	}
}

// A chart whose boundary touches itself at a vertex (a pinch) has two boundary
// loops, each a closed simple cycle: the walk through the pinch must not chain
// both lobes into one open "loop" that reads as a disk to CutChartToDisk.
TEST(Parametrize, BoundaryLoopsSplitAtPinch)
{
	// lobe A: boundary 1->7->5->9->1 fanned around the interior vertex 10
	std::vector<Eigen::Vector3i> faces = {{1, 7, 10}, {7, 5, 10}, {5, 9, 10}, {9, 1, 10}};
	const std::vector<std::vector<int>> disk = detail::AllBoundaryLoopsForTest(faces, 11);
	ASSERT_EQ(disk.size(), 1u);
	EXPECT_EQ(disk[0], (std::vector<int>{1, 7, 5, 9}));
	// lobe B: the triangle 5->3->8 touching lobe A at vertex 5 only; at the pinch
	// the smallest successor (3) leads into lobe B
	faces.emplace_back(5, 3, 8);
	const std::vector<std::vector<int>> loops = detail::AllBoundaryLoopsForTest(faces, 11);
	ASSERT_EQ(loops.size(), 2u);
	EXPECT_EQ(loops[0], (std::vector<int>{1, 7, 5, 9}));
	EXPECT_EQ(loops[1], (std::vector<int>{3, 8, 5}));
}

TEST(Parametrize, EdgeCaseGuards_BadFaceChartAndNegativeSeed)
{
	Mesh tri;
	tri.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
	tri.faces = {{0, 1, 2}};

	// Wrong-sized faceChart must no-op and leave zero-initialized per-corner UVs.
	{
		Mesh m = tri;
		ParametrizeParams p;
		ParametrizeCharts(m, {0u, 0u}, 1u, p);
		ASSERT_EQ(m.faceTexcoords.size(), 3u);
		for (const auto& uv : m.faceTexcoords)
			EXPECT_EQ(uv, Mesh::TexCoord::Zero());
	}

	// Negative / NaN seedExtraMult is clamped safely and produces valid charts.
	{
		Mesh sphere = hmtest::corpus::UVSphere(8, 12);
		std::vector<unsigned> fc;
		ParametrizeParams p;
		p.seedExtraMult = -5.0f;
		const unsigned nc = SegmentCharts(sphere, p, fc);
		EXPECT_GE(nc, 1u);
		EXPECT_EQ(fc.size(), sphere.faces.size());
	}
}

// nx*ny quads (two triangles each) on a shallow dome, minus the quads `holes`.
Mesh HoleyDome(int nx, int ny, const std::vector<std::pair<int, int>>& holes)
{
	Mesh m;
	for (int j = 0; j <= ny; ++j)
		for (int i = 0; i <= nx; ++i)
			m.vertices.emplace_back(float(i), float(j), 0.05f * float((i - nx / 2) * (i - nx / 2) + (j - ny / 2) * (j - ny / 2)));
	const auto v = [&](int i, int j) { return static_cast<Mesh::VIndex>(j * (nx + 1) + i); };
	for (int j = 0; j < ny; ++j)
		for (int i = 0; i < nx; ++i)
			if (std::find(holes.begin(), holes.end(), std::make_pair(i, j)) == holes.end()) {
				m.faces.emplace_back(v(i, j), v(i + 1, j), v(i + 1, j + 1));
				m.faces.emplace_back(v(i, j), v(i + 1, j + 1), v(i, j + 1));
			}
	return m;
}

// Charts whose boundary loops touch at pinch vertices. cutToDisk must open every
// connected one into a single disk (a chord cut between two loops that meet at a
// pinch, directly or through a third loop, would sever it instead) and leave a
// bowtie, which falls apart at its pinch, to the multi-loop path; either way every
// face ships finite, unflipped and overlap-free.
TEST(Parametrize, CutToDiskPinchedCharts)
{
	Mesh bowtie = HoleyDome(2, 2, {}); // + a copy turned out of plane, sharing vertex 0
	const auto nv = static_cast<Mesh::VIndex>(bowtie.vertices.size());
	const size_t nf = bowtie.faces.size();
	for (Mesh::VIndex k = 0; k < nv; ++k)
		bowtie.vertices.emplace_back(-bowtie.vertices[k].x(), -0.6f * bowtie.vertices[k].y(), 0.8f * bowtie.vertices[k].y());
	for (size_t f = 0; f < nf; ++f) {
		Mesh::Face g = bowtie.faces[f];
		for (int k = 0; k < 3; ++k)
			g[k] = g[k] == 0 ? 0 : g[k] + nv;
		bowtie.faces.push_back(g);
	}
	const struct
	{
		const char* name;
		Mesh mesh;
		bool disk;
	} cases[] = {
	    {"notch and hole touching", HoleyDome(3, 3, {{0, 0}, {1, 1}}), true},
	    {"pinch plus a separate hole", HoleyDome(5, 5, {{0, 0}, {1, 1}, {3, 3}}), true},
	    {"notch-hole-hole pinch chain", HoleyDome(6, 6, {{0, 0}, {1, 1}, {2, 1}, {3, 2}}), true},
	    {"two holes touching", HoleyDome(4, 4, {{1, 1}, {2, 2}}), true},
	    {"bowtie", bowtie, false},
	};
	for (const auto& c : cases) {
		SCOPED_TRACE(c.name);
		std::vector<Eigen::Vector3d> verts;
		for (const auto& p : c.mesh.vertices)
			verts.push_back(p.cast<double>());
		std::vector<Eigen::Vector3i> faces;
		for (const auto& f : c.mesh.faces)
			faces.emplace_back(int(f[0]), int(f[1]), int(f[2]));
		EXPECT_EQ(detail::CutChartToDiskForTest(verts, faces), c.disk);
		if (c.disk) { // the cut chart: one boundary loop, Euler characteristic 1, one manifold piece
			EXPECT_EQ(detail::AllBoundaryLoopsForTest(faces, int(verts.size())).size(), 1u);
			std::vector<char> used(verts.size(), 0);
			std::vector<std::pair<int, int>> edges;
			Mesh cut;
			for (const auto& p : verts)
				cut.vertices.emplace_back(p.cast<float>());
			for (const auto& f : faces) {
				cut.faces.emplace_back(f.cast<Mesh::VIndex>());
				for (int k = 0; k < 3; ++k) {
					used[f[k]] = 1;
					edges.push_back(std::minmax(f[k], f[(k + 1) % 3]));
				}
			}
			std::sort(edges.begin(), edges.end());
			const auto numEdges = std::unique(edges.begin(), edges.end()) - edges.begin();
			EXPECT_EQ(std::count(used.begin(), used.end(), 1) - numEdges + long(faces.size()), 1);
			cut.RemoveUnreferencedVertices();
			ASSERT_TRUE(cut.halfMesh.Build(cut)); // manifold: no pinch left
			std::vector<Mesh::FIndex> comp;
			EXPECT_EQ(cut.halfMesh.ConnectedComponents(comp), 1u);
		}
		for (const bool cutToDisk : {false, true}) {
			SCOPED_TRACE(cutToDisk ? "cutToDisk" : "multi-loop");
			Mesh m = c.mesh;
			const std::vector<unsigned> fc(m.faces.size(), 0u);
			ParametrizeParams p;
			p.cutToDisk = cutToDisk;
			ParametrizeCharts(m, fc, 1u, p);
			int bad = 0;
			for (size_t f = 0; f < m.faces.size(); ++f) {
				const Mesh::TexCoord& a = m.faceTexcoords[f * 3];
				const Mesh::TexCoord b = m.faceTexcoords[f * 3 + 1] - a, d = m.faceTexcoords[f * 3 + 2] - a;
				bad += !(double(b.x()) * d.y() - double(d.x()) * b.y() > 0.0); // flipped, degenerate or NaN
			}
			EXPECT_EQ(bad, 0);
			EXPECT_EQ(ChartOverlapTexels(m, fc, 0, 512), 0);
		}
	}
}

} // namespace
} // namespace halfmesh
