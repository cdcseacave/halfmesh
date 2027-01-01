/*
* ParametrizeTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/Parametrize.h>
#include <halfmesh/AtlasCharting.h>

#include <gtest/gtest.h>

#include "Corpus.h"
#include "PartitionChecks.h"
#include "UvChecks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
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

using hmtest::checks::AllChartsConnectedTopo;
using hmtest::checks::ChartOverlapTexels;
using hmtest::checks::CountFolds;
using hmtest::checks::ExpectValidPartition;
using hmtest::checks::FacesOfCharts;

// 8 vertices, 2 triangles per side, outward winding.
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

// nx*ny unit quads in the z=0 plane.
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

// The same grid as a smooth height field.
Mesh MakeWavyGrid(int nx, int ny)
{
	Mesh m = MakeOpenFlatGrid(nx, ny);
	for (auto& v : m.vertices)
		v.z() = std::sin(v.x() * 0.6f) * std::cos(v.y() * 0.6f);
	return m;
}

// Every segmentation is a partition into connected charts that flatten without folds.
TEST(Parametrize, SegmentedChartsAreConnectedAndFlipFree)
{
	ParametrizeParams defaults, distance, carve, slits, both;
	distance.developableDistanceExponent = 0.7f;
	carve.repairCarveRings = both.repairCarveRings = 2;
	slits.foldRescueSlits = both.foldRescueSlits = 2;
	const Mesh wavy = MakeWavyGrid(10, 10);
	constexpr unsigned ANY = std::numeric_limits<unsigned>::max();
	const struct
	{
		const char* name;
		Mesh mesh;
		ParametrizeParams params;
		unsigned maxCharts;
	} cases[] = {
	    // 90 degree folds are developable: a cube needs no more than a chart per side
	    {"cube", MakeCube(), defaults, 6},
	    {"wavy grid", wavy, defaults, ANY},
	    {"distance term", wavy, distance, ANY},
	    // opt-in split options on a surface that never needs them
	    {"carve", wavy, carve, ANY},
	    {"slits", wavy, slits, ANY},
	    {"carve and slits", wavy, both, ANY},
	    // the convex corners of the border must not become seams
	    {"open flat grid", MakeOpenFlatGrid(16, 16), defaults, 1},
	};
	for (const auto& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh m = c.mesh;
		m.ListHalfEdges();
		m.ComputeFaceNormals();

		std::vector<unsigned> fc;
		const unsigned n = SegmentCharts(m, c.params, fc);
		ExpectValidPartition(fc, n, m.faces.size());
		EXPECT_TRUE(AllChartsConnectedTopo(m, fc, n));
		EXPECT_LE(n, c.maxCharts);
		ParametrizeCharts(m, fc, n, c.params);
		EXPECT_EQ(CountFolds(m, fc, n), 0);
	}
}

// The extra seeds of a region are spread over it, not clustered.
TEST(Segment, FarthestSeedsSpread)
{
	Mesh m = MakeOpenFlatGrid(20, 20);
	m.ListHalfEdges();
	m.ComputeFaceNormals();

	ParametrizeParams params;
	params.seedExtraMult = 4.0f; // 1 region seed + 4 extras

	const std::vector<Mesh::FIndex> seeds = detail::ComputeSegmentationSeeds(m, params);
	ASSERT_GE(seeds.size(), 5u);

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

	EXPECT_GE(minPair, 4);
}

// A chart without a flipped face can still fold back over itself, and two parts of
// the surface then share their texels.
TEST(Parametrize, ShippedChartsAreGloballyInjective)
{
	for (Mesh m : {hmtest::corpus::UVSphere(16, 24), hmtest::corpus::TorusMesh(24, 16), hmtest::corpus::Cone(24)}) {
		ParametrizeParams params;
		std::vector<unsigned> fc;
		const unsigned n = SegmentCharts(m, params, fc);
		ParametrizeCharts(m, fc, n, params);
		for (const auto& faces : FacesOfCharts(fc, n))
			EXPECT_EQ(ChartOverlapTexels(m, faces, 512), 0);
	}
}

// Two boundary loops touching at a vertex stay two closed loops: chained into one,
// the chart would read as a disk.
TEST(Parametrize, BoundaryLoopsSplitAtPinch)
{
	// lobe A: boundary 1->7->5->9->1 fanned around the interior vertex 10
	std::vector<Eigen::Vector3i> faces = {{1, 7, 10}, {7, 5, 10}, {5, 9, 10}, {9, 1, 10}};
	const std::vector<std::vector<int>> disk = detail::AllBoundaryLoopsForTest(faces, 11);
	ASSERT_EQ(disk.size(), 1u);
	EXPECT_EQ(disk[0], (std::vector<int>{1, 7, 5, 9}));
	// lobe B: a triangle touching lobe A at vertex 5 only; the smallest successor
	// of the pinch leads into it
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

	// a wrong-sized faceChart leaves the UVs zero
	{
		Mesh m = tri;
		ParametrizeParams p;
		ParametrizeCharts(m, {0u, 0u}, 1u, p);
		ASSERT_EQ(m.faceTexcoords.size(), 3u);
		for (const auto& uv : m.faceTexcoords)
			EXPECT_EQ(uv, Mesh::TexCoord::Zero());
	}

	// a negative seedExtraMult is clamped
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

// Charts whose boundary loops touch at pinches: cutToDisk opens each connected one into
// a single disk, without severing it, and leaves a bowtie to the multi-loop path.
TEST(Parametrize, CutToDiskPinchedCharts)
{
	Mesh bowtie = HoleyDome(2, 2, {}); // plus a turned copy sharing vertex 0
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
			EXPECT_EQ(ChartOverlapTexels(m, FacesOfCharts(fc, 1u).front(), 512), 0);
		}
	}
}

} // namespace
} // namespace halfmesh
