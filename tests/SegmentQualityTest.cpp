/*
* SegmentQualityTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include <gtest/gtest.h>

#include <halfmesh/AtlasCharting.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Parametrize.h>

#include "Corpus.h"
#include "Metrics.h"

#include <cstdio>
#include <vector>

using halfmesh::Mesh;

namespace {

// A mesh may exceed its baseline seam, or fall short of its baseline coverage, by this
// much: other compilers and flags break near-ties differently.
constexpr double SEAM_RATCHET_REL = 1.15;
// on the torus such a tie changes the number of charts
constexpr double TORUS_SEAM_RATCHET_REL = 1.50;
constexpr double COVERAGE_RATCHET_ABS = 0.05;
// catches a collapse of the packing only
constexpr double OCCUPANCY_FLOOR = 0.24;

struct NamedMesh
{
	const char* name;
	Mesh mesh;
	double seamBaseline;
	double coverageBaseline; // AtlasResult::coverage
	double seamHeadroomRel;
};

// The baselines are for the default parameters: update them from the [segment-quality]
// lines, only together with a change of the algorithm.
std::vector<NamedMesh> QualityCorpus()
{
	std::vector<NamedMesh> v;
	v.push_back({"OpenCylinder", hmtest::corpus::OpenCylinder(24, 8), 14.530515, 0.633, SEAM_RATCHET_REL});
	v.push_back({"Cone", hmtest::corpus::Cone(24), 9.093684, 0.552, SEAM_RATCHET_REL});
	v.push_back({"UVSphere", hmtest::corpus::UVSphere(16, 24), 8.333542, 0.503, SEAM_RATCHET_REL});
	v.push_back({"Torus", hmtest::corpus::TorusMesh(24, 16), 21.917217, 0.455, TORUS_SEAM_RATCHET_REL});
	v.push_back({"GridPlane", hmtest::corpus::GridPlane(8), 32.000000, 0.986, SEAM_RATCHET_REL});
	return v;
}

struct QualityRow
{
	unsigned charts = 0;
	double seam = 0.0; // 3-D length, borders included
	double compactMean = 0.0; // mean per-chart perimeter^2/(4*pi*area)
	double occupancy = 0.0; // packed page fill from GenerateAtlas
	double coverage = 0.0; // triangle coverage from GenerateAtlas
	unsigned pages = 0;
};

// Segmentation and whole atlas, each on a fresh copy.
QualityRow Measure(const char* name, const Mesh& input,
                   const halfmesh::ParametrizeParams& pp)
{
	QualityRow row;
	{
		Mesh m = input;
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		std::vector<unsigned> fc;
		row.charts = halfmesh::SegmentCharts(m, pp, fc);
		EXPECT_TRUE(hmtest::metrics::ComputeChartCoverage(m, fc, row.charts));
		row.seam = hmtest::metrics::ComputeBoundaryCutLength(m, fc);
		const std::vector<double> comp =
		    hmtest::metrics::ComputeChartCompactness(m, fc, row.charts);
		for (const double c : comp)
			row.compactMean += c;
		if (!comp.empty())
			row.compactMean /= static_cast<double>(comp.size());
	}
	{
		Mesh m = input;
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		const halfmesh::AtlasResult atlas = halfmesh::GenerateAtlas(m, pp);
		row.occupancy = static_cast<double>(atlas.occupancy);
		row.coverage = static_cast<double>(atlas.coverage);
		row.pages = atlas.numPages;
	}
	std::printf("[segment-quality] mesh=%s charts=%u seam=%.6f compact=%.3f "
	            "occupancy=%.3f coverage=%.3f pages=%u\n",
	            name, row.charts, row.seam, row.compactMean, row.occupancy,
	            row.coverage, row.pages);
	return row;
}

} // namespace

TEST(SegmentQuality, CorpusTableAndFloors)
{
	const halfmesh::ParametrizeParams pp;
	for (const NamedMesh& nm : QualityCorpus()) {
		SCOPED_TRACE(nm.name);
		const QualityRow r = Measure(nm.name, nm.mesh, pp);
		EXPECT_GE(r.charts, 1u);
		EXPECT_GT(r.seam, 0.0); // open borders count
		EXPECT_GT(r.occupancy, OCCUPANCY_FLOOR);
		EXPECT_LE(r.occupancy, 1.0);
		EXPECT_GE(r.pages, 1u);
		EXPECT_LT(r.seam, nm.seamBaseline * nm.seamHeadroomRel);
		EXPECT_GT(r.coverage, nm.coverageBaseline - COVERAGE_RATCHET_ABS);
	}
}

TEST(SegmentQuality, SegmentDeterministicRunTwice)
{
	for (const NamedMesh& nm : QualityCorpus()) {
		for (const float beta : {0.0f, 0.7f}) {
			SCOPED_TRACE(testing::Message() << nm.name << " beta=" << beta);
			Mesh a = nm.mesh;
			Mesh b = nm.mesh;
			a.ListHalfEdges();
			a.ComputeFaceNormals();
			b.ListHalfEdges();
			b.ComputeFaceNormals();
			halfmesh::ParametrizeParams pp;
			pp.developableDistanceExponent = beta;
			std::vector<unsigned> fa, fb;
			const unsigned na = halfmesh::SegmentCharts(a, pp, fa);
			const unsigned nb = halfmesh::SegmentCharts(b, pp, fb);
			EXPECT_EQ(na, nb);
			EXPECT_EQ(fa, fb);
		}
	}
}
