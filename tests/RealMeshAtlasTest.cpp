/*
* RealMeshAtlasTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The UV pipeline on a real scan (tests/data/mesh.ply), from the segmentation to the
// packed atlas. A segmentation of it takes most of the time of these tests, so what
// can be checked on one is checked on one.

#include <halfmesh/AtlasCharting.h>
#include <halfmesh/AtlasPacking.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Parametrize.h>

#include "ChartFlattenCache.h"
#include "Metrics.h"
#include "PartitionChecks.h"
#include "UvChecks.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace halfmesh {
namespace {

using namespace hmtest::checks;
using namespace hmtest::metrics;

struct Charts
{
	std::vector<unsigned> ofFace;
	unsigned count = 0;
	detail::ChartFlattenCache cache;
	detail::AtlasSegmentStats stats;
};

Mesh LoadScan()
{
	Mesh mesh;
	EXPECT_TRUE(mesh.Load((std::filesystem::path(__FILE__).parent_path() / "data" / "mesh.ply").string()));
	mesh.ListHalfEdges();
	mesh.ComputeFaceNormals();
	return mesh;
}

void Segment(Mesh& mesh, const ParametrizeParams& params, Charts& charts)
{
	charts.count = detail::SegmentCharts(mesh, params, charts.ofFace, &charts.cache, &charts.stats);
	ExpectValidPartition(charts.ofFace, charts.count, mesh.faces.size());
	EXPECT_TRUE(AllChartsConnectedTopo(mesh, charts.ofFace, charts.count));
	EXPECT_EQ(charts.stats.finalCharts, charts.count);
	EXPECT_GT(charts.stats.repairSplits, 0u);
}

// Flattens with what the segmentation kept and without: the same map, bit for bit.
void Flatten(Mesh& mesh, const ParametrizeParams& params, Charts& charts)
{
	Mesh uncached = mesh;
	ParametrizeCharts(uncached, charts.ofFace, charts.count, params);
	detail::ParametrizeCharts(mesh, charts.ofFace, charts.count, params, &charts.cache);
	ASSERT_EQ(mesh.faceTexcoords.size(), 3 * mesh.faces.size());
	EXPECT_TRUE(mesh.faceTexcoords == uncached.faceTexcoords);
	EXPECT_EQ(CountFolds(mesh, charts.ofFace, charts.count), 0);
}

// A merge raises the cost of every pair its chart is in and pushes them again, and
// drops the old entries: queued again instead, they grow with the square of the merges.
// A merged pair the repair split right back is never merged again.
void ExpectMergesBounded(const detail::AtlasSegmentStats& stats)
{
	EXPECT_GE(stats.repairedCharts, stats.mergedCharts);
	EXPECT_EQ(stats.initialMerge.merges, stats.lloydCharts - stats.mergedCharts);
	EXPECT_LE(stats.initialMerge.heapPops, stats.initialMerge.pairsPushed);
	EXPECT_GE(stats.rounds.size(), 1u);
	std::set<std::pair<Mesh::FIndex, Mesh::FIndex>> refolded;
	for (const auto& round : stats.rounds) {
		EXPECT_GE(round.merges, round.dirtyCharts ? 1u : 0u);
		EXPECT_LE(round.resplitCharts, round.dirtyCharts);
		EXPECT_LE(round.heapPops, round.pairsPushed);
		for (const auto& pair : round.refoldedPairs) {
			EXPECT_LT(pair.first, pair.second);
			EXPECT_TRUE(refolded.insert(pair).second) << "merged again after folding";
		}
	}
}

TEST(RealMeshAtlas, EveryStageKeepsItsContract)
{
	Mesh mesh = LoadScan();
	const ParametrizeParams params;
	Charts charts;
	Segment(mesh, params, charts);
	EXPECT_GT(charts.count, 1u);
	EXPECT_LT(charts.count, mesh.faces.size() / 4);
	ExpectMergesBounded(charts.stats);

	Flatten(mesh, params, charts);
	const UVMetrics uv = ComputeUVMetrics(mesh);
	EXPECT_TRUE(uv.allFinite);
	EXPECT_LT(uv.symDirichlet, 50.0);

	// a few charts have no map without an overlap within the distortion allowed
	long overlap = 0, covered = 0;
	for (const auto& faces : FacesOfCharts(charts.ofFace, charts.count)) {
		long texels = 0;
		const int twice = ChartOverlapTexels(mesh, faces, 512, &texels);
		EXPECT_LE(twice, 1000) << "chart of face " << faces.front();
		overlap += twice;
		covered += texels;
	}
	EXPECT_LE(overlap, covered / 1000);

	AtlasParams pack;
	pack.resolution = 1024;
	pack.fitToResolution = true;
	EXPECT_GT(NormalizeChartDensity(mesh, charts.ofFace, charts.count, pack), 0.f);
	std::vector<double> density = ComputeChartTexelDensity(mesh, charts.ofFace, charts.count);
	density.erase(std::remove(density.begin(), density.end(), 0.0), density.end()); // charts without area
	ASSERT_FALSE(density.empty());
	const double mean = std::accumulate(density.begin(), density.end(), 0.0) / static_cast<double>(density.size());
	double variance = 0;
	for (const double d : density)
		variance += (d - mean) * (d - mean) / static_cast<double>(density.size());
	EXPECT_LT(std::sqrt(variance), 0.01 * mean);

	float coverage[2];
	for (const bool footprints : {false, true}) {
		SCOPED_TRACE(footprints ? "footprints" : "rects");
		Mesh packed = mesh;
		pack.packFootprints = footprints;
		const AtlasResult atlas = PackAtlas(packed, charts.ofFace, charts.count, pack);
		EXPECT_EQ(atlas.numPages, 1u);
		EXPECT_EQ(atlas.faceChart, charts.ofFace);
		EXPECT_EQ(atlas.chartPage.size(), charts.count);
		for (const Mesh::TexCoord& t : packed.faceTexcoords)
			ASSERT_TRUE(t.minCoeff() >= -1e-3f && t.maxCoeff() <= 1.001f);
		EXPECT_GT(atlas.occupancy, 0.2f);
		EXPECT_LE(atlas.occupancy, 1.f);
		EXPECT_LE(atlas.coverage, atlas.occupancy + 1e-3f);
		EXPECT_NEAR(atlas.coverage, ComputeUVMetrics(packed).atlasOccupancy, 1e-4);
		EXPECT_EQ(CountChartTexelConflicts(packed, atlas), 0u);
		if (footprints)
			EXPECT_EQ(CountGutterViolations(packed, atlas, static_cast<int>(pack.padding)), 0u);
		coverage[footprints] = atlas.coverage;
	}
	EXPECT_GT(coverage[1], 1.3f * coverage[0]);
}

// What an option does to the number of charts is not monotone: the repair and the
// merges after it run to a fixed point that a changed predicate moves either way. So
// these bounds catch a collapse, and leave room for other compilers and flags.
TEST(RealMeshAtlas, OptionsKeepTheContractsAndTheChartCount)
{
	Mesh mesh = LoadScan();
	Charts base;
	Segment(mesh, {}, base);
	const double seam = ComputeBoundaryCutLength(mesh, base.ofFace);
	{
		SCOPED_TRACE("distance term");
		ParametrizeParams params;
		params.developableDistanceExponent = 0.7f;
		Charts charts;
		Segment(mesh, params, charts);
		EXPECT_LE(charts.count, base.count + base.count / 10);
		EXPECT_LT(ComputeBoundaryCutLength(mesh, charts.ofFace), 1.06 * seam);
	}
	{
		SCOPED_TRACE("a quarter of the cone budget");
		ParametrizeParams params;
		params.developableMaxConeError *= 0.25f;
		Charts charts;
		Segment(mesh, params, charts);
		EXPECT_GE(charts.count, base.count - base.count / 4);
	}
	SCOPED_TRACE("carve and slits");
	ParametrizeParams params;
	params.repairCarveRings = 2;
	params.foldRescueSlits = 2;
	Charts charts;
	Segment(mesh, params, charts);
	EXPECT_LE(charts.count, base.count + base.count / 10);
	// a chart that ships because of its slit, whose cut has to reach the shipped map
	ParametrizeParams whole = params;
	whole.foldRescueSlits = 0;
	const auto faces = FacesOfCharts(charts.ofFace, charts.count);
	EXPECT_TRUE(std::any_of(faces.begin(), faces.end(), [&](const auto& chart) { return detail::ChartFacesFold(mesh, chart, whole) && !detail::ChartFacesFold(mesh, chart, params); }));
	Flatten(mesh, params, charts);
}

} // namespace
} // namespace halfmesh
