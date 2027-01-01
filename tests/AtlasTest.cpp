/*
* AtlasTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The atlas stages on meshes made by hand: chart density, packing, the rectangle and
// footprint packers, and what the segmentation does on small meshes.

#include <halfmesh/AtlasCharting.h>
#include <halfmesh/AtlasPacking.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Parametrize.h>
#include <halfmesh/RectPacking.h>

#include "ChartFlattenCache.h"
#include "Corpus.h"
#include "Metrics.h"
#include "UvChecks.h"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace halfmesh {
namespace detail {
// test seam in src/AtlasCharting.cpp
bool CarveFailureRegionForTest(Mesh& mesh, const std::vector<Mesh::FIndex>& faces,
                               const std::vector<Mesh::FIndex>& badFaces, unsigned rings,
                               std::vector<Mesh::FIndex>& A, std::vector<Mesh::FIndex>& B);
} // namespace detail

namespace {

// Charts made by hand, side by side in space.
struct Charts
{
	Mesh mesh;
	std::vector<unsigned> faceChart;
	unsigned count = 0;

	// `copies` charts of two triangles: a w x h rectangle, mapped as it lies
	void AddRect(float w, float h, unsigned copies = 1)
	{
		for (unsigned i = 0; i < copies; ++i) {
			const auto v = static_cast<Mesh::VIndex>(mesh.vertices.size());
			const float x = offset;
			mesh.vertices.insert(mesh.vertices.end(), {{x, 0.f, 0.f}, {x + w, 0.f, 0.f}, {x + w, h, 0.f}, {x, h, 0.f}});
			mesh.faces.push_back({v, v + 1, v + 2});
			mesh.faces.push_back({v, v + 2, v + 3});
			mesh.faceTexcoords.insert(mesh.faceTexcoords.end(), {{0.f, 0.f}, {w, 0.f}, {w, h}, {0.f, 0.f}, {w, h}, {0.f, h}});
			faceChart.insert(faceChart.end(), 2, count++);
			offset += w + 2.f;
		}
	}

	// a chart of one triangle with the area `worldArea`, mapped to t0 t1 t2
	void AddTriangle(const Mesh::TexCoord& t0, const Mesh::TexCoord& t1, const Mesh::TexCoord& t2, float worldArea)
	{
		const auto v = static_cast<Mesh::VIndex>(mesh.vertices.size());
		mesh.vertices.insert(mesh.vertices.end(), {{offset, 0.f, 0.f}, {offset + 2.f, 0.f, 0.f}, {offset + 2.f, worldArea, 0.f}});
		mesh.faces.push_back({v, v + 1, v + 2});
		mesh.faceTexcoords.insert(mesh.faceTexcoords.end(), {t0, t1, t2});
		faceChart.push_back(count++);
		offset += 4.f;
	}
	float offset = 0.f; // where the next chart starts in space
};

// squares with sides 1..n
Charts Squares(unsigned n)
{
	Charts charts;
	for (unsigned c = 1; c <= n; ++c)
		charts.AddRect(static_cast<float>(c), static_cast<float>(c));
	return charts;
}

AtlasParams Params(unsigned resolution, unsigned padding)
{
	AtlasParams params;
	params.resolution = resolution;
	params.padding = padding;
	return params;
}

// bounding rect of a packed chart, in texels
struct BRect
{
	float x0, y0, x1, y1;
	unsigned page;
};

std::vector<BRect> ChartRects(const Charts& charts, const AtlasResult& res)
{
	constexpr float big = std::numeric_limits<float>::max();
	std::vector<BRect> rects;
	for (unsigned c = 0; c < charts.count; ++c)
		rects.push_back({big, big, -big, -big, res.chartPage[c]});
	for (size_t fi = 0; fi < charts.mesh.faces.size(); ++fi) {
		BRect& r = rects[charts.faceChart[fi]];
		for (int k = 0; k < 3; ++k) {
			const Mesh::TexCoord& uv = charts.mesh.faceTexcoords[fi * 3 + k];
			r.x0 = std::min(r.x0, uv.x() * res.width);
			r.y0 = std::min(r.y0, uv.y() * res.height);
			r.x1 = std::max(r.x1, uv.x() * res.width);
			r.y1 = std::max(r.y1, uv.y() * res.height);
		}
	}
	return rects;
}

bool BoundingRectsDisjoint(const std::vector<BRect>& rects)
{
	constexpr float eps = 1e-3f;
	const auto empty = [](const BRect& r) { return r.x1 <= r.x0 || r.y1 <= r.y0; };
	for (size_t i = 0; i < rects.size(); ++i)
		for (size_t j = i + 1; j < rects.size(); ++j) {
			const BRect &a = rects[i], &b = rects[j];
			if (a.page == b.page && !empty(a) && !empty(b) && a.x0 < b.x1 - eps && a.x1 > b.x0 + eps && a.y0 < b.y1 - eps && a.y1 > b.y0 + eps)
				return false;
		}
	return true;
}

// every chart is on a page, inside it, and clear of the others
void ExpectPacked(const Charts& charts, const AtlasResult& res)
{
	ASSERT_EQ(res.chartPage.size(), charts.count);
	for (const unsigned page : res.chartPage)
		ASSERT_LT(page, res.numPages);
	for (const Mesh::TexCoord& uv : charts.mesh.faceTexcoords)
		ASSERT_TRUE(uv.allFinite() && uv.minCoeff() >= -1e-5f && uv.maxCoeff() <= 1.f + 1e-5f) << uv.transpose();
	EXPECT_TRUE(BoundingRectsDisjoint(ChartRects(charts, res)));
	EXPECT_GT(res.occupancy, 0.f);
	EXPECT_LE(res.occupancy, 1.f);
}

// no face is mirrored
void ExpectCcw(const Mesh& mesh)
{
	for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
		const Mesh::TexCoord a = mesh.faceTexcoords[fi * 3 + 1] - mesh.faceTexcoords[fi * 3];
		const Mesh::TexCoord b = mesh.faceTexcoords[fi * 3 + 2] - mesh.faceTexcoords[fi * 3];
		EXPECT_GT(a.x() * b.y() - b.x() * a.y(), 0.f) << "face " << fi;
	}
}

bool IsPow2(unsigned v)
{
	return v > 0 && (v & (v - 1)) == 0;
}

// grid with random quantized heights: many vertices of high angle defect, as on a
// scanned surface, so the segmentation fragments it
void BuildStaircaseTerrain(Mesh& mesh, unsigned n, float step)
{
	std::mt19937 rng(42u);
	std::uniform_int_distribution<int> lvl(0, 4);
	std::vector<float> h((n + 1) * (n + 1));
	for (float& z : h)
		z = step * static_cast<float>(lvl(rng));
	for (unsigned y = 0; y <= n; ++y)
		for (unsigned x = 0; x <= n; ++x)
			mesh.vertices.push_back({static_cast<float>(x), static_cast<float>(y), h[y * (n + 1) + x]});
	for (unsigned y = 0; y < n; ++y)
		for (unsigned x = 0; x < n; ++x) {
			const unsigned a = y * (n + 1) + x, b = a + 1, c = a + (n + 1), d = c + 1;
			mesh.faces.push_back({a, b, d});
			mesh.faces.push_back({a, d, c});
		}
}

// One density for every chart, whatever the scale of its map: the one asked for, or
// the one that fills a page of `resolution`.
TEST(NormalizeChartDensity, GivesEveryChartTheSameDensity)
{
	Charts charts;
	charts.AddRect(1.f, 1.f);
	charts.AddRect(3.f, 3.f);
	for (size_t i = 0; i < charts.mesh.faceTexcoords.size(); ++i)
		charts.mesh.faceTexcoords[i] *= i < 6 ? 2.f : 0.5f;
	const double worldArea[2] = {1., 9.};

	for (const float texelsPerUnit : {10.f, 0.f}) {
		SCOPED_TRACE(texelsPerUnit);
		Mesh mesh = charts.mesh;
		AtlasParams params;
		params.texelsPerUnit = texelsPerUnit;
		params.resolution = 512;
		const float density = NormalizeChartDensity(mesh, charts.faceChart, charts.count, params);
		const std::vector<double> measured = hmtest::metrics::ComputeChartTexelDensity(mesh, charts.faceChart, charts.count);
		for (unsigned c = 0; c < charts.count; ++c)
			EXPECT_NEAR(measured[c], density, 1e-4);
		if (texelsPerUnit > 0.f)
			EXPECT_NEAR(density, texelsPerUnit, 1e-4f);
		else
			EXPECT_NEAR(measured[0] * measured[0] * worldArea[0] + measured[1] * measured[1] * worldArea[1], 512. * 512., 0.01 * 512. * 512.);
	}
}

// Many tiny charts and a few large ones: the tiny ones go on shelves, laid down
// (rotated) where they stand tall, without mirroring.
TEST(PackAtlas, TwoTierShelvesStayDisjointDenseAndUnmirrored)
{
	struct Case
	{
		const char* name;
		float big, width, height;
		unsigned tiny, resolution;
		float minOccupancy;
	};
	for (const Case& c : {Case{"tiny squares", 40.f, 1.f, 1.f, 2000u, 1024u, 0.4f}, Case{"tall and skinny", 200.f, 1.f, 6.f, 500u, 512u, 0.f}}) {
		SCOPED_TRACE(c.name);
		Charts charts;
		charts.AddRect(c.big, c.big, 4);
		charts.AddRect(c.width, c.height, c.tiny);
		const AtlasParams params = Params(c.resolution, 2);
		NormalizeChartDensity(charts.mesh, charts.faceChart, charts.count, params);
		const AtlasResult res = PackAtlas(charts.mesh, charts.faceChart, charts.count, params);
		ExpectPacked(charts, res);
		ExpectCcw(charts.mesh);
		EXPECT_GT(res.occupancy, c.minOccupancy);

		// the tiny charts did take the shelves: their padded side is under 1/32 of the page
		const std::vector<BRect> rects = ChartRects(charts, res);
		const auto shelved = std::count_if(rects.begin() + 4, rects.end(), [&](const BRect& r) {
			return std::max(r.x1 - r.x0, r.y1 - r.y0) + 2.f * params.padding < res.width / 32.f;
		});
		EXPECT_GT(shelved, static_cast<std::ptrdiff_t>(0.9f * c.tiny));
	}
}

TEST(PackAtlas, PlacesEveryChartWithinItsPages)
{
	struct Case
	{
		const char* name;
		Charts charts;
		AtlasParams params;
		float minOccupancy = 0.f;
		bool manyPages = false;
		cv::Size grownPage{}; // not empty: one page, grown at least to this
	};
	Charts mixedAspects;
	for (const auto& [w, h] : {std::pair{1.f, 3.f}, {3.f, 1.f}, {1.f, 4.f}, {4.f, 1.f}})
		mixedAspects.AddRect(w, h);
	// a map collapsed to a segment has no density to normalize
	Charts degenerate = Squares(3);
	degenerate.AddTriangle({0.f, 0.f}, {3000.f, 0.f}, {6000.f, 0.f}, 0.5f);
	Charts oversized;
	oversized.AddRect(100.f, 1.f);

	AtlasParams pow2 = Params(256, 1);
	pow2.powerOfTwo = true;
	AtlasParams square = Params(256, 1);
	square.square = true;
	AtlasParams density = Params(16, 2);
	density.texelsPerUnit = 1.f;

	std::vector<Case> cases{
	    {"squares", Squares(8), Params(512, 2), 0.3f},
	    {"mixed aspects", mixedAspects, Params(256, 1)},
	    {"power of two", Squares(4), pow2},
	    {"square", Squares(4), square},
	    {"overflow", Squares(6), Params(16, 1), 0.f, true},
	    {"no area in UV", degenerate, Params(256, 2)},
	    {"chart longer than the page", oversized, density, 0.f, false, {104, 5}}};
	for (Case& c : cases) {
		SCOPED_TRACE(c.name);
		NormalizeChartDensity(c.charts.mesh, c.charts.faceChart, c.charts.count, c.params);
		const AtlasResult res = PackAtlas(c.charts.mesh, c.charts.faceChart, c.charts.count, c.params);
		ExpectPacked(c.charts, res);
		EXPECT_GT(res.occupancy, c.minOccupancy);
		if (c.params.powerOfTwo)
			EXPECT_TRUE(IsPow2(res.width) && IsPow2(res.height)) << res.width << 'x' << res.height;
		if (c.params.square)
			EXPECT_EQ(res.width, res.height);
		if (c.manyPages)
			EXPECT_GT(res.numPages, 1u);
		if (!c.grownPage.empty()) {
			EXPECT_EQ(res.numPages, 1u);
			EXPECT_GE(res.width, static_cast<unsigned>(c.grownPage.width));
			EXPECT_GE(res.height, static_cast<unsigned>(c.grownPage.height));
		}
	}
}

// A rotated chart is turned, not transposed: a mirrored map breaks its tangent frames.
TEST(PackAtlas, RotationPreservesWinding)
{
	// a 30x10 rectangle fits lower turned, beside the square, than above it
	Charts charts;
	charts.AddRect(40.f, 40.f);
	charts.AddRect(30.f, 10.f);
	AtlasParams params;
	params.resolution = 64;
	params.padding = 0;
	params.allowRotation = true;
	params.orientCharts = false; // the packer's own rotation only
	params.powerOfTwo = false;
	params.square = false;
	params.packFootprints = false;

	const AtlasResult res = PackAtlas(charts.mesh, charts.faceChart, charts.count, params);
	ASSERT_EQ(res.numPages, 1u);

	const std::vector<BRect> rects = ChartRects(charts, res);
	EXPECT_GT((rects[1].y1 - rects[1].y0) - (rects[1].x1 - rects[1].x0), 15.f) << "not rotated";
	ExpectCcw(charts.mesh);
}

// A chart collapsed to a segment keeps a long slot when its density is not normalized;
// the point it collapses to follows the slot's rotation.
TEST(PackAtlas, DegenerateSegmentCentreFollowsRotation)
{
	Charts charts;
	charts.AddRect(1.f, 1.f, 6);
	const unsigned numNormal = charts.count;

	// collinear-UV charts: horizontal and vertical segments in turn
	const std::vector<float> lengths = {40.f, 60.f, 90.f, 25.f};
	for (unsigned i = 0; i < lengths.size(); ++i) {
		const auto at = [&](float t) { return i % 2 == 0 ? Mesh::TexCoord(t, 0.f) : Mesh::TexCoord(0.f, t); };
		charts.AddTriangle(at(0.f), at(lengths[i] / 2.f), at(lengths[i]), 0.f);
	}

	AtlasParams params;
	params.resolution = 256;
	params.padding = 2;
	const AtlasResult res = PackAtlas(charts.mesh, charts.faceChart, charts.count, params);

	// Each packed point is the centre of its chart's slot, which lies along x or y: some
	// choice must keep every slot on the page and clear of all the others.
	const auto rects = ChartRects(charts, res);
	const auto slot = [&](unsigned i, bool alongX) {
		const float hx = 0.5f * (alongX ? lengths[i] : 1.f), hy = 0.5f * (alongX ? 1.f : lengths[i]);
		return BRect{rects[numNormal + i].x0 - hx, rects[numNormal + i].y0 - hy,
		             rects[numNormal + i].x0 + hx, rects[numNormal + i].y0 + hy, rects[numNormal + i].page};
	};
	const auto overlap = [](const BRect& a, const BRect& b) {
		return a.page == b.page && a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
	};
	bool anyLayoutFits = false;
	for (unsigned mask = 0; mask < (1u << lengths.size()) && !anyLayoutFits; ++mask) {
		std::vector<BRect> slots;
		for (unsigned i = 0; i < lengths.size(); ++i)
			slots.push_back(slot(i, (mask >> i) & 1u));
		bool ok = true;
		for (size_t i = 0; i < slots.size(); ++i) {
			ok = ok && slots[i].x0 >= 0.f && slots[i].y0 >= 0.f && slots[i].x1 <= static_cast<float>(res.width) && slots[i].y1 <= static_cast<float>(res.height);
			for (unsigned c = 0; c < numNormal; ++c)
				ok = ok && !overlap(slots[i], rects[c]);
			for (size_t j = i + 1; j < slots.size(); ++j)
				ok = ok && !overlap(slots[i], slots[j]);
		}
		anyLayoutFits = ok;
	}
	EXPECT_TRUE(anyLayoutFits);
}

// A chart stretched to almost no area in UV must not set the scale of the page for
// the others, whether its map is short or very long; and the result says when one
// chart dominates the page.
TEST(PackAtlas, SliverChartsDoNotSetThePageScale)
{
	// eight squares and, unless length is 0, a near collinear chart
	const auto pack = [](float length, float height, Charts& charts) {
		charts = Squares(8);
		if (length > 0.f)
			charts.AddTriangle({0.f, 0.f}, {length, 0.f}, {length, height}, 2.f);
		AtlasParams params = Params(256, 2);
		params.fitToResolution = true;
		NormalizeChartDensity(charts.mesh, charts.faceChart, charts.count, params);
		return PackAtlas(charts.mesh, charts.faceChart, charts.count, params);
	};
	Charts charts;
	const AtlasResult plain = pack(0.f, 0.f, charts);
	ASSERT_GT(plain.coverage, 0.05f);
	// one page: the widest chart and its gutters fit it, here with room to spare
	EXPECT_TRUE(std::isfinite(plain.fitScale));
	EXPECT_GT(plain.fitScale, 0.f);
	EXPECT_GT(plain.maxChartExtent, 0.f);
	EXPECT_LE(plain.maxChartExtent + 4.f, plain.width + 1e-3f);
	EXPECT_LT(plain.maxChartExtent, 0.5f * plain.width);

	// short and collapsed; long but not degenerate; long and under the area guard; long
	// and over it
	for (const auto& [length, height] : {std::pair{1.f, 1e-9f}, {6000.f, 4.f}, {6000.f, 1e-3f}, {6000.f, 1e-9f}}) {
		SCOPED_TRACE(testing::Message() << length << " x " << height);
		const AtlasResult res = pack(length, height, charts);
		ExpectPacked(charts, res);
		EXPECT_GT(res.coverage, 0.5f * plain.coverage);
		const std::vector<BRect> rects = ChartRects(charts, res);
		for (unsigned c = 0; c < 8u; ++c) {
			EXPECT_GE(rects[c].x1 - rects[c].x0, 1.f) << "chart " << c;
			EXPECT_GE(rects[c].y1 - rects[c].y0, 1.f) << "chart " << c;
		}
		if (height == 4.f) {
			EXPECT_TRUE(std::isfinite(res.fitScale));
			EXPECT_GT(res.fitScale, 0.f);
			EXPECT_GT(res.maxChartExtent, plain.maxChartExtent);
			EXPECT_GT(res.maxChartExtent, 0.5f * res.width);
			EXPECT_LE(res.maxChartExtent + 4.f, res.width + 1e-3f);
		}
	}
}

// Fitting to the resolution gives one page no larger than asked for, whatever makes
// the first estimate of the scale miss.
TEST(PackAtlas, FitToResolutionGivesOnePageOfThatSize)
{
	struct Case
	{
		const char* name;
		Charts charts;
		AtlasParams params;
		unsigned maxSide;
		bool searches = false; // the scale search has to run
		float minOccupancy = 0.f;
	};
	// the skyline wastes much of a page of these unless they rotate
	Charts extremes;
	for (unsigned c = 0; c < 20; ++c) {
		extremes.AddRect(80.f, 2.f);
		extremes.AddRect(2.f, 80.f);
	}
	// charts without area take a slot each, which the estimate does not see
	Charts slots;
	slots.AddRect(1.f, 1.f, 50);
	for (unsigned i = 0; i < 50; ++i)
		slots.AddTriangle({0.f, 0.f}, {0.5f, 0.f}, {1.f, 0.f}, 0.5f);
	Charts ribbon;
	ribbon.AddRect(100.f, 1.f);
	Charts two;
	two.AddRect(1.f, 1.f, 2);

	AtlasParams noRotation = Params(256, 2);
	noRotation.allowRotation = false;
	AtlasParams padded = Params(128, 4);
	padded.packFootprints = false; // the occupancy bound is the rect packer's
	AtlasParams pow2 = Params(250, 2);
	pow2.powerOfTwo = true;
	pow2.packFootprints = false;

	std::vector<Case> cases{
	    {"extreme aspects", extremes, noRotation, 256},
	    {"slots without area", slots, padded, 128, true, 0.88f},
	    {"chart longer than the page", ribbon, Params(1024, 2), 1024},
	    {"power of two", two, pow2, 256}};
	for (Case& c : cases) {
		SCOPED_TRACE(c.name);
		c.params.fitToResolution = true;
		NormalizeChartDensity(c.charts.mesh, c.charts.faceChart, c.charts.count, c.params);
		const AtlasResult res = PackAtlas(c.charts.mesh, c.charts.faceChart, c.charts.count, c.params);
		ExpectPacked(c.charts, res);
		EXPECT_EQ(res.numPages, 1u);
		EXPECT_LE(res.width, c.maxSide);
		EXPECT_LE(res.height, c.maxSide);
		if (c.params.powerOfTwo)
			EXPECT_TRUE(IsPow2(res.width) && IsPow2(res.height)) << res.width << 'x' << res.height;
		EXPECT_GE(res.fitAttempts, c.searches ? 2u : 1u);
		EXPECT_LE(res.fitAttempts, 14u);
		EXPECT_GT(res.occupancy, c.minOccupancy);
	}
}

// Footprint packing keeps every winding and shares no texel between charts. There is
// nothing to nest in rectangles, so it covers about what the rect packer does.
TEST(PackAtlas, FootprintsKeepWindingAndDoNotOverlap)
{
	Charts charts;
	charts.AddRect(40.f, 40.f, 20);
	charts.AddRect(1.f, 1.f, 60);
	Mesh& mesh = charts.mesh;
	const std::vector<unsigned>& faceChart = charts.faceChart;
	const unsigned numCharts = charts.count;
	AtlasParams params;
	params.resolution = 256;
	params.padding = 2;
	params.fitToResolution = true;
	NormalizeChartDensity(mesh, faceChart, numCharts, params);
	std::vector<float> signs(mesh.faces.size());
	for (size_t fi = 0; fi < mesh.faces.size(); ++fi)
		signs[fi] = Mesh::ComputeTriangleDoubleArea2D(mesh.faceTexcoords[fi * 3 + 0], mesh.faceTexcoords[fi * 3 + 1], mesh.faceTexcoords[fi * 3 + 2]);
	Mesh rectMesh = mesh;
	params.packFootprints = false;
	const AtlasResult rect = PackAtlas(rectMesh, faceChart, numCharts, params);
	params.packFootprints = true;
	const AtlasResult res = PackAtlas(mesh, faceChart, numCharts, params);
	ASSERT_EQ(res.numPages, 1u);
	EXPECT_GE(res.coverage, 0.97f * rect.coverage);
	EXPECT_EQ(hmtest::checks::CountChartTexelConflicts(mesh, res), 0u);
	EXPECT_EQ(hmtest::checks::CountGutterViolations(mesh, res, static_cast<int>(params.padding)), 0u);
	for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
		const float area = Mesh::ComputeTriangleDoubleArea2D(mesh.faceTexcoords[fi * 3 + 0], mesh.faceTexcoords[fi * 3 + 1], mesh.faceTexcoords[fi * 3 + 2]);
		if (std::abs(signs[fi]) > 1e-6f)
			EXPECT_GT(area * signs[fi], 0.f) << "face " << fi << " flipped its UV winding";
	}
}

// Slanted edges cross texels at every offset and rotated charts nest against the
// others: a mask rasterized off the page's texel grid lets the packer close a gutter.
TEST(PackAtlas, FootprintsKeepEveryGutterOnSlantedCharts)
{
	std::mt19937 rng(7);
	std::uniform_real_distribution<float> leg(1.5f, 9.5f);
	Charts charts;
	for (unsigned c = 0; c < 300; ++c) {
		// right triangles, the right angle at each of the four bbox corners in turn
		const float a = leg(rng), b = leg(rng);
		const Mesh::TexCoord box[4] = {{0.f, 0.f}, {a, 0.f}, {a, b}, {0.f, b}};
		charts.AddTriangle(box[c % 4], box[(c + 1) % 4], box[(c + 2) % 4], 0.f);
	}
	for (const unsigned padding : {0u, 1u, 2u}) {
		SCOPED_TRACE(padding);
		Mesh mesh = charts.mesh;
		AtlasParams params;
		params.resolution = 256;
		params.padding = padding;
		const AtlasResult res = PackAtlas(mesh, charts.faceChart, charts.count, params);
		EXPECT_EQ(hmtest::checks::CountGutterViolations(mesh, res, static_cast<int>(padding)), 0u);
		for (const Mesh::TexCoord& uv : mesh.faceTexcoords)
			ASSERT_TRUE(uv.allFinite() && uv.minCoeff() >= -1e-5f && uv.maxCoeff() <= 1.f + 1e-5f) << uv.transpose();
	}
}

// A narrower gutter for tiny charts raises the coverage, and the result reports the
// narrowest gutter applied.
TEST(PackAtlas, PerSizePaddingRaisesCoverageAndIsReported)
{
	// 64 charts of 4 texels and 2 faces, on a page too small for them at a gutter of 4
	Charts charts;
	charts.AddRect(4.f, 4.f, 64);
	const AtlasParams uniform = Params(64, 4);
	Charts plain = charts;
	const AtlasResult rU = PackAtlas(plain.mesh, plain.faceChart, plain.count, uniform);
	EXPECT_EQ(rU.minPadding, 4u);
	EXPECT_EQ(rU.chartsPaddingReduced, 0u);

	for (const bool debrisTrigger : {false, true}) {
		SCOPED_TRACE(debrisTrigger ? "debrisChartFaces" : "tinyChartSide");
		AtlasParams reduced = uniform;
		if (debrisTrigger)
			reduced.debrisChartFaces = 2;
		else
			reduced.tinyChartSide = 8.f;
		Charts packed = charts;
		const AtlasResult rR = PackAtlas(packed.mesh, packed.faceChart, packed.count, reduced);
		ExpectPacked(packed, rR);
		EXPECT_GT(rR.coverage, rU.coverage);
		EXPECT_EQ(rR.minPadding, 1u);
		EXPECT_EQ(rR.chartsPaddingReduced, charts.count);
	}
}

// fitScale is the largest scale whose charts pack into one page, not the first found
// that does: it packs, and a little more does not.
TEST(PackAtlas, FitToResolutionReturnsTheLargestScaleThatPacks)
{
	constexpr unsigned kRes = 256u;
	Charts charts;
	charts.AddRect(64.f, 64.f, 64);

	AtlasParams fitParams = Params(kRes, 2);
	fitParams.fitToResolution = true;
	Mesh meshFit = charts.mesh;
	const AtlasResult fit = PackAtlas(meshFit, charts.faceChart, charts.count, fitParams);
	ASSERT_EQ(fit.numPages, 1u);
	ASSERT_GT(fit.fitScale, 0.f);

	const auto packAtScale = [&](float scale) {
		Mesh m = charts.mesh;
		for (Mesh::TexCoord& uv : m.faceTexcoords)
			uv *= scale;
		AtlasParams p = fitParams;
		p.fitToResolution = false;
		return PackAtlas(m, charts.faceChart, charts.count, p);
	};

	const AtlasResult atFit = packAtScale(fit.fitScale);
	EXPECT_EQ(atFit.numPages, 1u);
	EXPECT_LE(atFit.width, kRes);
	EXPECT_LE(atFit.height, kRes);

	// well beyond the resolution of the search
	const AtlasResult above = packAtScale(fit.fitScale * 1.05f);
	EXPECT_TRUE(above.numPages > 1u || above.width > kRes || above.height > kRes);
}

// The fit has to price each gutter at the size the chart has once scaled, as the pack
// does. These charts enter the tiny tier only after scaling: the same problem as a
// uniform 1-texel gutter, so the same scale.
TEST(PackAtlas, PerSizePaddingPricesTheFitSolveAtTheScaledTier)
{
	constexpr float kSide = 64.f; // unscaled: far above the trigger
	constexpr float kTrigger = 20.f; // above the scaled side, below the unscaled one
	Charts charts;
	charts.AddRect(kSide, kSide, 256);

	AtlasParams uniform = Params(256, 1);
	uniform.fitToResolution = true;
	Charts charts1 = charts;
	const AtlasResult rU = PackAtlas(charts1.mesh, charts1.faceChart, charts1.count, uniform);
	ASSERT_GT(rU.fitScale, 0.f);
	ASSERT_LT(rU.fitScale, 1.f);
	ASSERT_LE(kSide * rU.fitScale, kTrigger);

	AtlasParams tiny = uniform;
	tiny.padding = 4;
	tiny.tinyChartSide = kTrigger;
	Charts chartsT = charts;
	const AtlasResult rT = PackAtlas(chartsT.mesh, chartsT.faceChart, chartsT.count, tiny);
	ExpectPacked(chartsT, rT);
	EXPECT_EQ(rT.minPadding, 1u);
	EXPECT_EQ(rT.chartsPaddingReduced, charts.count);
	EXPECT_NEAR(rT.fitScale, rU.fitScale, rU.fitScale * 0.01f);
	EXPECT_NEAR(rT.coverage, rU.coverage, 0.02f);
}

// Without a density asked for the pipeline fits one page; with one, and no fit, it
// keeps the density and opens more pages.
TEST(GenerateAtlas, FitsOnePageUnlessADensityIsAskedFor)
{
	Mesh terrain;
	BuildStaircaseTerrain(terrain, 16u, 0.75f);
	ParametrizeParams pparams;
	pparams.flattenIterations = 3;

	for (const bool explicitDensity : {false, true}) {
		SCOPED_TRACE(explicitDensity ? "explicit density" : "no density");
		AtlasParams aparams = Params(256, 2);
		aparams.fitToResolution = false;
		// about 16 pages of surface
		if (explicitDensity)
			aparams.texelsPerUnit = 4.f * 256.f / std::sqrt(static_cast<float>(terrain.ComputeArea()));
		Mesh mesh = terrain;
		const AtlasResult res = GenerateAtlas(mesh, pparams, aparams);
		ASSERT_EQ(res.faceChart.size(), mesh.faces.size());
		for (const Mesh::TexCoord& uv : mesh.faceTexcoords)
			ASSERT_TRUE(uv.allFinite() && uv.minCoeff() >= -1e-5f && uv.maxCoeff() <= 1.f + 1e-5f) << uv.transpose();
		if (!explicitDensity) {
			EXPECT_EQ(res.numPages, 1u);
			continue;
		}
		EXPECT_GT(res.numPages, 1u);
		for (Mesh::TexCoord& uv : mesh.faceTexcoords)
			uv = uv.cwiseProduct(Mesh::TexCoord(static_cast<float>(res.width), static_cast<float>(res.height)));
		for (const double d : hmtest::metrics::ComputeChartTexelDensity(mesh, res.faceChart, static_cast<unsigned>(res.chartPage.size())))
			EXPECT_NEAR(d, aparams.texelsPerUnit, 0.01 * aparams.texelsPerUnit);
	}
}

// an open tube: one developable chart with two boundary loops
static Mesh MakeOpenTubeForCacheParity(int nth, int nz, float r, float h)
{
	Mesh m;
	auto idx = [&](int iz, int it) { return static_cast<uint32_t>(iz * nth + (it % nth)); };
	for (int iz = 0; iz <= nz; ++iz)
		for (int it = 0; it < nth; ++it) {
			const float a = 2.f * static_cast<float>(M_PI) * static_cast<float>(it) / static_cast<float>(nth);
			m.vertices.emplace_back(r * std::cos(a), r * std::sin(a), h * static_cast<float>(iz));
		}
	for (int iz = 0; iz < nz; ++iz)
		for (int it = 0; it < nth; ++it) {
			m.faces.emplace_back(idx(iz, it), idx(iz, it + 1), idx(iz + 1, it + 1));
			m.faces.emplace_back(idx(iz, it), idx(iz + 1, it + 1), idx(iz + 1, it));
		}
	return m;
}

// The flatten cache shared by the segmentation and the flattening changes no bit of
// the map.
TEST(Parametrize, CachedPipelineMatchesUncachedTwoCallPipeline)
{
	auto check = [](const char* label, const Mesh& base, const ParametrizeParams& pp) {
		SCOPED_TRACE(label);

		Mesh cached = base;
		cached.ListHalfEdges();
		cached.ComputeFaceNormals();
		const unsigned n1 = Parametrize(cached, pp); // public, cache-backed entry point

		Mesh uncached = base;
		uncached.ListHalfEdges();
		uncached.ComputeFaceNormals();
		std::vector<unsigned> faceChart;
		const unsigned n2 = SegmentCharts(uncached, pp, faceChart); // public, nullptr cache
		ParametrizeCharts(uncached, faceChart, n2, pp); // public, nullptr cache

		ASSERT_GT(n1, 0u);
		ASSERT_FALSE(cached.faceTexcoords.empty());
		ASSERT_EQ(n1, n2);
		ASSERT_EQ(cached.faceTexcoords.size(), base.faces.size() * 3);
		ASSERT_EQ(cached.faceTexcoords.size(), uncached.faceTexcoords.size());

		for (size_t i = 0; i < cached.faceTexcoords.size(); ++i) {
			EXPECT_EQ(cached.faceTexcoords[i].x(), uncached.faceTexcoords[i].x()) << i;
			EXPECT_EQ(cached.faceTexcoords[i].y(), uncached.faceTexcoords[i].y()) << i;
		}
	};

	const Mesh tube = MakeOpenTubeForCacheParity(24, 6, 1.0f, 0.5f);
	{
		ParametrizeParams pp; // the cache carries the cut chart
		pp.method = ParametrizeParams::FlattenMethod::SLIM;
		pp.cutToDisk = true;
		check("cutToDisk", tube, pp);
	}
	{
		ParametrizeParams pp; // the cache carries the finished map
		pp.method = ParametrizeParams::FlattenMethod::SLIM;
		pp.developableMaxUvDistortion = 4.4f;
		check("developableMaxUvDistortion", tube, pp);
	}
	ParametrizeParams pp; // a fold the rescue declines to slit
	pp.foldRescueSlits = 2;
	check("foldRescueSlits", hmtest::corpus::SaddleFan(), pp);
}

// The merge after the repair takes charts back and stays free of folds.
TEST(SegmentCharts, PostRepairMergeReducesChartsFoldFree)
{
	Mesh base;
	BuildStaircaseTerrain(base, 48u, 0.75f);

	ParametrizeParams p0;
	p0.postRepairMergeRounds = 0;
	Mesh m0 = base;
	std::vector<unsigned> chart0;
	const unsigned n0 = SegmentCharts(m0, p0, chart0);

	ParametrizeParams p2;
	p2.postRepairMergeRounds = 2;
	Mesh m2 = base;
	std::vector<unsigned> chart2;
	const unsigned n2 = SegmentCharts(m2, p2, chart2);

	ASSERT_GT(n0, 50u);
	EXPECT_LT(n2, n0);

	// every face charted, ids compact
	ASSERT_EQ(chart2.size(), m2.faces.size());
	std::vector<char> seen(n2, 0);
	for (unsigned c : chart2) {
		ASSERT_LT(c, n2);
		seen[c] = 1;
	}
	for (unsigned c = 0; c < n2; ++c)
		EXPECT_TRUE(seen[c]) << "chart " << c;

	// no chart of more than 2 faces folds
	std::vector<std::vector<Mesh::FIndex>> fl(n2);
	for (Mesh::FIndex f = 0; f < static_cast<Mesh::FIndex>(m2.faces.size()); ++f)
		fl[chart2[f]].push_back(f);
	for (unsigned c = 0; c < n2; ++c) {
		if (fl[c].size() <= 2)
			continue;
		EXPECT_FALSE(detail::ChartFacesFold(m2, fl[c], p2)) << "chart " << c;
	}
}

// The carve takes the neighbourhood of the bad faces off a chart, and declines when
// that is not local or would cut the rest in two.
TEST(SegmentCharts, CarveFailureRegionCarvesOnlyALocalRegion)
{
	constexpr unsigned n = 20;
	Mesh mesh = hmtest::corpus::GridPlane(n);
	mesh.ListHalfEdges();
	std::vector<Mesh::FIndex> faces(mesh.faces.size());
	std::iota(faces.begin(), faces.end(), 0u);

	const auto quads = [](unsigned rows, unsigned firstRow, unsigned cols) {
		std::vector<Mesh::FIndex> bad;
		for (unsigned j = firstRow; j < firstRow + rows; ++j)
			for (unsigned i = 0; i < cols; ++i)
				bad.insert(bad.end(), {2u * (j * n + i), 2u * (j * n + i) + 1u});
		return bad;
	};
	std::vector<Mesh::FIndex> A, B;
	// one corner face, then 40 faces in a corner
	for (const std::vector<Mesh::FIndex>& bad : {std::vector<Mesh::FIndex>{0u}, quads(2, 0, 10)}) {
		SCOPED_TRACE(bad.size());
		A.clear();
		B.clear();
		ASSERT_TRUE(detail::CarveFailureRegionForTest(mesh, faces, bad, 2u, A, B));
		EXPECT_FALSE(A.empty());
		EXPECT_FALSE(B.empty());
		EXPECT_EQ(A.size() + B.size(), faces.size());
		EXPECT_NE(std::find(A.begin(), A.end(), 0u), A.end());
		if (bad.size() == 1) {
			EXPECT_LT(A.size(), faces.size() / 4);
		}
	}
	// every face bad; a row across the grid, as many faces as the corner
	EXPECT_FALSE(detail::CarveFailureRegionForTest(mesh, faces, faces, 2u, A, B));
	EXPECT_FALSE(detail::CarveFailureRegionForTest(mesh, faces, quads(1, 9, n), 2u, A, B));
}

std::vector<cv::Rect> Sizes(std::initializer_list<cv::Size> sizes)
{
	std::vector<cv::Rect> rects;
	for (const cv::Size& size : sizes)
		rects.emplace_back(cv::Point(0, 0), size);
	return rects;
}

TEST(RectPacking, FixedPagesKeepOrderAndReportWhatDoesNotFit)
{
	RectPackParams params;
	params.pageSize = cv::Size(8, 8);
	params.padding = 0;
	params.mode = RectPackMode::FixedMultiPage;
	std::vector<RectPlacement> placements;

	// only the sizes of the inputs count, and the placements are in their order
	const std::vector<cv::Rect> rects{cv::Rect(17, 23, 4, 8), cv::Rect(0, 0, 8, 4)};
	EXPECT_EQ(PackRectangles(rects, params, placements).numPacked, 2u);
	ASSERT_EQ(placements.size(), rects.size());
	for (size_t i = 0; i < rects.size(); ++i) {
		EXPECT_TRUE(placements[i].packed);
		EXPECT_EQ(placements[i].rect.area(), rects[i].area());
	}

	const std::vector<cv::Rect> full = Sizes({{8, 8}, {8, 8}});
	RectPackResult result = PackRectangles(full, params, placements);
	EXPECT_EQ(result.numPages, 2u);
	EXPECT_EQ(result.numPacked, 2u);

	params.mode = RectPackMode::FixedSinglePage;
	result = PackRectangles(full, params, placements);
	EXPECT_EQ(result.numPages, 1u);
	EXPECT_EQ(result.numPacked, 1u);
	EXPECT_NE(placements[0].packed, placements[1].packed);

	result = PackRectangles(Sizes({{9, 9}}), params, placements);
	EXPECT_EQ(result.numPages, 1u);
	EXPECT_EQ(result.numPacked, 0u);
}

TEST(RectPacking, GrowingPagesHonorTheCapAndDoNotOverflow)
{
	constexpr int huge = std::numeric_limits<int>::max();
	RectPackParams params;
	params.pageSize = cv::Size(8, 8);
	params.mode = RectPackMode::GrowSinglePage;
	std::vector<RectPlacement> placements;

	params.padding = 2;
	RectPackResult result = PackRectangles(Sizes({{12, 7}}), params, placements);
	EXPECT_GE(result.pageSize.width, 16);
	EXPECT_GE(result.pageSize.height, 11);
	ASSERT_EQ(placements.size(), 1u);
	EXPECT_TRUE(placements[0].packed);

	// one axis capped below the input: no growth of the other makes it fit
	params.maxPageSize = cv::Size(8, 0);
	result = PackRectangles(Sizes({{12, 7}}), params, placements);
	EXPECT_EQ(result.pageSize, cv::Size(8, 11));
	EXPECT_EQ(result.numPages, 1u);
	EXPECT_EQ(result.numPacked, 0u);

	// growth without a cap saturates instead of overflowing
	params.maxPageSize = cv::Size();
	result = PackRectangles(Sizes({{huge, 2}}), params, placements);
	ASSERT_EQ(placements.size(), 1u);
	EXPECT_GT(result.pageSize.width, 0);
	EXPECT_GT(result.pageSize.height, 0);

	// several inputs: repacked until all fit
	params.padding = 0;
	const std::vector<cv::Rect> full = Sizes({{8, 8}, {8, 8}});
	result = PackRectangles(full, params, placements);
	EXPECT_EQ(result.numPages, 1u);
	EXPECT_EQ(result.numPacked, 2u);
	EXPECT_GE(result.pageSize.width, 16);
	EXPECT_GE(result.pageSize.height, 16);

	params.maxPageSize = cv::Size(8, 8);
	result = PackRectangles(full, params, placements);
	EXPECT_EQ(result.pageSize, cv::Size(8, 8));
	EXPECT_EQ(result.numPacked, 1u);

	// the padded side of a huge input overflows int
	params.pageSize = cv::Size(16, 16);
	params.maxPageSize = cv::Size(64, 64);
	params.padding = 4;
	params.allowRotation = false;
	result = PackRectangles(Sizes({{huge, 4}, {8, 8}}), params, placements);
	ASSERT_EQ(placements.size(), 2u);
	EXPECT_FALSE(placements[0].packed);
	EXPECT_LE(result.pageSize.width, 64);
	EXPECT_GT(result.pageSize.width, 0);
	EXPECT_GT(result.pageSize.height, 0);
}

TEST(RectPacking, EstimatesRoundedSquareTextureSize)
{
	const std::vector<cv::Rect> rects = Sizes({{10, 10}, {10, 10}});
	EXPECT_EQ(EstimateSquareTextureSize(rects, 8, 1.f), 16);
	EXPECT_EQ(EstimateSquareTextureSize(rects, 0, 1.f), 16);
}

// a random filled triangle in a random rectangle: the irregular shape footprint
// packing exists for (a texture patch, a UV chart)
std::vector<cv::Mat> RandomTriangleMasks(unsigned count, unsigned seed)
{
	std::mt19937 rng(seed);
	std::uniform_int_distribution<int> side(3, 60);
	std::vector<cv::Mat> masks;
	for (unsigned i = 0; i < count; ++i) {
		const int w = side(rng), h = side(rng);
		cv::Mat mask(h, w, CV_8UC1, cv::Scalar(0));
		std::uniform_int_distribution<int> px(0, w - 1), py(0, h - 1);
		const cv::Point tri[3] = {cv::Point(0, 0), cv::Point(w - 1, py(rng)), cv::Point(px(rng), h - 1)};
		cv::fillConvexPoly(mask, tri, 3, cv::Scalar(255));
		masks.emplace_back(mask);
	}
	return masks;
}

// stamp every packed mask on its page as documented (rotated:
// cv::ROTATE_90_COUNTERCLOCKWISE) and count the texels claimed twice
unsigned CountFootprintOverlaps(const std::vector<cv::Mat>& masks, const FootprintPackResult& result,
                                const std::vector<FootprintPlacement>& placements)
{
	std::vector<cv::Mat> pages;
	for (const cv::Size& size : result.pageSizes)
		pages.emplace_back(size, CV_8UC1, cv::Scalar(0));
	unsigned overlaps = 0;
	for (size_t i = 0; i < masks.size(); ++i) {
		const FootprintPlacement& placement = placements[i];
		if (!placement.packed)
			continue;
		cv::Mat placed;
		if (placement.rotated)
			cv::rotate(masks[i], placed, cv::ROTATE_90_COUNTERCLOCKWISE);
		else
			placed = masks[i];
		EXPECT_EQ(placed.size(), placement.rect.size());
		EXPECT_LT(placement.page, pages.size());
		EXPECT_TRUE((placement.rect & cv::Rect(cv::Point(0, 0), pages[placement.page].size())) == placement.rect);
		cv::Mat page = pages[placement.page](placement.rect);
		for (int r = 0; r < placed.rows; ++r)
			for (int c = 0; c < placed.cols; ++c)
				if (placed.at<uint8_t>(r, c)) {
					if (page.at<uint8_t>(r, c))
						++overlaps;
					page.at<uint8_t>(r, c) = 1;
				}
	}
	return overlaps;
}

TEST(FootprintPacking, PacksEveryMaskWithoutOverlapAndBeatsBoundingRects)
{
	const std::vector<cv::Mat> masks = RandomTriangleMasks(300, 7);
	FootprintPackParams params;
	std::vector<FootprintPlacement> placements;
	const FootprintPackResult result = PackFootprints(masks, params, placements);
	ASSERT_EQ(placements.size(), masks.size());
	EXPECT_EQ(result.numPacked, masks.size());
	ASSERT_EQ(result.pageSizes.size(), 1u);
	EXPECT_EQ(CountFootprintOverlaps(masks, result, placements), 0u);
	// power-of-two page dimensions by default
	for (const cv::Size& size : result.pageSizes) {
		EXPECT_EQ(size.width & (size.width - 1), 0);
		EXPECT_EQ(size.height & (size.height - 1), 0);
	}
	// triangles nest into each other's empty halves: the page is smaller than the
	// one their bounding rectangles need
	std::vector<cv::Rect> rects;
	for (const cv::Mat& mask : masks)
		rects.emplace_back(cv::Point(0, 0), mask.size());
	RectPackParams rectParams;
	rectParams.padding = 0;
	rectParams.powerOfTwo = true;
	std::vector<RectPlacement> rectPlacements;
	const RectPackResult rectResult = PackRectangles(rects, rectParams, rectPlacements);
	EXPECT_LT(result.pageSizes.front().area(), rectResult.pageSize.area() * static_cast<int>(rectResult.numPages));
}

TEST(FootprintPacking, BoundedPagesOpenMorePagesAndRotateWhenNeeded)
{
	std::vector<cv::Mat> masks = RandomTriangleMasks(200, 11);
	masks.emplace_back(cv::Mat(8, 100, CV_8UC1, cv::Scalar(255))); // 100 texels long either way: never fits
	masks.emplace_back(cv::Mat(60, 20, CV_8UC1, cv::Scalar(255)));
	masks.emplace_back(cv::Mat(10, 10, CV_8UC1, cv::Scalar(0))); // no footprint
	FootprintPackParams params;
	params.maxPageSize = 64;
	params.sizeMultiple = 8;
	std::vector<FootprintPlacement> placements;
	const FootprintPackResult result = PackFootprints(masks, params, placements);
	EXPECT_GT(result.pageSizes.size(), 1u);
	for (const cv::Size& size : result.pageSizes) {
		EXPECT_LE(size.width, 64);
		EXPECT_LE(size.height, 64);
		EXPECT_EQ(size.width % 8, 0);
		EXPECT_EQ(size.height % 8, 0);
	}
	EXPECT_FALSE(placements[200].packed); // 100 texels long either way
	EXPECT_TRUE(placements[201].packed);
	EXPECT_FALSE(placements[202].packed);
	EXPECT_EQ(result.numPacked, masks.size() - 2);
	EXPECT_EQ(CountFootprintOverlaps(masks, result, placements), 0u);
}

TEST(FootprintPacking, UnboundedPageTakesAFootprintLongerThanTheAreaSuggests)
{
	std::vector<cv::Mat> masks = RandomTriangleMasks(20, 3);
	masks.emplace_back(cv::Mat(3, 2000, CV_8UC1, cv::Scalar(255)));
	FootprintPackParams params;
	params.allowRotation = false;
	std::vector<FootprintPlacement> placements;
	const FootprintPackResult result = PackFootprints(masks, params, placements);
	EXPECT_EQ(result.numPacked, masks.size());
	EXPECT_FALSE(placements.back().rotated);
	EXPECT_EQ(CountFootprintOverlaps(masks, result, placements), 0u);
}

TEST(FootprintPacking, PagesThatAreNotWholeBlocksTakeFootprintsUpToTheirSide)
{
	FootprintPackParams params;
	params.sizeMultiple = 1;
	params.allowRotation = false;
	std::vector<FootprintPlacement> placements;
	// a mask filling the page needs the partial last block column and row
	params.blockSize = 4;
	params.maxPageSize = 5;
	FootprintPackResult result = PackFootprints({cv::Mat(5, 5, CV_8UC1, cv::Scalar(255))}, params, placements);
	EXPECT_EQ(result.numPacked, 1u);
	ASSERT_EQ(result.pageSizes.size(), 1u);
	EXPECT_EQ(result.pageSizes.front(), cv::Size(5, 5));
	// PackAtlas's grid for a 4097-texel page
	params.blockSize = 2;
	params.maxPageSize = 4097;
	result = PackFootprints({cv::Mat(24, 4097, CV_8UC1, cv::Scalar(255))}, params, placements);
	EXPECT_EQ(result.numPacked, 1u);
	EXPECT_EQ(result.pageSizes.size(), 1u);
	// the partial last block column takes a mask ending inside the page, and only
	// such a mask: two 2-texel columns share a 6-texel page, two 3-texel ones do not
	params.blockSize = 4;
	params.maxPageSize = 6;
	const std::vector<cv::Mat> narrow(2, cv::Mat(6, 2, CV_8UC1, cv::Scalar(255)));
	result = PackFootprints(narrow, params, placements);
	EXPECT_EQ(result.numPacked, 2u);
	EXPECT_EQ(result.pageSizes.size(), 1u);
	EXPECT_EQ(CountFootprintOverlaps(narrow, result, placements), 0u);
	const std::vector<cv::Mat> wide(2, cv::Mat(6, 3, CV_8UC1, cv::Scalar(255)));
	result = PackFootprints(wide, params, placements);
	EXPECT_EQ(result.numPacked, 2u);
	EXPECT_EQ(result.pageSizes.size(), 2u);
	EXPECT_EQ(CountFootprintOverlaps(wide, result, placements), 0u);
	// a page whose area does not fit 32 bits
	params = FootprintPackParams();
	params.blockSize = 2;
	params.maxPageSize = 50000;
	params.sizeMultiple = 46342;
	params.allowRotation = false;
	const std::vector<cv::Mat> dot{cv::Mat(2, 2, CV_8UC1, cv::Scalar(255))};
	result = PackFootprints(dot, params, placements);
	EXPECT_EQ(result.numPacked, 1u);
	EXPECT_EQ(result.pageSizes.size(), 1u);
}

TEST(FootprintPacking, LeftOverOnlyWhenThePageHasNoPlace)
{
	FootprintPackParams params;
	params.blockSize = 1;
	params.maxPageSize = 4;
	params.sizeMultiple = 1;
	params.allowRotation = false;
	std::vector<FootprintPlacement> placements;
	// left halves, then right halves, all of one bounding size: two pages, a right
	// half taking the rows a left half found taken
	cv::Mat left(4, 4, CV_8UC1, cv::Scalar(0)), right(4, 4, CV_8UC1, cv::Scalar(0));
	left.colRange(0, 2).setTo(255);
	right.colRange(2, 4).setTo(255);
	const std::vector<cv::Mat> halves{left, left, right, right};
	FootprintPackResult result = PackFootprints(halves, params, placements);
	EXPECT_EQ(result.numPacked, 4u);
	EXPECT_EQ(result.pageSizes.size(), 2u);
	EXPECT_EQ(CountFootprintOverlaps(halves, result, placements), 0u);
	// a square footprint whose only place is rotated, on the rows the unrotated
	// search exhausted: an L of three texels takes the page's corner, the one texel
	// left fits the second mask turned only
	params.maxPageSize = 2;
	params.allowRotation = true;
	cv::Mat ell(2, 2, CV_8UC1, cv::Scalar(255)), dot(2, 2, CV_8UC1, cv::Scalar(0));
	ell.at<uint8_t>(1, 1) = 0;
	dot.at<uint8_t>(1, 0) = 255; // at (x=0, y=1); turned, at (1, 1)
	const std::vector<cv::Mat> square{ell, dot};
	result = PackFootprints(square, params, placements);
	EXPECT_EQ(result.numPacked, 2u);
	EXPECT_EQ(result.pageSizes.size(), 1u);
	EXPECT_FALSE(placements[0].rotated);
	EXPECT_TRUE(placements[1].rotated);
	EXPECT_EQ(CountFootprintOverlaps(square, result, placements), 0u);
}

} // namespace
} // namespace halfmesh
