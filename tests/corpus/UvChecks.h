/*
* UvChecks.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// tests/corpus/UvChecks.h — checks of a chart's map and of a packed atlas shared by
// the UV suites. Header-only.
// Namespace: hmtest::checks
#pragma once

#include <halfmesh/AtlasCharting.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Util/Raster.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace hmtest {
namespace checks {

inline std::vector<std::vector<halfmesh::Mesh::FIndex>> FacesOfCharts(const std::vector<unsigned>& faceChart, unsigned numCharts)
{
	std::vector<std::vector<halfmesh::Mesh::FIndex>> faces(numCharts);
	for (size_t f = 0; f < faceChart.size(); ++f)
		faces[faceChart[f]].push_back(static_cast<halfmesh::Mesh::FIndex>(f));
	return faces;
}

// Folds: per chart, the smaller of its counts of faces with positive and with
// negative UV area (a flip-free chart has one sign).
inline int CountFolds(const halfmesh::Mesh& m, const std::vector<unsigned>& faceChart, unsigned numCharts)
{
	std::vector<int> pos(numCharts, 0), neg(numCharts, 0);
	for (size_t f = 0; f < m.faces.size(); ++f) {
		const Eigen::Vector2d a = m.faceTexcoords[f * 3 + 0].cast<double>(), b = m.faceTexcoords[f * 3 + 1].cast<double>(), c = m.faceTexcoords[f * 3 + 2].cast<double>();
		const double area = (b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y());
		pos[faceChart[f]] += area > 0.0;
		neg[faceChart[f]] += area < 0.0;
	}
	int folds = 0;
	for (unsigned c = 0; c < numCharts; ++c)
		folds += std::min(pos[c], neg[c]);
	return folds;
}

// Texels of a grid over the chart's map that it covers more than once, sampled at
// the strict interior of its triangles (independent of the library's rasterizer): a
// flip-free chart can still fold back over itself. A face without area in the input
// is left out, as in the library: where it lands is noise. `coveredOut` takes the
// texels covered.
inline int ChartOverlapTexels(const halfmesh::Mesh& m, const std::vector<halfmesh::Mesh::FIndex>& faces, int grid, long* coveredOut = nullptr)
{
	double minX = std::numeric_limits<double>::max(), minY = minX;
	double maxX = std::numeric_limits<double>::lowest(), maxY = maxX;
	double totArea = 0.0;
	for (const halfmesh::Mesh::FIndex f : faces) {
		totArea += 0.5 * static_cast<double>(m.ComputeFaceDoubleArea(f));
		for (int k = 0; k < 3; ++k) {
			const halfmesh::Mesh::TexCoord& t = m.faceTexcoords[f * 3 + k];
			minX = std::min<double>(minX, t.x());
			minY = std::min<double>(minY, t.y());
			maxX = std::max<double>(maxX, t.x());
			maxY = std::max<double>(maxY, t.y());
		}
	}
	const double epsArea = (totArea / static_cast<double>(faces.size())) * 1e-6;
	const double w = maxX - minX, h = maxY - minY;
	if (!(w > 0.0) || !(h > 0.0))
		return 0;
	const double scale = grid / std::max(w, h);
	const int W = std::max(1, static_cast<int>(std::ceil(w * scale)));
	const int H = std::max(1, static_cast<int>(std::ceil(h * scale)));
	std::vector<uint8_t> cover(static_cast<size_t>(W) * H, 0);
	int overlaps = 0;
	long covered = 0;
	for (const halfmesh::Mesh::FIndex f : faces) {
		if (0.5 * static_cast<double>(m.ComputeFaceDoubleArea(f)) < epsArea)
			continue;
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
					continue;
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

// Texels (centre rule) claimed by two different charts of the same page: the
// overlap check that holds for footprint packing, where bounding rects may
// interleave but the charts themselves (plus their gutters) never touch.
inline unsigned CountChartTexelConflicts(const halfmesh::Mesh& mesh, const halfmesh::AtlasResult& res)
{
	std::vector<cv::Mat_<int>> owner;
	for (unsigned p = 0; p < res.numPages; ++p)
		owner.emplace_back(static_cast<int>(res.height), static_cast<int>(res.width), -1);
	unsigned conflicts = 0;
	for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
		const unsigned c = res.faceChart[fi];
		if (c >= res.chartPage.size())
			continue;
		cv::Mat_<int>& page = owner[res.chartPage[c]];
		Eigen::Vector2f t[3];
		for (int k = 0; k < 3; ++k)
			t[k] = Eigen::Vector2f(mesh.faceTexcoords[fi * 3 + k].x() * res.width, mesh.faceTexcoords[fi * 3 + k].y() * res.height);
		halfmesh::RasterizeTriangleBary<float>(t[0], t[1], t[2], page.cols, page.rows, [&](int x, int y, const Eigen::Vector3f&) {
			int& o = page(y, x);
			if (o >= 0 && o != static_cast<int>(c))
				++conflicts;
			o = static_cast<int>(c);
		});
	}
	return conflicts;
}

// The footprint contract from the final UVs: a chart owns every texel its UV
// triangles overlap (8x8 supersampled at the texel-centre convention) grown by
// its `gutter`, so two charts' texels must be more than 2*gutter texels apart.
// Returns the texels that have another chart's texel that close.
inline size_t CountGutterViolations(const halfmesh::Mesh& mesh, const halfmesh::AtlasResult& res, int gutter)
{
	constexpr int S = 8;
	std::vector<cv::Mat_<int>> owner;
	for (unsigned p = 0; p < res.numPages; ++p)
		owner.emplace_back(static_cast<int>(res.height), static_cast<int>(res.width), -1);
	for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
		const int c = static_cast<int>(res.faceChart[fi]);
		cv::Mat_<int>& page = owner[res.chartPage[c]];
		Eigen::Vector2d t[3];
		for (int k = 0; k < 3; ++k)
			t[k] = Eigen::Vector2d(mesh.faceTexcoords[fi * 3 + k].x() * res.width * S - .5, mesh.faceTexcoords[fi * 3 + k].y() * res.height * S - .5);
		halfmesh::RasterizeTriangleBary<double>(t[0], t[1], t[2], page.cols * S, page.rows * S, [&](int x, int y, const Eigen::Vector3d&) {
			int& o = page(y / S, x / S);
			o = o < 0 || o == c ? c : std::numeric_limits<int>::max(); // max: shared by two charts
		});
	}
	size_t violations = 0;
	for (const cv::Mat_<int>& page : owner)
		for (int y = 0; y < page.rows; ++y)
			for (int x = 0; x < page.cols; ++x) {
				const int o = page(y, x);
				bool close = o == std::numeric_limits<int>::max();
				for (int v = std::max(0, y - 2 * gutter); o >= 0 && !close && v <= std::min(page.rows - 1, y + 2 * gutter); ++v)
					for (int u = std::max(0, x - 2 * gutter); !close && u <= std::min(page.cols - 1, x + 2 * gutter); ++u)
						close = page(v, u) >= 0 && page(v, u) != o;
				violations += close;
			}
	return violations;
}

} // namespace checks
} // namespace hmtest
