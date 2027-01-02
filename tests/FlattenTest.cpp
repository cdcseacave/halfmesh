/*
* FlattenTest.cpp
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

// detail::FoldDiagnosis and detail::ChartFacesFold
#include "ChartFlattenCache.h"
#include "Corpus.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace halfmesh {
namespace {

// A flat grid of nx*ny quads: its isometric map is the identity.
Mesh MakeFlatGrid(int nx, int ny, float dx = 1.0f, float dy = 1.0f)
{
	Mesh m;
	auto idx = [&](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
	for (int j = 0; j <= ny; ++j)
		for (int i = 0; i <= nx; ++i)
			m.vertices.emplace_back(i * dx, j * dy, 0.0f);
	for (int j = 0; j < ny; ++j)
		for (int i = 0; i < nx; ++i) {
			m.faces.emplace_back(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1));
			m.faces.emplace_back(idx(i, j), idx(i + 1, j + 1), idx(i, j + 1));
		}
	return m;
}

// A grid bent into part of a cylinder: developable, so it unrolls with low distortion.
Mesh MakeBentStrip(int nx, int ny, float radius = 4.0f, float arc = 1.2f)
{
	Mesh m;
	auto idx = [&](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
	for (int j = 0; j <= ny; ++j)
		for (int i = 0; i <= nx; ++i) {
			const float a = arc * (static_cast<float>(i) / nx - 0.5f);
			const float x = radius * std::sin(a);
			const float z = radius * std::cos(a);
			const float y = static_cast<float>(j);
			m.vertices.emplace_back(x, y, z);
		}
	for (int j = 0; j < ny; ++j)
		for (int i = 0; i < nx; ++i) {
			m.faces.emplace_back(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1));
			m.faces.emplace_back(idx(i, j), idx(i + 1, j + 1), idx(i, j + 1));
		}
	return m;
}

struct DistortStats
{
	double maxSdEnergy = 0.0;
	double avgSdEnergy = 0.0; // area-weighted
	double edgeRatioCov = 0.0; // coefficient of variation of UV/3D edge length
	int flips = 0; // triangles without positive UV area
	bool allFinite = true;
};

// Symmetric-Dirichlet energy of the map of a 3-D triangle to its UV triangle
// (4 for an isometry).
double TriSymDir(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1,
                 const Eigen::Vector3d& p2, const Eigen::Vector2d& u0,
                 const Eigen::Vector2d& u1, const Eigen::Vector2d& u2,
                 double* area3d)
{
	const Eigen::Vector3d e1 = p1 - p0, e2 = p2 - p0;
	const Eigen::Vector3d nrm = e1.cross(e2);
	const double a3 = 0.5 * nrm.norm();
	if (area3d)
		*area3d = a3;
	if (a3 < 1e-14)
		return 4.0; // degenerate source — treat as ideal
	const double l1 = e1.norm();
	const Eigen::Vector3d xax = e1 / l1;
	Eigen::Vector3d yax = nrm.cross(xax);
	yax /= yax.norm();
	Eigen::Matrix2d Xr;
	Xr.col(0) = Eigen::Vector2d(l1, 0.0);
	Xr.col(1) = Eigen::Vector2d(e2.dot(xax), e2.dot(yax));
	Eigen::Matrix2d Uu;
	Uu.col(0) = u1 - u0;
	Uu.col(1) = u2 - u0;
	if (std::abs(Xr.determinant()) < 1e-18)
		return 4.0;
	const Eigen::Matrix2d J = Uu * Xr.inverse();
	Eigen::JacobiSVD<Eigen::Matrix2d> svd(J);
	double s0 = svd.singularValues()[0], s1 = svd.singularValues()[1];
	s0 = std::max(s0, 1e-9);
	s1 = std::max(s1, 1e-9);
	return s0 * s0 + s1 * s1 + 1.0 / (s0 * s0) + 1.0 / (s1 * s1);
}

DistortStats ComputeStats(const Mesh& m)
{
	DistortStats s;
	const size_t nf = m.faces.size();
	if (m.faceTexcoords.size() != nf * 3) {
		s.allFinite = false;
		return s;
	}
	double sumE = 0.0, sumA = 0.0;
	std::vector<double> ratios;
	ratios.reserve(nf * 3);
	for (size_t f = 0; f < nf; ++f) {
		Eigen::Vector3d p[3];
		Eigen::Vector2d u[3];
		for (int k = 0; k < 3; ++k) {
			p[k] = m.vertices[m.faces[f][k]].cast<double>();
			u[k] = m.faceTexcoords[f * 3 + k].cast<double>();
			if (!std::isfinite(u[k].x()) || !std::isfinite(u[k].y()))
				s.allFinite = false;
		}
		double a3 = 0.0;
		const double e = TriSymDir(p[0], p[1], p[2], u[0], u[1], u[2], &a3);
		s.maxSdEnergy = std::max(s.maxSdEnergy, e);
		sumE += a3 * e;
		sumA += a3;
		const double sa = (u[1].x() - u[0].x()) * (u[2].y() - u[0].y()) - (u[2].x() - u[0].x()) * (u[1].y() - u[0].y());
		if (sa <= 0.0)
			++s.flips;
		for (int k = 0; k < 3; ++k) {
			const double l3 = (p[(k + 1) % 3] - p[k]).norm();
			const double l2 = (u[(k + 1) % 3] - u[k]).norm();
			if (l3 > 1e-12)
				ratios.push_back(l2 / l3);
		}
	}
	s.avgSdEnergy = (sumA > 0.0) ? sumE / sumA : 0.0;
	if (!ratios.empty()) {
		double mean = 0.0;
		for (double r : ratios)
			mean += r;
		mean /= ratios.size();
		double var = 0.0;
		for (double r : ratios)
			var += (r - mean) * (r - mean);
		var /= ratios.size();
		s.edgeRatioCov = (mean > 1e-12) ? std::sqrt(var) / mean : 0.0;
	}
	return s;
}

TEST(Flatten, FlatGridIsIsometricAndFlipFree)
{
	for (const auto method : {ParametrizeParams::FlattenMethod::ARAP, ParametrizeParams::FlattenMethod::SLIM}) {
		SCOPED_TRACE(method == ParametrizeParams::FlattenMethod::ARAP ? "ARAP" : "SLIM");
		Mesh m = MakeFlatGrid(6, 6);
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		ParametrizeParams params;
		params.method = method;

		// segmented by the library
		EXPECT_GE(Parametrize(m, params), 1u);
		ASSERT_EQ(m.faceTexcoords.size(), m.faces.size() * 3);
		DistortStats s = ComputeStats(m);
		EXPECT_TRUE(s.allFinite);
		EXPECT_EQ(s.flips, 0);

		// as one chart, so that the isometry is global
		params.flattenIterations = 6;
		ParametrizeCharts(m, std::vector<unsigned>(m.faces.size(), 0u), 1u, params);
		s = ComputeStats(m);
		ASSERT_TRUE(s.allFinite);
		EXPECT_LT(s.maxSdEnergy, 4.05);
		EXPECT_LT(s.avgSdEnergy, 4.01);
		EXPECT_LT(s.edgeRatioCov, 0.02);
		EXPECT_EQ(s.flips, 0);
	}
}

TEST(Flatten, DevelopableStripFlipFreeWithLowDistortion)
{
	using Method = ParametrizeParams::FlattenMethod;
	using Init = ParametrizeParams::InitMethod;
	const struct
	{
		const char* name;
		Mesh mesh;
		Method method;
		Init init;
		unsigned iterations;
		bool segment; // else one chart
		double maxAvgSdEnergy;
	} cases[] = {
	    {"SLIM", MakeBentStrip(8, 4), Method::SLIM, Init::LSCM, 8, true, 4.5},
	    {"ARAP", MakeBentStrip(8, 4), Method::ARAP, Init::LSCM, 10, true, 6.0},
	    // mean-value Tutte weights are positive, so the init itself cannot fold
	    {"SLIM from Tutte", MakeBentStrip(16, 4, 5.0f, 2.0f), Method::SLIM, Init::Tutte, 5, false, 6.0},
	};
	for (const auto& c : cases) {
		SCOPED_TRACE(c.name);
		Mesh m = c.mesh;
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		ParametrizeParams params;
		params.method = c.method;
		params.initMethod = c.init;
		params.flattenIterations = c.iterations;
		std::vector<unsigned> fc(m.faces.size(), 0u);
		const unsigned n = c.segment ? SegmentCharts(m, params, fc) : 1u;
		ASSERT_GE(n, 1u);
		ParametrizeCharts(m, fc, n, params);

		const DistortStats s = ComputeStats(m);
		ASSERT_TRUE(s.allFinite);
		EXPECT_EQ(s.flips, 0);
		EXPECT_LT(s.avgSdEnergy, c.maxAvgSdEnergy);
	}
}

// A spherical cap of angle thmax: not developable, so one chart of it is distorted.
Mesh MakeSphericalCap(int nth, int nphi, float thmax)
{
	Mesh m;
	m.vertices.emplace_back(0.f, 0.f, 1.f); // pole
	for (int i = 1; i <= nth; ++i) {
		const float th = thmax * static_cast<float>(i) / static_cast<float>(nth);
		for (int j = 0; j < nphi; ++j) {
			const float ph = 2.f * static_cast<float>(M_PI) * static_cast<float>(j) / static_cast<float>(nphi);
			m.vertices.emplace_back(std::sin(th) * std::cos(ph),
			                        std::sin(th) * std::sin(ph), std::cos(th));
		}
	}
	auto ring = [&](int i, int j) {
		return static_cast<uint32_t>(1 + i * nphi + (j % nphi));
	};
	for (int j = 0; j < nphi; ++j)
		m.faces.emplace_back(0u, ring(0, j), ring(0, j + 1));
	for (int i = 0; i + 1 < nth; ++i)
		for (int j = 0; j < nphi; ++j) {
			m.faces.emplace_back(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1));
			m.faces.emplace_back(ring(i, j), ring(i + 1, j + 1), ring(i, j + 1));
		}
	return m;
}

int FloatFoldsNonSliver(const Mesh& m)
{
	const size_t nf = m.faces.size();
	std::vector<double> srcA(nf, 0.0);
	double totA = 0.0;
	for (size_t f = 0; f < nf; ++f) {
		const Eigen::Vector3d p0 = m.vertices[m.faces[f][0]].cast<double>();
		const Eigen::Vector3d p1 = m.vertices[m.faces[f][1]].cast<double>();
		const Eigen::Vector3d p2 = m.vertices[m.faces[f][2]].cast<double>();
		srcA[f] = 0.5 * (p1 - p0).cross(p2 - p0).norm();
		totA += srcA[f];
	}
	const double sliverA = (totA / std::max<size_t>(1, nf)) * 1e-6;
	int folds = 0;
	for (size_t f = 0; f < nf; ++f) {
		if (srcA[f] < sliverA)
			continue; // input-degenerate: orientation is float-quantization noise
		const Mesh::TexCoord& a = m.faceTexcoords[f * 3 + 0];
		const Mesh::TexCoord& b = m.faceTexcoords[f * 3 + 1];
		const Mesh::TexCoord& c = m.faceTexcoords[f * 3 + 2];
		const float sa = (b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y());
		if (sa <= 0.0f)
			++folds;
	}
	return folds;
}

// Jitter on a deep cap makes obtuse slivers, whose negative cotangent weights make
// the ARAP system indefinite. Both methods must still ship a map without folds: the
// repair of the segmentation relies on it.
TEST(Flatten, ObtuseSliversShipFlipFree)
{
	Mesh cap = MakeSphericalCap(10, 48, 2.9f);
	for (size_t i = 1; i < cap.vertices.size(); ++i) {
		auto& v = cap.vertices[i];
		v.x() += std::sin(37.f * static_cast<float>(i)) * 0.015f;
		v.y() += std::cos(57.f * static_cast<float>(i)) * 0.015f;
		v.normalize(); // stay on the sphere
	}
	for (const auto method : {ParametrizeParams::FlattenMethod::SLIM, ParametrizeParams::FlattenMethod::ARAP}) {
		const bool arap = method == ParametrizeParams::FlattenMethod::ARAP;
		SCOPED_TRACE(arap ? "ARAP" : "SLIM");
		Mesh m = cap;
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		ParametrizeParams params;
		params.method = method;
		params.initMethod = ParametrizeParams::InitMethod::Tutte;
		params.flattenIterations = 20;
		ParametrizeCharts(m, std::vector<unsigned>(m.faces.size(), 0u), 1u, params);
		const DistortStats s = ComputeStats(m);
		ASSERT_TRUE(s.allFinite);
		EXPECT_EQ(FloatFoldsNonSliver(m), 0);
		if (arap) // which exempts no sliver
			EXPECT_EQ(s.flips, 0);
	}
}

// A long bent strip with one zero-area triangle at its end.
Mesh MakeBentStripWithDegenTri()
{
	const int nx = 24, ny = 2;
	Mesh m = MakeBentStrip(nx, ny, 4.0f, 3.0f);
	// collapsing the top-right corner onto the vertex below keeps the chart a disk
	const uint32_t corner = static_cast<uint32_t>(ny * (nx + 1) + nx); // idx(nx, ny)
	const uint32_t below = static_cast<uint32_t>((ny - 1) * (nx + 1) + nx); // idx(nx, ny-1)
	m.vertices[corner] = m.vertices[below];
	return m;
}

// The zero-area triangle must neither make LSCM give up on the whole chart nor, its
// orientation being noise, veto every step of the SLIM line search.
TEST(Flatten, DegenerateTriangleSpoilsNeitherInitNorLineSearch)
{
	const Mesh base = MakeBentStripWithDegenTri();
	auto flattenAvg = [&](ParametrizeParams::InitMethod init, unsigned iterations) {
		Mesh m = base;
		m.ListHalfEdges();
		m.ComputeFaceNormals();
		ParametrizeParams params;
		params.method = ParametrizeParams::FlattenMethod::SLIM;
		params.initMethod = init;
		params.flattenIterations = iterations;
		ParametrizeCharts(m, std::vector<unsigned>(m.faces.size(), 0u), 1u, params);
		return ComputeStats(m).avgSdEnergy;
	};
	using Init = ParametrizeParams::InitMethod;

	EXPECT_LT(flattenAvg(Init::LSCM, 8), 4.3);
	// without iterations the raw inits ship: equal only if LSCM fell back to Tutte
	const double tutteRaw = flattenAvg(Init::Tutte, 0);
	EXPECT_NE(flattenAvg(Init::LSCM, 0), tutteRaw);
	EXPECT_LT(flattenAvg(Init::Tutte, 8), 0.5 * tutteRaw);
}

// The repair of the segmentation carves around the faces that made a chart fold.
TEST(Flatten, FoldDiagnosisReportsOffendingFaces)
{
	Mesh mesh = hmtest::corpus::SaddleFan();
	mesh.ListHalfEdges();
	std::vector<Mesh::FIndex> faces(mesh.faces.size());
	std::iota(faces.begin(), faces.end(), 0u);
	detail::FoldDiagnosis diag;
	// should the fan stop folding, raise its elevation
	ASSERT_TRUE(detail::ChartFacesFold(mesh, faces, ParametrizeParams(), nullptr, &diag));
	ASSERT_FALSE(diag.badFaces.empty());
	EXPECT_TRUE(std::is_sorted(diag.badFaces.begin(), diag.badFaces.end()));
	for (const Mesh::FIndex f : diag.badFaces)
		EXPECT_LT(f, mesh.faces.size());
}

// A spike of height h inside a flat skirt: any map of it stretches the apex, but with
// the boundary far away it does so without folding.
Mesh MakeSpike(int n, float h, float R = 3.f)
{
	Mesh m;
	m.vertices.emplace_back(0.f, 0.f, h); // 0 = apex
	for (int r = 0; r < 2; ++r) {
		const float rad = (r == 0) ? 1.f : R;
		for (int i = 0; i < n; ++i) {
			const float a = 2.f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(n);
			m.vertices.emplace_back(rad * std::cos(a), rad * std::sin(a), 0.f);
		}
	}
	const auto V = [&](int r, int i) { return static_cast<uint32_t>(1 + r * n + (i % n)); };
	for (int i = 0; i < n; ++i)
		m.faces.emplace_back(0u, V(0, i), V(0, i + 1));
	for (int i = 0; i < n; ++i) {
		m.faces.emplace_back(V(0, i), V(1, i), V(1, i + 1));
		m.faces.emplace_back(V(0, i), V(1, i + 1), V(0, i + 1));
	}
	return m;
}

// Whether the segmentation has to split the whole mesh as one chart.
bool Folds(const Mesh& mesh, float maxUvDistortion)
{
	std::vector<Mesh::FIndex> faces(mesh.faces.size());
	std::iota(faces.begin(), faces.end(), 0u);
	ParametrizeParams params;
	params.developableMaxUvDistortion = maxUvDistortion;
	return detail::ChartFacesFold(mesh, faces, params);
}

// A map without folds can still be stretched past any use, so with no budget set (0)
// an internal bar applies.
TEST(Flatten, DistortionBudgetAndShipBar)
{
	Mesh sharp = MakeSpike(24, 30.f);
	sharp.ListHalfEdges();
	EXPECT_TRUE(Folds(sharp, 0.f));
	EXPECT_FALSE(Folds(sharp, 1e9f)); // only the bar rejects it

	Mesh mild = MakeSpike(24, 12.f);
	mild.ListHalfEdges();
	ASSERT_FALSE(Folds(mild, 0.f));
	EXPECT_TRUE(Folds(mild, 4.4f));
	// no map gets below 4: such a budget would split down to single triangles, so the
	// bar applies instead
	for (const float tau : {0.5f, 1.f, 4.f}) {
		SCOPED_TRACE(tau);
		EXPECT_FALSE(Folds(mild, tau));
	}
	EXPECT_TRUE(Folds(mild, 4.001f));
}

} // namespace
} // namespace halfmesh
