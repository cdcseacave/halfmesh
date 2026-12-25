/*
* MeshRemesh.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// RemeshData and TestHausdorff are placed in an anonymous namespace inside
// namespace halfmesh to hide them from other TUs.

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/TriangleBVH.h>
#include <halfmesh/Util/Loop.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Log.h>
#include <halfmesh/Util/Maths.h>
#include <halfmesh/Util/Geometry.h>
#include <halfmesh/Util/Accumulator.h>
#include <halfmesh/Types.h>

#include "MeshRemeshShared.h"
#include "ParallelFor.h"

#include <optional>
#include <unordered_map>
#include <vector>
#include <tuple>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <BS_thread_pool.hpp>
#ifdef HALFMESH_TEST_HOOKS
	#include <chrono>
#endif

namespace halfmesh {
namespace {

// Triangle shape-quality measures are shared with the hole-filler.
using detail::TriangleQuality;
using detail::TriangleQualityRadii;

// Pool-backed parallel-for (see src/ParallelFor.h).
using detail::ParallelForPool;

// ---------------------------------------------------------------------------
// TestHausdorff
// Return true iff every vertex in `vertices` is within `maxDist` of the
// original surface (via the BVH).  If newNormal != NULL also check the normal
// alignment of the nearest face with *newNormal (cosine >= 0.7).
//
// The query is TOLERANCE-BOUNDED: the search radius is seeded with maxDist so
// branch-and-bound prunes every subtree farther than the tolerance from the
// root, instead of resolving the exact global nearest and only then comparing.
// The bound is nudged up by one ULP (nextafter towards +inf) so a surface point
// at EXACTLY maxDist is still found and passes the strict `dist > maxDist`
// reject below — keeping the accept/reject decision identical to the old
// unbounded query while touching far fewer nodes.
// ---------------------------------------------------------------------------
bool TestHausdorff(const TriangleBVH& bvh,
                   const std::vector<Mesh::Vertex>& vertices,
                   Mesh::Type maxDist,
                   const Mesh::Vertex* newNormal = nullptr)
{
	const Mesh::Type searchRadius =
	    std::nextafter(maxDist, std::numeric_limits<Mesh::Type>::infinity());
	for (const Mesh::Vertex& vertex : vertices) {
		const TriangleBVH::NearestNeighbor nn = bvh.NearestPoint(vertex, searchRadius);
		if (!nn.IsValid())
			return false;
		if (nn.dist > maxDist)
			return false;
		if (newNormal != nullptr) {
			// Compare the COSINE of the angle between the new and nearest-original
			// face normals against 0.7 (== cos 45deg), not the raw dot: both normals
			// are unnormalized cross products whose magnitudes carry twice the face
			// area, so a raw dot scales with area^2 and makes the gate scale-dependent
			// (rejects every collapse on small meshes, never fires on large ones).
			// Zero-norm guard mirrors CheckFacesAfterCollapse.
			const Mesh::Vertex faceNormal = bvh.GetMesh().ComputeFaceNormal(nn.idxFace);
			const Mesh::Type normSq = newNormal->squaredNorm() * faceNormal.squaredNorm();
			if (normSq <= Mesh::Type(0) || newNormal->dot(faceNormal) / std::sqrt(normSq) < Mesh::Type(0.7))
				return false;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// RemeshData
// Internal helper that drives all remeshing passes.
// ---------------------------------------------------------------------------
class RemeshData
{
	public:
	RemeshData(Mesh& _mesh, Mesh::RemeshParams& _params) :
	    originalMesh(StripToGeometry(_mesh)),
	    mesh(_mesh),
	    m(mesh.halfMesh),
	    params(_params),
	    bvh(originalMesh) {}

	void TagFeatures();
	void RetagCreases();
	void ClassifyFeatureVertices();
	void BuildSizingField();
	void AdoptSizingField(); // fold params.vertexSizing into the sizing field, keeping the finer target
	unsigned SplitLongEdges();
	unsigned CollapseShortEdges();
	unsigned ImproveValence();
	void VertexCoordLaplacian(int iterations = 1,
	                          Mesh::Type delta = 0.2f,
	                          bool cotangentCheck = false);
	void TangentialSmoothing(int iterations, Mesh::Type delta);
	void ProjectVerticesToSurface();
#ifdef HALFMESH_TEST_HOOKS
	unsigned CountFeatureVertices();
#endif

	private:
	bool CheckVertexCanMoveOnCollapse(HalfMesh::HIndex iHe, bool relaxed);
	bool CheckFacesAfterCollapse(HalfMesh::HIndex iHe,
	                             const TPoint3<Mesh::Type>& newPos,
	                             bool relaxed);
	bool MergeLockedVertices(HalfMesh::HIndex iHe, Mesh::Vertex& newPos) const;
	bool CheckCollapseFacesAroundFirstVertex(HalfMesh::HIndex iHe,
	                                         Mesh::Vertex& newPos,
	                                         unsigned relaxed);
	bool TestEdgeCollapse(HalfMesh::HIndex iHe,
	                      Mesh::Vertex& newPos,
	                      bool relaxed = false);
	Mesh::VIndex IdealValence(Mesh::VIndex iV);
	bool TestEdgeFlip(const HalfMesh::HIndex iHe, float cosAngleNormals);
	// Per-edge length thresholds: the scalar bounds unless a sizing field is
	// active, in which case they follow it (PMP is_too_long/short).
	// the geometric deviation the remesh may introduce (adaptive sizing, crease merging)
	Mesh::Type ApproxError() const { return params.approxError > 0 ? params.approxError : params.edgeMinLength * Mesh::Type(0.1); }
	Mesh::Type SplitThreshold(Mesh::VIndex a, Mesh::VIndex b) const;
	Mesh::Type CollapseThreshold(Mesh::VIndex a, Mesh::VIndex b) const;

	// The BVH/Hausdorff gate only ever reads vertices+faces of the immutable
	// input, so the reference copy strips the (largest) half-edge connectivity
	// and the per-face texcoords: geometry is byte-identical, peak RAM is not.
	static Mesh StripToGeometry(const Mesh& src)
	{
		Mesh geo;
		geo.vertices = src.vertices;
		if (src.halfMesh.Empty()) {
			geo.faces = src.faces;
		} else {
			geo.faces.reserve(src.halfMesh.FSize());
			for (Mesh::FIndex face = 0; face < src.halfMesh.FSize(); ++face)
				geo.faces.emplace_back(src.halfMesh.F(face));
		}
		return geo;
	}

	// ---- inline mark/selection helpers (verbatim from original) ----
	void ResetVertexMarkDirty() { ++vMarkDirty; }
	void VertexMarkDirty(size_t i) { vSelectionDirty[i] = vMarkDirty; }
	bool IsVertexMarkedDirty(size_t i) const { return vSelectionDirty[i] == vMarkDirty; }

	struct FaceShape
	{
		Mesh::Vertex normal; // unnormalized
		bool wellShaped; // enough for the normal to be trusted
	};
	FaceShape ShapeOf(HalfMesh::FIndex f) const;
	bool IsSharp(const FaceShape& a, const FaceShape& b) const;
	void TagConePoints();

	// a feature edge is a mesh boundary or an input crease
	bool IsFeatureEdge(HalfMesh::EIndex e) const { return eCrease[e] != 0 || m.EIsBoundary(e); }
	bool IsFeature(HalfMesh::HIndex iHe) const { return IsFeatureEdge(m.HeEdge(iHe)); }

	private:
	const Mesh originalMesh;
	Mesh& mesh;
	HalfMesh& m;
	Mesh::RemeshParams& params;
	const TriangleBVH bvh; // over originalMesh; faster than the kd-tree for the gate/projection queries
	BS::light_thread_pool pool; // persistent worker pool for the whole remesh stage
	std::vector<Mesh::FIndex> projectHint; // per-vertex last nearest face (ProjectVerticesToSurface warm start; empty until first projection)
	std::vector<uint8_t> vSelectionDirty; // dirty flag per vertex
	std::vector<uint8_t> eInputCrease; // per edge: on a crease of the input (TagFeatures), carried through split/collapse, dropped by a flip
	std::vector<uint8_t> eCrease; // per edge: an input crease still sharp on the current surface (RetagCreases)
	Mesh creaseMesh; // the input creases as degenerate (a, b, b) triangles: where crease vertices project to
	std::optional<TriangleBVH> creaseBvh; // over creaseMesh; empty when the input has no crease
	std::vector<uint8_t> vCone; // per vertex: a cone point of the input (TagConePoints), carried through split/collapse
	std::vector<uint32_t> vFeatureDegree; // # incident feature edges per vertex (ClassifyFeatureVertices)
	std::vector<std::vector<Mesh::VIndex>> vFeatureNbrs; // feature-edge neighbours per vertex
	std::vector<float> sizing; // per-vertex target edge length (curvature and/or params.vertexSizing; empty if neither)
	uint8_t vMarkDirty; // current "dirty" sentinel
};

// ---------------------------------------------------------------------------
// Feature predicates
// Two faces meet sharply when their normals diverge past the crease angle without
// folding back onto each other, and both are shaped well enough for a normal to be
// trusted.
// ---------------------------------------------------------------------------
RemeshData::FaceShape RemeshData::ShapeOf(HalfMesh::FIndex f) const
{
	const Mesh::Face face = m.F(f);
	const Mesh::Type quality = TriangleQualityRadii(mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]]);
	return {mesh.ComputeFaceNormal(face), quality > Mesh::Type(0.0001)};
}

bool RemeshData::IsSharp(const FaceShape& a, const FaceShape& b) const
{
	const Mesh::Type cosMaxAngle = -0.98f;
	const Mesh::Type normSq = a.normal.squaredNorm() * b.normal.squaredNorm();
	if (!a.wellShaped || !b.wellShaped || normSq <= 0)
		return false;
	const Mesh::Type cosAngle = a.normal.dot(b.normal) / std::sqrt(normSq);
	return cosAngle <= params.thCreaseCosAngle && cosAngle >= cosMaxAngle;
}

// ---------------------------------------------------------------------------
// TagFeatures
// Mark the features of the INPUT surface: its creases and cone points. Run once,
// before any pass; split and collapse carry the marks, and a flip, which never
// touches a feature edge, drops the mark of a crease that has flattened. Deriving
// them from the partially remeshed surface instead would read a coarse
// approximation of a smooth curved region as creases and pin its vertices for good.
// ---------------------------------------------------------------------------
void RemeshData::TagFeatures()
{
	std::vector<FaceShape> shapes(m.FSize());
	ParallelForPool(pool, shapes.size(), [&](std::size_t f) { shapes[f] = ShapeOf(static_cast<HalfMesh::FIndex>(f)); });
	eInputCrease.assign(m.ESize(), 0);
	ParallelForPool(pool, m.ESize(), [&](std::size_t e) {
		const HalfMesh::EIndex iE = static_cast<HalfMesh::EIndex>(e);
		if (m.EIsBoundary(iE))
			return;
		const auto [fa, fb] = m.EAdjacentFaceIndices(iE);
		eInputCrease[e] = IsSharp(shapes[fa], shapes[fb]);
	});
	eCrease = eInputCrease;
	TagConePoints();
	// A vertex on a curved crease that a collapse or split moved off it projects
	// back onto the crease, not merely onto one of the two sheets meeting there,
	// else the crease drifts a little inside the surface each iteration.
	std::vector<Mesh::VIndex> creaseVertex(mesh.vertices.size(), math::NO_ID);
	const auto addCreaseVertex = [&](Mesh::VIndex v) {
		if (creaseVertex[v] == math::NO_ID) {
			creaseVertex[v] = static_cast<Mesh::VIndex>(creaseMesh.vertices.size());
			creaseMesh.vertices.push_back(mesh.vertices[v]);
		}
		return creaseVertex[v];
	};
	for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e) {
		if (!eInputCrease[e])
			continue;
		const Mesh::VIndex a = addCreaseVertex(m.HeTailVertex(m.EHalfedge(e)));
		const Mesh::VIndex b = addCreaseVertex(m.HeHeadVertex(m.EHalfedge(e)));
		creaseMesh.faces.emplace_back(a, b, b);
	}
	if (!creaseMesh.faces.empty())
		creaseBvh.emplace(creaseMesh);
}

// ---------------------------------------------------------------------------
// TagConePoints
// A cone point is an input vertex off every crease where the surface still comes
// to a point at the target scale: the tip of a finely tessellated cone, none of
// whose edges bends enough to be a crease. Its angle defect (2pi minus its corner
// angles) exceeds that of a circular cone whose normals span the crease angle, and
// by Gauss-Bonnet the vertices within one target edge length do not cancel it, as
// they do around a bump or scan noise (total curvature ~0 over the bump).
// ---------------------------------------------------------------------------
void RemeshData::TagConePoints()
{
	const size_t nv = mesh.vertices.size();
	std::vector<Mesh::Type> defect(nv, 0);
	ParallelForPool(pool, nv, [&](std::size_t i) {
		const Mesh::VIndex v = static_cast<Mesh::VIndex>(i);
		if (m.VIsBoundary(v))
			return; // a boundary vertex bends the rim, not the surface
		Mesh::Type angles = 0;
		for (const HalfMesh::HIndex iHe : m.VOutgoingHalfedges(v)) {
			const Mesh::Vertex e0 = mesh.vertices[m.HeHeadVertex(iHe)] - mesh.vertices[v];
			const Mesh::Vertex e1 = mesh.vertices[m.HeTailVertex(m.HePrev(iHe))] - mesh.vertices[v];
			const Mesh::Type norms = std::sqrt(e0.squaredNorm() * e1.squaredNorm());
			if (norms > 0)
				angles += std::acos(CLAMP(e0.dot(e1) / norms, Mesh::Type(-1), Mesh::Type(1)));
		}
		defect[i] = Mesh::Type(2 * M_PI) - angles;
	});
	// cone of half-angle a: normals span pi - 2a, defect 2pi (1 - sin a)
	const Mesh::Type minDefect = Mesh::Type(2 * M_PI) * (1 - std::sqrt((1 + params.thCreaseCosAngle) / 2));
	const Mesh::Type radius = params.edgeMaxLength * Mesh::Type(0.75); // target edge length
	const unsigned maxDisk = 256; // vertices; bounds the cost when the input is far finer
	vCone.assign(nv, 0);
	std::vector<uint8_t> onCrease(nv, 0);
	for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e)
		if (eInputCrease[e])
			onCrease[m.HeTailVertex(m.EHalfedge(e))] = onCrease[m.HeHeadVertex(m.EHalfedge(e))] = 1;
	std::vector<Mesh::VIndex> disk;
	std::vector<uint32_t> visited(nv, 0);
	uint32_t stamp = 0;
	for (Mesh::VIndex v = 0; v < nv; ++v) {
		if (onCrease[v] || !(std::abs(defect[v]) > minDefect))
			continue;
		// net defect of the vertices within one target edge length (breadth-first)
		++stamp;
		disk.assign(1, v);
		visited[v] = stamp;
		Mesh::Type net = 0;
		for (std::size_t k = 0; k < disk.size(); ++k) {
			net += defect[disk[k]];
			for (const Mesh::VIndex w : m.VAdjacentVertices(disk[k])) {
				if (visited[w] == stamp || disk.size() >= maxDisk || (mesh.vertices[w] - mesh.vertices[v]).squaredNorm() > radius * radius)
					continue;
				visited[w] = stamp;
				disk.push_back(w);
			}
		}
		vCone[v] = net * defect[v] > 0 && std::abs(net) > Mesh::Type(0.5) * std::abs(defect[v]);
	}
}

// ---------------------------------------------------------------------------
// RetagCreases
// The creases acting in the next passes. An input crease acts while it is still
// sharp on the current surface: an isolated one flattens out as the faces around
// it coarsen and stops pinning vertices. Creases crowded into a network lock each
// other's vertices (CheckVertexCanMoveOnCollapse), never coarsen, and stay.
// Any other current edge sharper than the crease angle is a crease only if the
// INPUT has a feature there at the target scale L: its normals, sampled L/4 to
// either side of the edge, turn past the crease angle, and that turn is
// concentrated (a fillet or rounded ridge far narrower than L), not spread out
// as on a smooth curved surface, where the turn over L/4 is half that over L/2.
// So a coarse approximation of a smooth region never becomes a crease.
// ---------------------------------------------------------------------------
void RemeshData::RetagCreases()
{
	ASSERT(eInputCrease.size() == m.ESize());
	const auto angle = [](const Mesh::Vertex& a, const Mesh::Vertex& b) {
		const Mesh::Type n = std::sqrt(a.squaredNorm() * b.squaredNorm());
		return n > 0 ? std::acos(CLAMP(a.dot(b) / n, Mesh::Type(-1), Mesh::Type(1))) : Mesh::Type(0);
	};
	const Mesh::Type creaseAngle = std::acos(CLAMP(params.thCreaseCosAngle, -1.f, 1.f));
	const auto inputNormalAt = [&](const Mesh::Vertex& p, Mesh::VIndex near) {
		const Mesh::FIndex hint = near < projectHint.size() ? projectHint[near] : math::NO_ID;
		const TriangleBVH::NearestNeighbor nn = bvh.NearestPoint(p, std::numeric_limits<Mesh::Type>::max(), hint);
		return nn.IsValid() ? originalMesh.ComputeFaceNormal(nn.idxFace) : Mesh::Vertex(Mesh::Vertex::Zero());
	};
	ParallelForPool(pool, m.ESize(), [&](std::size_t e) {
		const HalfMesh::EIndex iE = static_cast<HalfMesh::EIndex>(e);
		eCrease[e] = 0;
		if (m.EIsBoundary(iE))
			return;
		const auto [fa, fb] = m.EAdjacentFaceIndices(iE);
		if (!IsSharp(ShapeOf(fa), ShapeOf(fb)))
			return;
		if (eInputCrease[e]) {
			eCrease[e] = 1;
			return;
		}
		const HalfMesh::HIndex iHe = m.EHalfedge(iE);
		const Mesh::VIndex a = m.HeTailVertex(iHe), b = m.HeHeadVertex(iHe);
		const Mesh::VIndex c = m.HeVertex(m.HePrev(iHe)), d = m.HeVertex(m.HePrev(m.HeTwin(iHe)));
		const Mesh::Vertex mid = (mesh.vertices[a] + mesh.vertices[b]) * Mesh::Type(0.5);
		const Mesh::Vertex t = (mesh.vertices[b] - mesh.vertices[a]).normalized();
		const auto across = [&](Mesh::VIndex v) { // unit direction from the edge into the face of v
			const Mesh::Vertex u = mesh.vertices[v] - mid;
			return Mesh::Vertex(u - t * t.dot(u)).normalized();
		};
		const Mesh::Vertex uc = across(c), ud = across(d);
		const Mesh::Type L = sizing.empty() ? params.edgeMaxLength * Mesh::Type(0.75) : std::min(sizing[a], sizing[b]);
		const Mesh::Type w = Mesh::Type(0.25) * L;
		const Mesh::Type nearTurn = angle(inputNormalAt(mid + uc * w, c), inputNormalAt(mid + ud * w, d));
		if (!(nearTurn >= creaseAngle))
			return;
		const Mesh::Type farTurn = angle(inputNormalAt(mid + uc * (2 * w), c), inputNormalAt(mid + ud * (2 * w), d));
		eCrease[e] = nearTurn > Mesh::Type(0.75) * farTurn; // concentrated ~1, spread 0.5
	});
}

// ---------------------------------------------------------------------------
// ClassifyFeatureVertices
// From the feature edges (boundary + TagFeatures) derive, per vertex,
// the number of incident feature edges and the feature-edge neighbours.  Drives
// PMP-style corner locking and 1D crease sliding: a vertex with exactly two
// feature edges lies on a smooth feature curve (it may slide along it), while
// any other non-zero count is a corner / junction / endpoint (fully locked).
// ---------------------------------------------------------------------------
void RemeshData::ClassifyFeatureVertices()
{
	vFeatureDegree.assign(mesh.vertices.size(), 0);
	vFeatureNbrs.assign(mesh.vertices.size(), {});
	for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e) {
		if (!IsFeatureEdge(e))
			continue;
		const Mesh::VIndex a = m.HeTailVertex(m.EHalfedge(e));
		const Mesh::VIndex b = m.HeHeadVertex(m.EHalfedge(e));
		++vFeatureDegree[a];
		++vFeatureDegree[b];
		vFeatureNbrs[a].push_back(b);
		vFeatureNbrs[b].push_back(a);
	}
}

// ---------------------------------------------------------------------------
// BuildSizingField
// Curvature-adaptive per-vertex target edge length (PMP adaptive remeshing).
// Computed once on the input mesh; carried through split (midpoint average) and
// collapse (compaction).  High-curvature vertices get a shorter target, flat
// ones a longer target, each clamped to [min,max]_adaptive_mult * L.
// ---------------------------------------------------------------------------
void RemeshData::BuildSizingField()
{
	const size_t nv = mesh.vertices.size();
	// Discrete cotangent Laplace-Beltrami of the positions -> mean-curvature mag,
	// plus per-vertex angle-defect Gaussian curvature (accumulated in the same
	// face loop) so the sizing field can use the MAX absolute principal curvature
	// kappaMax = |H| + sqrt(max(0, H^2 - K)) (Dunyach/PMP), not |H| alone. Using
	// |H| alone over-coarsens saddles (kappa1 ~ -kappa2 => H ~ 0) and developable
	// regions (cylinder: |H| = 1/2r halves the true kappaMax = 1/r).
	std::vector<Mesh::Vertex> lap(nv, Mesh::Vertex::Zero());
	std::vector<Mesh::Type> area(nv, 0);
	std::vector<Mesh::Type> angleSum(nv, 0); // sum of incident triangle corner angles
	auto cot = [](const Mesh::Vertex& a, const Mesh::Vertex& b, const Mesh::Vertex& c) {
		// cotangent of the angle at vertex a (between a->b and a->c)
		const Mesh::Vertex e1 = b - a;
		const Mesh::Vertex e2 = c - a;
		const Mesh::Type cr = e1.cross(e2).norm();
		return cr > 0 ? e1.dot(e2) / cr : Mesh::Type(0);
	};
	auto cornerAngle = [](const Mesh::Vertex& a, const Mesh::Vertex& b, const Mesh::Vertex& c) {
		// interior angle at vertex a (between a->b and a->c), 0 if degenerate
		const Mesh::Vertex e1 = b - a;
		const Mesh::Vertex e2 = c - a;
		const Mesh::Type n = std::sqrt(e1.squaredNorm() * e2.squaredNorm());
		if (n <= 0)
			return Mesh::Type(0);
		return std::acos(CLAMP(e1.dot(e2) / n, Mesh::Type(-1), Mesh::Type(1)));
	};
	FOREACHRAWIDX (HalfMesh::FIndex, idxFace, m.FSize()) {
		const Mesh::Face f = m.F(idxFace);
		const Mesh::Vertex& p0 = mesh.vertices[f[0]];
		const Mesh::Vertex& p1 = mesh.vertices[f[1]];
		const Mesh::Vertex& p2 = mesh.vertices[f[2]];
		const Mesh::Type thirdArea = mesh.ComputeFaceDoubleArea(f) * Mesh::Type(0.5) / Mesh::Type(3);
		area[f[0]] += thirdArea;
		area[f[1]] += thirdArea;
		area[f[2]] += thirdArea;
		angleSum[f[0]] += cornerAngle(p0, p1, p2);
		angleSum[f[1]] += cornerAngle(p1, p2, p0);
		angleSum[f[2]] += cornerAngle(p2, p0, p1);
		const Mesh::Type c0 = cot(p0, p1, p2); // weight for opposite edge (1,2)
		const Mesh::Type c1 = cot(p1, p2, p0); // weight for opposite edge (2,0)
		const Mesh::Type c2 = cot(p2, p0, p1); // weight for opposite edge (0,1)
		lap[f[1]] += c0 * (p2 - p1);
		lap[f[2]] += c0 * (p1 - p2);
		lap[f[2]] += c1 * (p0 - p2);
		lap[f[0]] += c1 * (p2 - p0);
		lap[f[0]] += c2 * (p1 - p0);
		lap[f[1]] += c2 * (p0 - p1);
	}
	const Mesh::Type L = params.edgeMaxLength * Mesh::Type(0.75); // SetEdgeLength: edge_max = 4/3 L
	const Mesh::Type lo = L * params.minAdaptiveMult;
	const Mesh::Type hi = L * params.maxAdaptiveMult;
	const Mesh::Type e = ApproxError();
	const Mesh::Type eps = std::numeric_limits<Mesh::Type>::epsilon();
	sizing.assign(nv, hi);
	for (size_t v = 0; v < nv; ++v) {
		if (area[v] <= 0)
			continue; // isolated / degenerate -> coarsest
		const Mesh::Type H = lap[v].norm() / (Mesh::Type(4) * area[v]); // |mean curvature|
		// Angle-defect Gaussian curvature. Reference total angle is 2*pi at an
		// interior vertex and pi at a boundary vertex (a boundary vertex spans only
		// a half-disk); using 2*pi there would give a spurious positive K that the
		// max(0, H^2-K) clamp silently neutralises, delivering no boundary gain.
		const Mesh::Type ref = m.VIsBoundary(static_cast<Mesh::VIndex>(v))
		                           ? static_cast<Mesh::Type>(M_PI)
		                           : static_cast<Mesh::Type>(2 * M_PI);
		const Mesh::Type K = (ref - angleSum[v]) / area[v];
		// Max absolute principal curvature (Dunyach/PMP): kappa1,2 = H +/- sqrt(H^2-K).
		const Mesh::Type kappaMax = H + std::sqrt(std::max(Mesh::Type(0), H * H - K));
		const Mesh::Type r = Mesh::Type(1) / std::max(kappaMax, eps);
		Mesh::Type h = (e < r) ? std::sqrt(Mesh::Type(6) * e * r - Mesh::Type(3) * e * e)
		                       : Mesh::Type(3) * e / std::sqrt(Mesh::Type(3));
		sizing[v] = std::min(std::max(h, lo), hi);
	}
	// Smooth the field over the one-ring (2 passes, uniform) so target sizes vary
	// gradually; values stay within [lo,hi].
	for (int it = 0; it < 2; ++it) {
		std::vector<Mesh::Type> acc(nv, 0);
		std::vector<int> cnt(nv, 0);
		FOREACHRAWIDX (HalfMesh::FIndex, idxFace, m.FSize()) {
			for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFace)) {
				const Mesh::VIndex a = m.HeTailVertex(iHe);
				const Mesh::VIndex b = m.HeHeadVertex(iHe);
				acc[a] += sizing[b];
				++cnt[a];
				acc[b] += sizing[a];
				++cnt[b];
			}
		}
		for (size_t v = 0; v < nv; ++v)
			if (cnt[v] > 0)
				sizing[v] = Mesh::Type(0.5) * sizing[v] + Mesh::Type(0.5) * (acc[v] / cnt[v]);
	}
}

// ---------------------------------------------------------------------------
// AdoptSizingField
// Fold the caller's per-vertex target edge length into the sizing field. A sizing
// field CONSTRAINS edge length, so independent sources combine by keeping the most
// restrictive: with `adapt` the curvature field is already built and the two are
// intersected, without it the caller's field stands alone. Refused whole rather
// than per entry — a partly-valid field grades one region and not another, far
// harder to notice than a warning.
// ---------------------------------------------------------------------------
void RemeshData::AdoptSizingField()
{
	const size_t nv = mesh.vertices.size();
	if (params.vertexSizing.size() != nv) {
		REPORT_WARNING("RemeshIsotropic: vertexSizing has {} entries for {} vertices; ignored",
		               params.vertexSizing.size(), nv);
		return;
	}
	for (const float len : params.vertexSizing) {
		// !(len > 0) rejects NaN and non-positive targets, isfinite the infinite one
		if (!(len > 0) || !std::isfinite(len)) {
			REPORT_WARNING("RemeshIsotropic: vertexSizing holds a non-positive or non-finite "
			               "target edge length; ignored");
			return;
		}
	}
	ASSERT(sizing.empty() || sizing.size() == nv); // BuildSizingField sizes it whole or not at all
	if (sizing.empty()) {
		sizing.assign(params.vertexSizing.begin(), params.vertexSizing.end());
		return;
	}
	for (size_t v = 0; v < nv; ++v)
		sizing[v] = std::min(sizing[v], params.vertexSizing[v]);
}

// ---------------------------------------------------------------------------
// SplitThreshold / CollapseThreshold
// ---------------------------------------------------------------------------
Mesh::Type RemeshData::SplitThreshold(Mesh::VIndex a, Mesh::VIndex b) const
{
	if (sizing.empty())
		return params.edgeMaxLength;
	return Mesh::Type(4) / Mesh::Type(3) * std::min(sizing[a], sizing[b]);
}

Mesh::Type RemeshData::CollapseThreshold(Mesh::VIndex a, Mesh::VIndex b) const
{
	if (sizing.empty())
		return params.edgeMinLength;
	return Mesh::Type(4) / Mesh::Type(5) * std::min(sizing[a], sizing[b]);
}

// ---------------------------------------------------------------------------
// SplitLongEdges
// Subdivide every edge longer than edgeMaxLength by inserting a midpoint.
// ---------------------------------------------------------------------------
unsigned RemeshData::SplitLongEdges()
{
	// Incremental edge split (HalfMesh::ESplit): split each over-long edge in
	// place, avoiding the full HalfMesh rebuild the old batch subdivision needed.
	// A triangle with several long edges is subdivided one edge at a time (this
	// drops the old 2-edge diagonal-swap heuristic, so the exact triangulation
	// differs slightly). An edge longer than 2x the threshold yields halves that
	// are still over-long, so sweep until no split fires — each sweep halves the
	// worst-case length, giving O(log(len/th)) sweeps.
	const bool maintainSizing = !sizing.empty();
	const bool maintainHint = !projectHint.empty();
	unsigned numSplits = 0;
	for (unsigned sweepSplits = 1; sweepSplits != 0;) {
		sweepSplits = 0;
		const HalfMesh::EIndex sweepEdges = m.ESize();
		for (HalfMesh::EIndex iE = 0; iE < sweepEdges; ++iE) {
			const HalfMesh::HIndex iHe = m.EHalfedge(iE);
			const HalfMesh::VIndex a = m.HeTailVertex(iHe);
			const HalfMesh::VIndex b = m.HeHeadVertex(iHe);
			const Mesh::Type th = SplitThreshold(a, b);
			if ((mesh.vertices[a] - mesh.vertices[b]).squaredNorm() <= th * th)
				continue;
			const Mesh::Vertex mid = (mesh.vertices[a] + mesh.vertices[b]) * Mesh::Type(0.5);
			if (mid == mesh.vertices[a] || mid == mesh.vertices[b])
				continue;
			const uint8_t inputCrease = eInputCrease[iE];
			const uint8_t crease = eCrease[iE];
			[[maybe_unused]] const HalfMesh::VIndex mNew = m.ESplit(iE);
			ASSERT(mNew == static_cast<HalfMesh::VIndex>(mesh.vertices.size()));
			// iE keeps its (a, mid) half and (mid, b) is the first edge appended; the
			// spokes to the opposite corners cross the old faces, never a crease
			eInputCrease.push_back(inputCrease);
			eInputCrease.resize(m.ESize(), 0);
			eCrease.push_back(crease);
			eCrease.resize(m.ESize(), 0);
			mesh.vertices.push_back(mid);
			if (!mesh.vertexColors.empty()) {
				// the split vertex sits at the edge midpoint; its colour interpolates
				// the same way the position does
				const Eigen::Vector3i sum = mesh.vertexColors[a].cast<int>() + mesh.vertexColors[b].cast<int>();
				mesh.vertexColors.emplace_back((sum / 2).cast<uint8_t>());
			}
			if (maintainSizing)
				sizing.push_back(Mesh::Type(0.5) * (sizing[a] + sizing[b]));
			if (maintainHint)
				projectHint.push_back(math::NO_ID); // split-created vertex: cold projection next time
			vCone.push_back(0);
			++sweepSplits;
		}
		numSplits += sweepSplits;
	}
	if (numSplits != 0)
		RetagCreases();
	return numSplits;
}

// ---------------------------------------------------------------------------
// CheckVertexCanMoveOnCollapse
// Return true iff the vertex at the head of iHe can be moved (crease check).
// ---------------------------------------------------------------------------
bool RemeshData::CheckVertexCanMoveOnCollapse(HalfMesh::HIndex iHe, bool relaxed)
{
	ASSERT(!m.HeIsBoundary(iHe));
	if (relaxed)
		return !m.VIsBoundary(m.HeVertex(iHe));
	if (vCone[m.HeVertex(iHe)])
		return false;
	unsigned numIncidentFeatures = 0;
	// Per-call scratch: which 1-ring neighbours have already been counted as a
	// feature endpoint (was a shared v_selection_/v_mark_ mark; made call-local
	// so TestEdgeCollapse is a pure read and safe to evaluate in parallel).
	std::vector<HalfMesh::VIndex> seen;
	const auto IsSeen = [&](HalfMesh::VIndex v) {
		return std::find(seen.begin(), seen.end(), v) != seen.end();
	};
	const Mesh::Type cosMaxAngleBetweenAdjFaces = 0.9f;
	const bool edgeIsFeature = IsFeature(iHe);
	const Mesh::Vertex edgeRaw = mesh.vertices[m.HeTailVertex(iHe)] - mesh.vertices[m.HeHeadVertex(iHe)];
	const Mesh::Type edgeLenSq = edgeRaw.squaredNorm();
	if (!(edgeLenSq > 0))
		return false;
	const Mesh::Vertex edgeVector = edgeRaw / std::sqrt(edgeLenSq);
	for (HalfMesh::HIndex iHeAdj : m.VOutgoingHalfedges(m.HeVertex(iHe))) {
		if (m.HeIsBoundary(iHeAdj))
			continue;
		if (IsFeature(iHeAdj) && !IsSeen(m.HeHeadVertex(iHeAdj))) {
			seen.push_back(m.HeHeadVertex(iHeAdj));
			const Mesh::Vertex moveRaw0 = mesh.vertices[m.HeHeadVertex(iHeAdj)] - mesh.vertices[m.HeTailVertex(iHeAdj)];
			const Mesh::Type moveLenSq0 = moveRaw0.squaredNorm();
			if (!(moveLenSq0 > 0) || !edgeIsFeature)
				return false;
			const Mesh::Vertex movingEdgeVector0 = moveRaw0 / std::sqrt(moveLenSq0);
			if (!(std::abs(movingEdgeVector0.dot(edgeVector)) >= cosMaxAngleBetweenAdjFaces))
				return false;
			++numIncidentFeatures;
		}
		const HalfMesh::HIndex iHeAdjPrev = m.HePrev(iHeAdj);
		if (IsFeature(iHeAdjPrev) && !IsSeen(m.HeTailVertex(iHeAdjPrev))) {
			seen.push_back(m.HeTailVertex(iHeAdjPrev));
			const Mesh::Vertex moveRaw1 = mesh.vertices[m.HeTailVertex(iHeAdjPrev)] - mesh.vertices[m.HeHeadVertex(iHeAdjPrev)];
			const Mesh::Type moveLenSq1 = moveRaw1.squaredNorm();
			if (!(moveLenSq1 > 0) || !edgeIsFeature)
				return false;
			const Mesh::Vertex movingEdgeVector1 = moveRaw1 / std::sqrt(moveLenSq1);
			if (!(std::abs(movingEdgeVector1.dot(edgeVector)) >= cosMaxAngleBetweenAdjFaces))
				return false;
			++numIncidentFeatures;
		}
	}
	return numIncidentFeatures < 3;
}

// ---------------------------------------------------------------------------
// CheckFacesAfterCollapse
// Verify that collapsing the vertex at HeVertex(iHe) to newPos does not
// invert, degenerate, or move faces too far from the original surface.
// ---------------------------------------------------------------------------
bool RemeshData::CheckFacesAfterCollapse(HalfMesh::HIndex iHe,
                                         const TPoint3<Mesh::Type>& newPos,
                                         bool relaxed)
{
	const Mesh::Type cosMaxAngleBetweenOldNewFaces = 0.7f;
	for (HalfMesh::HIndex iHeAdj : m.VOutgoingHalfedges(m.HeVertex(iHe))) {
		if (iHe != iHeAdj && !m.HeIsBoundary(iHeAdj)) {
			const HalfMesh::VIndex v0 = m.HeTailVertex(iHeAdj);
			const HalfMesh::VIndex v1 = m.HeHeadVertex(iHeAdj);
			const HalfMesh::VIndex v2 = m.HeHeadVertex(m.HeNext(iHeAdj));

			if (v1 == m.HeHeadVertex(iHe) || v2 == m.HeHeadVertex(iHe))
				continue;

			// check on new face quality
			{
				const Mesh::Type newQuality =
				    TriangleQuality(newPos, mesh.vertices[v1], mesh.vertices[v2]);
				const Mesh::Type oldQuality =
				    TriangleQuality(mesh.vertices[v0], mesh.vertices[v1], mesh.vertices[v2]);
				if (newQuality <= Mesh::Type(0.5) * oldQuality)
					return false;
			}

			// we prevent collapse that makes edges too long (except for cross);
			// bound by the local split threshold (== edgeMaxLength when not
			// adaptive) so adaptive mode can coarsen flat regions whose sizing
			// target exceeds the uniform cap
			if (!relaxed && ((newPos - mesh.vertices[v1]).norm() > SplitThreshold(m.HeVertex(iHe), v1) || (newPos - mesh.vertices[v2]).norm() > SplitThreshold(m.HeVertex(iHe), v2)))
				return false;

			const auto oldNormal = mesh.ComputeFaceNormal(m.F(m.HeFace(iHeAdj)));
			const auto newNormal =
			    Mesh::ComputeTriangleNormal(newPos, mesh.vertices[v1], mesh.vertices[v2]);
			const Mesh::Type oldNormalNormSq = oldNormal.squaredNorm();
			const Mesh::Type newNormalNormSq = newNormal.squaredNorm();
			if (newNormalNormSq <= 0 || (oldNormalNormSq > 0 && oldNormal.dot(newNormal) / std::sqrt(oldNormalNormSq * newNormalNormSq) < cosMaxAngleBetweenOldNewFaces))
				return false;

			// check on new face distance from original mesh
			if (params.checkSurfDist) {
				const std::vector<Mesh::Vertex> points{
				    (mesh.vertices[v1] + newPos) * Mesh::Type(0.5),
				    (mesh.vertices[v2] + newPos) * Mesh::Type(0.5),
				    newPos,
				};
				if (!TestHausdorff(bvh, points, params.maxSurfDist) || !TestHausdorff(bvh, {Mesh::Vertex{(newPos + mesh.vertices[v1] + mesh.vertices[v2]) / Mesh::Type(3)}}, params.maxSurfDist, &newNormal))
					return false;
			}
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// MergeLockedVertices
// Neither end of the short crease edge iHe can move: two crease vertices held by
// their creases, closer than the target allows. Creases packed that tightly (a
// rough scan) lock every vertex and the surface never coarsens, so one end merges
// into the other when the kept position lies within the remesh tolerance of the
// plane of every face around the removed one: relief below the tolerance is not
// a feature. The end cheaper to remove goes, so a corner, off the planes of its
// neighbour's faces, outlives a junction of shallow creases beside it. Boundary
// vertices and cone points are only ever kept. Only along a crease edge: across
// any other edge the merge would pinch two separate creases together.
// ---------------------------------------------------------------------------
bool RemeshData::MergeLockedVertices(HalfMesh::HIndex iHe, Mesh::Vertex& newPos) const
{
	if (!eCrease[m.HeEdge(iHe)])
		return false;
	const Mesh::VIndex ends[2] = {m.HeTailVertex(iHe), m.HeHeadVertex(iHe)};
	Mesh::Type best = ApproxError();
	bool merged = false;
	for (int k = 0; k < 2; ++k) {
		const Mesh::VIndex removed = ends[k], kept = ends[1 - k];
		if (m.VIsBoundary(removed) || vCone[removed])
			continue;
		const Mesh::Vertex move = mesh.vertices[kept] - mesh.vertices[removed];
		Mesh::Type deviation = 0;
		for (const HalfMesh::HIndex iHeAdj : m.VOutgoingHalfedges(removed)) {
			const Mesh::Vertex normal = mesh.ComputeFaceNormal(m.F(m.HeFace(iHeAdj)));
			const Mesh::Type norm = normal.norm();
			if (norm > 0)
				deviation = std::max(deviation, std::abs(normal.dot(move)) / norm);
		}
		if (deviation <= best) {
			best = deviation;
			newPos = mesh.vertices[kept];
			merged = true;
		}
	}
	return merged;
}

// ---------------------------------------------------------------------------
// CheckCollapseFacesAroundFirstVertex
//  - relaxed: 0 - full check, 1 - full check only move, 2 - partial check
// ---------------------------------------------------------------------------
bool RemeshData::CheckCollapseFacesAroundFirstVertex(HalfMesh::HIndex iHe,
                                                     Mesh::Vertex& newPos,
                                                     unsigned relaxed)
{
	// check crease-move-ability
	const bool moveable0 = CheckVertexCanMoveOnCollapse(iHe, relaxed > 1);
	const bool moveable1 = CheckVertexCanMoveOnCollapse(m.HeTwin(iHe), relaxed > 1);

	// if both movable => go to midpoint, else collapse on movable one
	if (moveable0 || moveable1)
		newPos = (mesh.vertices[m.HeTailVertex(iHe)] * static_cast<int>(moveable1) + mesh.vertices[m.HeHeadVertex(iHe)] * static_cast<int>(moveable0)) / (static_cast<int>(moveable0) + static_cast<int>(moveable1));
	else if (relaxed != 0 || !MergeLockedVertices(iHe, newPos))
		return false;

	return CheckFacesAfterCollapse(iHe, newPos, relaxed > 0) && CheckFacesAfterCollapse(m.HeTwin(iHe), newPos, relaxed > 0);
}

// ---------------------------------------------------------------------------
// TestEdgeCollapse
// Return true iff the edge represented by iHe should be collapsed.
// ---------------------------------------------------------------------------
bool RemeshData::TestEdgeCollapse(HalfMesh::HIndex iHe,
                                  Mesh::Vertex& newPos,
                                  bool relaxed)
{
	const Mesh::Type minAreaPercentage = 0.01f;
	const Mesh::Type minLenghPercentage = 0.1f;
	if (m.EHeIsBoundary(iHe))
		return false;
	if (relaxed)
		return CheckCollapseFacesAroundFirstVertex(iHe, newPos, relaxed ? 1 : 0);

	const Mesh::Type th = CollapseThreshold(m.HeTailVertex(iHe), m.HeHeadVertex(iHe));
	const Mesh::Type dist =
	    (mesh.vertices[m.HeTailVertex(iHe)] - mesh.vertices[m.HeHeadVertex(iHe)]).norm();
	const Mesh::Type area = mesh.ComputeFaceDoubleArea(m.F(m.HeFace(iHe))) * 0.5f;
	return (dist < th || area < SQUARE(params.edgeMinLength) * minAreaPercentage) && CheckCollapseFacesAroundFirstVertex(iHe, newPos, dist < th * minLenghPercentage ? 2 : (relaxed ? 1 : 0));
}

// ---------------------------------------------------------------------------
// CollapseShortEdges
// Collapse short edges (< edgeMinLength) and low-valence cross edges.
// ---------------------------------------------------------------------------
unsigned RemeshData::CollapseShortEdges()
{
	// dirty marks gate the greedy independent-set selection (serial)
	vSelectionDirty.clear();
	vSelectionDirty.resize(mesh.vertices.size(), vMarkDirty = 0);
	ResetVertexMarkDirty();

	struct Cand
	{
		HalfMesh::HIndex he;
		Mesh::Vertex newPos;
		bool valid;
	};
	const std::size_t nf = m.FSize();
	std::vector<Cand> cand(nf);
	struct Collapse
	{
		HalfMesh::VIndex tail, head;
		Mesh::Vertex newPos;
		bool relaxed;
	};
	std::vector<Collapse> collapseEdges;

	// ---- short edges: parallel geometric predicate (pure reads) ----
	ParallelForPool(pool, nf, [&](std::size_t f) {
		Cand c{0, Mesh::Vertex{}, false};
		const HalfMesh::FIndex idxFace = static_cast<HalfMesh::FIndex>(f);
		for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFace)) {
			Mesh::Vertex newPos;
			if (TestEdgeCollapse(iHe, newPos) && m.EIsCollapseValidTopologically(m.HeEdge(iHe)) && m.EIsCollapseValidGeometrically(m.HeEdge(iHe), newPos, mesh.vertices)) {
				c = {iHe, newPos, true};
				break;
			}
		}
		cand[f] = c;
	});
	// serial greedy select (dirty gate replicates the original face-order scan)
	for (std::size_t f = 0; f < nf; ++f) {
		if (!cand[f].valid)
			continue;
		const Mesh::VIndex v0 = m.HeTailVertex(cand[f].he);
		const Mesh::VIndex v1 = m.HeHeadVertex(cand[f].he);
		if (IsVertexMarkedDirty(v0) || IsVertexMarkedDirty(v1))
			continue;
		VertexMarkDirty(v0);
		VertexMarkDirty(v1);
		collapseEdges.push_back({v0, v1, cand[f].newPos, false});
	}

	// ---- cross edges: parallel predicate over the post-short dirty snapshot ----
	ParallelForPool(pool, nf, [&](std::size_t f) {
		Cand c{0, Mesh::Vertex{}, false};
		const HalfMesh::FIndex idxFace = static_cast<HalfMesh::FIndex>(f);
		for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFace)) {
			const Mesh::VIndex iV = m.HeVertex(iHe);
			if (m.VIsBoundary(iV) || IsVertexMarkedDirty(iV))
				continue;
			const Mesh::FIndex numFaces = m.VFaceDegree(iV);
			if (numFaces != 4 && numFaces != 3)
				continue;
			bool dirty = false;
			for (Mesh::VIndex iVN : m.VAdjacentVertices(iV)) {
				if (IsVertexMarkedDirty(iVN)) {
					dirty = true;
					break;
				}
			}
			if (dirty)
				continue;
			Mesh::Vertex newPos;
			if (TestEdgeCollapse(iHe, newPos, true) && m.EIsCollapseValidTopologically(m.HeEdge(iHe)) && m.EIsCollapseValidGeometrically(m.HeEdge(iHe), newPos, mesh.vertices)) {
				c = {iHe, newPos, true};
				break;
			}
		}
		cand[f] = c;
	});
	// serial greedy select (re-check dirty incl. cross-accumulated marks)
	for (std::size_t f = 0; f < nf; ++f) {
		if (!cand[f].valid)
			continue;
		const HalfMesh::HIndex iHe = cand[f].he;
		const Mesh::VIndex iV = m.HeVertex(iHe);
		if (IsVertexMarkedDirty(iV))
			continue;
		bool dirty = false;
		for (Mesh::VIndex iVN : m.VAdjacentVertices(iV)) {
			if (IsVertexMarkedDirty(iVN)) {
				dirty = true;
				break;
			}
		}
		if (dirty)
			continue;
		const Mesh::VIndex v0 = m.HeTailVertex(iHe);
		const Mesh::VIndex v1 = m.HeHeadVertex(iHe);
		VertexMarkDirty(v0);
		VertexMarkDirty(v1);
		collapseEdges.push_back({v0, v1, cand[f].newPos, true});
	}
	// collapse edges
	//
	// Each ERemove swap-pops the removed vertex slot (the last vertex is moved
	// into it), which relabels one vertex.  Queued collapses still reference the
	// pre-collapse indices, so they must track that relabelling.  Rather than
	// rescanning the whole queue per collapse (the old O(collapses^2) hot loop),
	// keep a logical<->physical index map updated in O(1) per collapse:
	//   phys[logical] = current physical index (NO_ID once removed)
	//   logl[physical] = logical id of the vertex currently in that slot
	// Queued endpoints are stored as logical ids (== physical at enqueue time).
	const size_t nv0 = mesh.vertices.size();
	std::vector<Mesh::VIndex> phys(nv0), logl(nv0);
	for (size_t i = 0; i < nv0; ++i)
		phys[i] = logl[i] = static_cast<Mesh::VIndex>(i);

	// The queue was tested on the mesh as it stood, and a collapse applied beside
	// another changes the faces that one was tested on: two can each be sound and
	// together flatten the face between them. So a collapse next to a vertex an
	// earlier one merged is tested again, on the mesh as it is now.
	std::vector<uint8_t> merged(nv0, 0); // by logical id
	const auto besideMerged = [&](Mesh::VIndex v) {
		for (const Mesh::VIndex w : m.VAdjacentVertices(v))
			if (merged[logl[w]])
				return true;
		return false;
	};
	for (Collapse& collapse : collapseEdges) {
		const Mesh::VIndex pa = phys[collapse.tail];
		const Mesh::VIndex pb = phys[collapse.head];
		if (pa == math::NO_ID || pb == math::NO_ID || pa == pb)
			continue;
		const Mesh::EIndex iE = m.EEdge(pa, pb);
		if (iE == math::NO_ID)
			continue;
		if (besideMerged(pa) || besideMerged(pb)) {
			const HalfMesh::HIndex iHe = m.EHalfedge(iE);
			if (!TestEdgeCollapse(m.HeTailVertex(iHe) == pa ? iHe : m.HeTwin(iHe), collapse.newPos, collapse.relaxed))
				continue;
		}
		if (!m.EIsCollapseValidTopologically(iE) || !m.EIsCollapseValidGeometrically(iE, collapse.newPos, mesh.vertices))
			continue;
		// each removed face fuses its two other edges into one, a crease if either was
		for (const HalfMesh::HIndex iHe : {m.EHalfedge(iE), m.HeTwin(m.EHalfedge(iE))}) {
			if (m.HeIsBoundary(iHe))
				continue;
			const HalfMesh::EIndex e1 = m.HeEdge(m.HeNext(iHe));
			const HalfMesh::EIndex e2 = m.HeEdge(m.HePrev(iHe));
			eInputCrease[e1] = eInputCrease[e2] = eInputCrease[e1] | eInputCrease[e2];
			eCrease[e1] = eCrease[e2] = eCrease[e1] | eCrease[e2];
		}
		// whichever index survives sits on a cone point either endpoint was
		const uint8_t cone = vCone[pa] | vCone[pb];
		HalfMesh::RemovedData removedData;
		const Mesh::VIndex vertexMoved = m.ERemove(iE, removedData);
		ASSERT(removedData.numVerts == 1u);
		// mirror the edge swap-pops, done in descending index order
		for (unsigned i = 0; i < removedData.numEdges; ++i) {
			eInputCrease[removedData.edges[i]] = eInputCrease.back();
			eInputCrease.pop_back();
			eCrease[removedData.edges[i]] = eCrease.back();
			eCrease.pop_back();
		}
		ASSERT(eCrease.size() == m.ESize());
		const Mesh::VIndex oldIdxVertex = mesh.vertices.size() - 1;
		const Mesh::VIndex newIdxVertex = removedData.verts[0];
		// mirror the half-edge swap-pop on the parallel per-vertex arrays
		mesh.vertices[newIdxVertex] = mesh.vertices.back();
		mesh.vertices.pop_back();
		mesh.VertexAttributesSwapPop(newIdxVertex, {});
		if (!sizing.empty()) {
			sizing[newIdxVertex] = sizing.back();
			sizing.pop_back();
		}
		vCone[newIdxVertex] = vCone.back();
		vCone.pop_back();
		vCone[vertexMoved] = cone;
		if (!projectHint.empty()) {
			// mirror the vertex swap-pop on the warm-start hints (indices reference
			// the immutable originalMesh, so they stay valid across collapses)
			projectHint[newIdxVertex] = projectHint.back();
			projectHint.pop_back();
		}
		// update the index maps for the same swap-pop: the vertex that occupied
		// newIdxVertex is gone; the last vertex (oldIdxVertex) now lives there.
		phys[logl[newIdxVertex]] = math::NO_ID;
		if (newIdxVertex != oldIdxVertex) {
			const Mesh::VIndex movedLogical = logl[oldIdxVertex];
			logl[newIdxVertex] = movedLogical;
			phys[movedLogical] = newIdxVertex;
		}
		logl.pop_back();
		mesh.vertices[vertexMoved] = collapse.newPos;
		merged[logl[vertexMoved]] = 1;
	}
	return collapseEdges.size();
}

// ---------------------------------------------------------------------------
// IdealValence
// Returns target valence for a vertex: 4 on boundary, 6 interior.
// ---------------------------------------------------------------------------
Mesh::VIndex RemeshData::IdealValence(Mesh::VIndex iV)
{
	return detail::IdealValence(m.VIsBoundary(iV));
}

// ---------------------------------------------------------------------------
// TestEdgeFlip
// Return true iff the edge should be flipped to improve valence / quality.
// ---------------------------------------------------------------------------
bool RemeshData::TestEdgeFlip(const HalfMesh::HIndex iHe, float cosAngleNormals)
{
	if (IsFeature(iHe))
		return false;

	// Stencil: iV0/iV2 are the shared-edge endpoints (they LOSE the edge on a
	// flip, valence -1); iV1/iV3 are the opposite vertices that GAIN the new
	// diagonal (valence +1). The old code decremented all four, mis-scoring every
	// flip (a flip fixing a valence-5 opposite vertex was scored as making it
	// worse). Score with the shared squared-deviation rule (detail::FlipImproves-
	// Valence), which encodes exactly this +1/-1 accounting.
	const Mesh::VIndex iV0 = m.HeTailVertex(iHe);
	const Mesh::VIndex iV1 = m.HeVertex(m.HePrev(iHe));
	const Mesh::VIndex iV2 = m.HeHeadVertex(iHe);
	const Mesh::VIndex iV3 = m.HeVertex(m.HePrev(m.HeTwin(iHe)));

	// va/vb: endpoints (-1); vc/vd: opposite pair (+1)
	const int va = static_cast<int>(m.VDegree(iV0));
	const int vb = static_cast<int>(m.VDegree(iV2));
	const int vc = static_cast<int>(m.VDegree(iV1));
	const int vd = static_cast<int>(m.VDegree(iV3));
	const int oa = static_cast<int>(IdealValence(iV0));
	const int ob = static_cast<int>(IdealValence(iV2));
	const int oc = static_cast<int>(IdealValence(iV1));
	const int od = static_cast<int>(IdealValence(iV3));
	auto sq = [](int x) { return x * x; };
	const int oldDist = sq(va - oa) + sq(vb - ob) + sq(vc - oc) + sq(vd - od);
	const int newDist = sq((va - 1) - oa) + sq((vb - 1) - ob) + sq((vc + 1) - oc) + sq((vd + 1) - od);
	const bool valenceImproves = detail::FlipImprovesValence(va, vb, vc, vd, oa, ob, oc, od);
	ASSERT(valenceImproves == (newDist < oldDist));

	const Mesh::Vertex& v0 = mesh.vertices[iV0];
	const Mesh::Vertex& v1 = mesh.vertices[iV1];
	const Mesh::Vertex& v2 = mesh.vertices[iV2];
	const Mesh::Vertex& v3 = mesh.vertices[iV3];

	const auto safeUnitNormal = [](const Mesh::Vertex& a, const Mesh::Vertex& b, const Mesh::Vertex& c, Mesh::Vertex& out) {
		out = Mesh::ComputeTriangleNormal(a, b, c);
		const Mesh::Type n2 = out.squaredNorm();
		if (!(n2 > 0))
			return false;
		out /= std::sqrt(n2);
		return true;
	};
	Mesh::Vertex oldNormal0, oldNormal1, newNormal0, newNormal1;
	if (!safeUnitNormal(v1, v0, v2, oldNormal0) || !safeUnitNormal(v3, v2, v0, oldNormal1) || !safeUnitNormal(v0, v3, v1, newNormal0) || !safeUnitNormal(v2, v1, v3, newNormal1))
		return false;
	if (!(oldNormal0.dot(newNormal0) >= cosAngleNormals))
		return false;
	if (!(oldNormal0.dot(newNormal1) >= cosAngleNormals))
		return false;
	if (!(oldNormal1.dot(newNormal0) >= cosAngleNormals))
		return false;
	if (!(oldNormal1.dot(newNormal1) >= cosAngleNormals))
		return false;

	const Mesh::Type oldQuality =
	    std::min(TriangleQuality(v0, v2, v3), TriangleQuality(v0, v1, v2));
	const Mesh::Type newQuality =
	    std::min(TriangleQuality(v0, v1, v3), TriangleQuality(v2, v3, v1));

	return (valenceImproves && newQuality >= oldQuality * 0.5f) || (newDist == oldDist && newQuality > oldQuality) || newQuality > oldQuality * 1.5f;
}

// ---------------------------------------------------------------------------
// ImproveValence
// Flip edges to optimise vertex valence and triangle quality.
// Parallel phase: per-face flip decision (pure reads, incl. Hausdorff).
// Serial phase: apply a conflict-free (independent) subset via touched-vertex set.
// ---------------------------------------------------------------------------
unsigned RemeshData::ImproveValence()
{
	const float cosAngleNormals = std::cos(D2R(5.f));
	const std::size_t nf = m.FSize();

	// ---- parallel: per-face first qualifying flip (pure reads, incl. Hausdorff) ----
	struct FlipCand
	{
		HalfMesh::HIndex he;
		bool want;
	};
	std::vector<FlipCand> cand(nf);
	ParallelForPool(pool, nf, [&](std::size_t f) {
		FlipCand c{0, false};
		const HalfMesh::FIndex idxFaceA = static_cast<HalfMesh::FIndex>(f);
		for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFaceA)) {
			if (!m.EIsFlipValid(m.HeEdge(iHe), mesh.vertices) || !TestEdgeFlip(iHe, cosAngleNormals))
				continue;
			const Mesh::HIndex iHa2 = m.HeNext(m.HeNext(iHe));
			const Mesh::HIndex iHb0 = m.HeTwin(iHe);
			const Mesh::HIndex iHb2 = m.HeNext(m.HeNext(iHb0));
			if (!params.checkSurfDist || TestHausdorff(bvh, {Mesh::Vertex{(mesh.vertices[m.HeVertex(iHa2)] + mesh.vertices[m.HeVertex(iHb2)]) / 2}}, params.maxSurfDist)) {
				c = {iHe, true};
				break;
			}
		}
		cand[f] = c;
	});

	// ---- serial: apply a conflict-free (independent) subset ----
	// An applied flip touches its 4 stencil vertices; any later candidate sharing
	// a touched vertex is skipped (its precomputed decision is now stale) and left
	// for the next remesh iteration. Untouched candidates have unchanged local
	// topology, so the precomputed decision stays valid.
	unsigned numFlips = 0;
	std::vector<uint8_t> touched(mesh.vertices.size(), 0u);
	for (std::size_t f = 0; f < nf; ++f) {
		if (!cand[f].want)
			continue;
		const HalfMesh::HIndex iHe = cand[f].he;
		const Mesh::HIndex iHa2 = m.HeNext(m.HeNext(iHe));
		const Mesh::HIndex iHb0 = m.HeTwin(iHe);
		const Mesh::HIndex iHb2 = m.HeNext(m.HeNext(iHb0));
		const Mesh::VIndex iV0 = m.HeVertex(iHe);
		const Mesh::VIndex iV2 = m.HeVertex(iHb0);
		const Mesh::VIndex iV1 = m.HeVertex(iHa2);
		const Mesh::VIndex iV3 = m.HeVertex(iHb2);
		if (touched[iV0] || touched[iV1] || touched[iV2] || touched[iV3])
			continue;
		ASSERT(m.HeFace(iHa2) == static_cast<Mesh::FIndex>(f));
		// EFlip keeps every edge index but turns the edge into the other diagonal,
		// which lies on no input crease: only a crease that has flattened gets here
		const HalfMesh::EIndex e = m.HeEdge(iHe);
		ASSERT(!eCrease[e]);
		m.EFlip(e);
		eInputCrease[e] = 0;
		touched[iV0] = touched[iV1] = touched[iV2] = touched[iV3] = 1u;
		++numFlips;
	}
	return numFlips;
}

#ifdef HALFMESH_TEST_HOOKS
unsigned RemeshData::CountFeatureVertices()
{
	ClassifyFeatureVertices();
	unsigned count = 0;
	for (Mesh::VIndex v = 0; v < static_cast<Mesh::VIndex>(mesh.vertices.size()); ++v)
		count += (vFeatureDegree[v] > 0 || vCone[v]) && !m.VIsBoundary(v);
	return count;
}
#endif

// ---------------------------------------------------------------------------
// VertexCoordLaplacian
// Tangential Laplacian smoothing (uniform or cotangent weights).
// ---------------------------------------------------------------------------
void RemeshData::VertexCoordLaplacian(int iterations,
                                      Mesh::Type delta,
                                      bool cotangentCheck)
{
	std::vector<bool> fixedVertices(vCone.begin(), vCone.end());
	for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e) {
		if (IsFeatureEdge(e)) {
			fixedVertices[m.HeTailVertex(m.EHalfedge(e))] = true;
			fixedVertices[m.HeHeadVertex(m.EHalfedge(e))] = true;
		}
	}
	typedef WeightedAccumulator<Mesh::Vertex> LaplacianInfo;
	std::vector<LaplacianInfo> lpis(mesh.vertices.size());
	// Upper clamp for cotangent weights: cot(1deg) ~ 57.29 (only used when the
	// cotangent-weight path is enabled).
	const float maxCot = 1.f / std::tan(D2R(1.f));
	for (int iter = 0; iter < iterations; ++iter) {
		std::fill(lpis.begin(), lpis.end(), LaplacianInfo(Mesh::Vertex::Zero(), 0));
		FOREACHRAWIDX (HalfMesh::FIndex, idxFace, m.FSize()) {
			for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFace)) {
				const Mesh::VIndex iV0 = m.HeTailVertex(iHe);
				const Mesh::VIndex iV1 = m.HeHeadVertex(iHe);
				float weight = 1.f;
				if (cotangentCheck) {
					// Cotangent weight via dot/cross (no acos+tan transcendentals),
					// clamped to [0, cot(1deg)]. A bare cotangent is negative for
					// obtuse opposite angles and unbounded for near-degenerate ones;
					// clamping keeps the one-ring weight sum stable (Botsch et al.,
					// Polygon Mesh Processing) instead of catapulting vertices.
					const Mesh::VIndex iV2 = m.HeHeadVertex(m.HeNext(iHe));
					weight = CLAMP(math::CotAngleBetweenRays(
					                   mesh.vertices[iV1] - mesh.vertices[iV2],
					                   mesh.vertices[iV0] - mesh.vertices[iV2]),
					               0.f, maxCot);
				}
				if (!fixedVertices[iV0])
					lpis[iV0].Add(mesh.vertices[iV1], weight);
				if (!fixedVertices[iV1])
					lpis[iV1].Add(mesh.vertices[iV0], weight);
			}
		}
		FOREACHIDX (Mesh::VIndex, idxVert, mesh.vertices) {
			LaplacianInfo& lpi = lpis[idxVert];
			if (lpi.Empty())
				continue;
			Mesh::Vertex& vertex = mesh.vertices[idxVert];
			lpi.Add(vertex, 1.f);
			const Mesh::Vertex newPos = lpi.Normalized();
			if (!params.checkSurfDist || TestHausdorff(bvh, {newPos}, params.maxSurfDist))
				vertex = vertex * (1 - delta) + newPos * delta;
		}
	}
}

// ---------------------------------------------------------------------------
// TangentialSmoothing
// PMP-style tangential relaxation: move each free vertex toward its one-ring
// centroid, with the displacement projected onto the vertex tangent plane
// (normal component removed so the move stays on the surface), repeated
// `iterations` times and Hausdorff-gated.  Boundary vertices and feature corners
// stay fixed; crease vertices slide along their crease.  Markedly more uniform than
// the single uniform-Laplacian pass.  Opt-in via params.smoothTangential.
// ---------------------------------------------------------------------------
void RemeshData::TangentialSmoothing(int iterations, Mesh::Type delta)
{
	const size_t nv = mesh.vertices.size();
	// Per-vertex smoothing mode: free (2D tangential), crease (1D slide), fixed.
	enum { FREE2D = 0,
		   CREASE1D = 1,
		   FIXED = 2 };
	std::vector<uint8_t> mode(nv, FREE2D);
	if (params.featureCorners) {
		// PMP-style: lock corners (feature degree != 2), let smooth crease
		// vertices (degree == 2) slide along the feature curve. Mesh boundary
		// stays fully fixed for now.
		ClassifyFeatureVertices();
		for (size_t v = 0; v < nv; ++v) {
			if (m.VIsBoundary(static_cast<Mesh::VIndex>(v)) || vCone[v])
				mode[v] = FIXED;
			else if (vFeatureDegree[v] == 0)
				mode[v] = FREE2D;
			else if (vFeatureDegree[v] == 2)
				mode[v] = CREASE1D;
			else
				mode[v] = FIXED;
		}
	} else {
		// otherwise: lock every boundary, crease and cone vertex.
		for (size_t v = 0; v < nv; ++v)
			if (vCone[v])
				mode[v] = FIXED;
		for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e) {
			if (IsFeatureEdge(e)) {
				mode[m.HeTailVertex(m.EHalfedge(e))] = FIXED;
				mode[m.HeHeadVertex(m.EHalfedge(e))] = FIXED;
			}
		}
	}

	// In adaptive mode weight each one-ring neighbour by 1/sizing so the target is
	// the Dunyach graded barycenter, not the equal-length centroid: uniform weights
	// pull vertices toward equal edge lengths and fight the sizing field, undoing
	// the split/collapse grading every pass (later-iteration churn). Weight by
	// 1/L (NOT L: weighting by L drifts toward coarse regions, the wrong way — a
	// graded configuration is a smoothing fixed point only for w proportional to
	// 1/L). Uniform mode keeps weight 1 (bit-identical to before).
	const bool weightBySizing = !sizing.empty();

	typedef WeightedAccumulator<Mesh::Vertex> LaplacianInfo;
	std::vector<LaplacianInfo> lpis(nv);
	std::vector<Mesh::Vertex> normals(nv);
	std::vector<Mesh::Vertex> freePos(nv); // precomputed FREE2D targets
	std::vector<uint8_t> freeOk(nv); // FREE2D Hausdorff accept flags
	for (int iter = 0; iter < iterations; ++iter) {
		// Single fused face pass: accumulate area-weighted vertex normals
		// (unnormalised face normals carry the area) AND the one-ring neighbour
		// centroid for the 2D-free vertices (was two separate face traversals).
		//
		// Kept serial, but NOT for determinism: a per-vertex GATHER that sums each
		// vertex's incident-face terms in ascending-face order and replays its
		// centroid Add()s in the scatter's exact per-vertex order is byte-identical
		// to this scatter (the reduction order is reproduced, so it does not depend
		// on thread count) — verified against this loop over 535 smoothing
		// iterations (uniform/adaptive/feature paths), zero mismatches. So the
		// frozen golden does NOT force serial execution. It stays serial because
		// the gather measured NO net win at the shipping default: it needs a
		// per-call incident-face/neighbour CSR (connectivity changes every outer
		// remesh iteration, so it is rebuilt each call), whose random-access build
		// only amortises past ~8-20 smoothing passes. At smoothIterations=5 the
		// gather ran ~15% SLOWER on a dense UVSphere(128,192) (0.0141s vs 0.0122s
		// smoothSeconds); it wins (1.28x) only at heavy pass counts. Serial is the
		// faster variant at the default, so it is retained.
		std::fill(normals.begin(), normals.end(), Mesh::Vertex::Zero());
		std::fill(lpis.begin(), lpis.end(), LaplacianInfo(Mesh::Vertex::Zero(), 0));
		FOREACHRAWIDX (HalfMesh::FIndex, idxFace, m.FSize()) {
			const Mesh::Face face = m.F(idxFace);
			const Mesh::Vertex fn = mesh.ComputeFaceNormal(face);
			normals[face[0]] += fn;
			normals[face[1]] += fn;
			normals[face[2]] += fn;
			for (HalfMesh::HIndex iHe : m.FAdjacentHalfedges(idxFace)) {
				const Mesh::VIndex iV0 = m.HeTailVertex(iHe);
				const Mesh::VIndex iV1 = m.HeHeadVertex(iHe);
				if (mode[iV0] == FREE2D)
					lpis[iV0].Add(mesh.vertices[iV1], weightBySizing ? 1.f / sizing[iV1] : 1.f);
				if (mode[iV1] == FREE2D)
					lpis[iV1].Add(mesh.vertices[iV0], weightBySizing ? 1.f / sizing[iV0] : 1.f);
			}
		}
		// FREE2D move + Hausdorff accept is a pure Jacobi step over the frozen
		// lpis/normals and the vertex's OWN pre-pass position — no FREE2D vertex
		// reads another's move — so precompute them in parallel (like the projection
		// pass). Bit-identical to the old serial update; the const BVH is safe to
		// query concurrently. The few CREASE1D vertices read feature-neighbour
		// positions and stay in the serial apply below.
		ParallelForPool(pool, nv, [&](std::size_t i) {
			freeOk[i] = 0;
			if (mode[i] != FREE2D)
				return;
			LaplacianInfo& lpi = lpis[i];
			if (lpi.Empty())
				return;
			const Mesh::Vertex& vertex = mesh.vertices[i];
			Mesh::Vertex u = lpi.Normalized() - vertex; // toward (weighted) neighbour centroid
			// project the displacement onto the tangent plane (remove normal part)
			const Mesh::Type nlen2 = normals[i].squaredNorm();
			if (nlen2 > 0) {
				const Mesh::Vertex n = normals[i] / std::sqrt(nlen2);
				u -= n * n.dot(u);
			}
			const Mesh::Vertex np = vertex + u * delta;
			if (!params.checkSurfDist || TestHausdorff(bvh, {np}, params.maxSurfDist)) {
				freePos[i] = np;
				freeOk[i] = 1;
			}
		});
		// Serial apply in index order: FREE2D from the precompute, CREASE1D computed
		// in-loop (it slides toward its two feature neighbours, whose positions may
		// already have been updated this pass — the sequential dependence the old
		// code had, preserved bitwise).
		// The 1D slide sees only those two neighbours, so it can drag a crossing edge
		// past the split threshold, and after the last iteration nothing splits it
		// again; refuse such a slide (the collapse pass enforces the same bound).
		const auto slideKeepsEdgesShort = [&](Mesh::VIndex v, const Mesh::Vertex& pos) {
			for (HalfMesh::HIndex iHe : m.VOutgoingHalfedges(v)) {
				const Mesh::VIndex w = m.HeHeadVertex(iHe);
				const Mesh::Type th = SplitThreshold(v, w);
				const Mesh::Type len2 = (pos - mesh.vertices[w]).squaredNorm();
				if (len2 > th * th && len2 > (mesh.vertices[v] - mesh.vertices[w]).squaredNorm())
					return false;
			}
			return true;
		};
		FOREACHIDX (Mesh::VIndex, idxVert, mesh.vertices) {
			if (mode[idxVert] == FREE2D) {
				if (freeOk[idxVert])
					mesh.vertices[idxVert] = freePos[idxVert];
			} else if (mode[idxVert] == CREASE1D) {
				Mesh::Vertex& vertex = mesh.vertices[idxVert];
				// slide along the feature curve: move toward the midpoint of the two
				// feature neighbours, projected onto the crease tangent.
				const std::vector<Mesh::VIndex>& nbrs = vFeatureNbrs[idxVert];
				if (nbrs.size() != 2)
					continue;
				const Mesh::Vertex& w0 = mesh.vertices[nbrs[0]];
				const Mesh::Vertex& w1 = mesh.vertices[nbrs[1]];
				Mesh::Vertex t = w0 - w1;
				const Mesh::Type tlen2 = t.squaredNorm();
				if (tlen2 <= 0)
					continue;
				t /= std::sqrt(tlen2);
				const Mesh::Vertex u = t * t.dot((w0 + w1) * Mesh::Type(0.5) - vertex);
				const Mesh::Vertex newPos = vertex + u * delta;
				if (slideKeepsEdgesShort(idxVert, newPos) && (!params.checkSurfDist || TestHausdorff(bvh, {newPos}, params.maxSurfDist)))
					vertex = newPos;
			}
			// FIXED: nothing
		}
	}
}

// ---------------------------------------------------------------------------
// ProjectVerticesToSurface
// Snap every vertex to the nearest point on the original surface.
// ---------------------------------------------------------------------------
void RemeshData::ProjectVerticesToSurface()
{
	// Each vertex's nearest-point query is independent and reads the const BVH
	// (no mutable state) -> embarrassingly parallel, result order-independent.
	//
	// Warm start: seed each query with the vertex's nearest face from the PREVIOUS
	// projection. The immutable originalMesh keeps face indices stable, and
	// vertices barely move between iterations (delta-bounded, Hausdorff-gated), so
	// the hint's point-to-triangle distance is a tight upper bound that prunes
	// almost the whole tree from iteration 2 on. Seeding with a valid upper bound
	// never prunes a strictly-closer triangle, so the projected point is the exact
	// nearest — bit-identical to the cold query. projectHint is swap-popped
	// alongside vertices in CollapseShortEdges and gets NO_ID for split-created
	// vertices, so it stays aligned; when empty (first projection) every query is
	// cold (hint = NO_ID, ignored by the BVH as out of range).
	if (projectHint.size() != mesh.vertices.size())
		projectHint.assign(mesh.vertices.size(), math::NO_ID);
	// incident crease edges per vertex (saturating; only 2 matters below)
	std::vector<uint8_t> creaseDegree(mesh.vertices.size(), 0);
	if (creaseBvh) {
		for (HalfMesh::EIndex e = 0; e < m.ESize(); ++e) {
			if (eCrease[e]) {
				uint8_t& a = creaseDegree[m.HeTailVertex(m.EHalfedge(e))];
				uint8_t& b = creaseDegree[m.HeHeadVertex(m.EHalfedge(e))];
				a = std::min<uint8_t>(a + 1, 3);
				b = std::min<uint8_t>(b + 1, 3);
			}
		}
	}
	// Phase 1 (parallel): pure nearest-point queries into a candidate buffer;
	// vertices are not touched, so queries stay order-independent.
	std::vector<Mesh::Vertex> candidate(mesh.vertices.size());
	std::vector<char> hasCandidate(mesh.vertices.size(), 0);
	ParallelForPool(pool, mesh.vertices.size(), [&](std::size_t i) {
		if (creaseDegree[i] == 2 && !m.VIsBoundary(static_cast<Mesh::VIndex>(i))) {
			// a vertex inside a crease curve goes back onto the input creases (few,
			// so no warm start); only a short way, so it never jumps to another
			// crease, else it falls back to the surface
			Mesh::Type reach = std::numeric_limits<Mesh::Type>::max();
			for (const HalfMesh::HIndex iHe : m.VOutgoingHalfedges(static_cast<Mesh::VIndex>(i)))
				reach = std::min(reach, (mesh.vertices[m.HeHeadVertex(iHe)] - mesh.vertices[i]).squaredNorm());
			const TriangleBVH::NearestNeighbor nn = creaseBvh->NearestPoint(mesh.vertices[i], Mesh::Type(0.25) * std::sqrt(reach));
			if (nn.IsValid()) {
				candidate[i] = nn.nearest;
				hasCandidate[i] = 1;
				return;
			}
		}
		const TriangleBVH::NearestNeighbor nn = bvh.NearestPoint(
		    mesh.vertices[i], std::numeric_limits<Mesh::Type>::max(), projectHint[i]);
		if (nn.IsValid()) {
			candidate[i] = nn.nearest;
			projectHint[i] = nn.idxFace;
			hasCandidate[i] = 1;
		}
	});
	// Phase 2 (serial, vertex-index order => deterministic): accept each
	// candidate unless it NEWLY flattens an incident face to near-exact
	// collinearity. On thin structures a vertex's nearest original-surface
	// point can lie exactly in the plane through two of its neighbours; the
	// unchecked snap then produces a zero-area face whose edges are all of
	// ordinary length, which the length-based collapse pass can never remove
	// (measured on the challenge fixture: 2 collinear faces re-created by
	// every projection pass after smoothing had pulled them apart). Rejecting
	// the move keeps the pre-projection position, which the next smoothing
	// pass re-relaxes. Threshold: double-area below 1e-6 of the squared
	// longest edge (relative height < 1e-6) — three decades below any
	// float-robust triangle — and only when flatter than the face already was,
	// so already-degenerate neighbourhoods are not frozen in place.
	const auto flatness = [this](const Eigen::Vector3d& p, Mesh::VIndex a,
	                             Mesh::VIndex b) {
		const Eigen::Vector3d pa = mesh.vertices[a].cast<double>();
		const Eigen::Vector3d pb = mesh.vertices[b].cast<double>();
		const double n2 = (pa - p).cross(pb - p).squaredNorm(); // (2*area)^2
		const double l2 = std::max({(pa - p).squaredNorm(), (pb - p).squaredNorm(),
		                            (pa - pb).squaredNorm()});
		return std::make_pair(n2, l2);
	};
	FOREACHIDX (Mesh::VIndex, i, mesh.vertices) {
		if (!hasCandidate[i])
			continue;
		const Eigen::Vector3d cand = candidate[i].cast<double>();
		const Eigen::Vector3d old = mesh.vertices[i].cast<double>();
		bool ok = true;
		for (const HalfMesh::HIndex iHe : m.VOutgoingHalfedges(i)) {
			if (m.HeIsBoundary(iHe))
				continue;
			const Mesh::VIndex a = m.HeHeadVertex(iHe);
			const Mesh::VIndex b = m.HeHeadVertex(m.HeNext(iHe));
			const auto [n2new, l2new] = flatness(cand, a, b);
			if (n2new >= 1e-12 * l2new * l2new)
				continue; // comfortably non-degenerate
			const auto [n2old, l2old] = flatness(old, a, b);
			(void)l2old;
			if (n2new < n2old) {
				ok = false;
				break; // newly flattened -> keep the pre-projection position
			}
		}
		if (ok)
			mesh.vertices[i] = candidate[i];
	}
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Mesh::RemeshIsotropic
// Isotropic remeshing: repeated split / collapse / flip / smooth / project.
// ---------------------------------------------------------------------------
#ifdef HALFMESH_TEST_HOOKS
void Mesh::RemeshIsotropic(RemeshParams params, RemeshStats* stats)
#else
void Mesh::RemeshIsotropic(RemeshParams params)
#endif
{
	static_assert(HALFMESH_TRIS, "mesh faces must be triangs");
	if (vertices.empty() || (faces.empty() && halfMesh.Empty()))
		return;
	ASSERT(ValidateInvariants());
	// Edge lengths have no safe default (a default-constructed RemeshParams
	// zero-initializes them): a non-finite or non-positive edgeMaxLength
	// would make SplitLongEdges subdivide forever (each sweep halves lengths,
	// the threshold never wins) and a negative/NaN edgeMinLength breaks the
	// collapse criterion the same way. Refuse loudly and no-op.
	if (!std::isfinite(params.edgeMaxLength) || !(params.edgeMaxLength > 0.f) || !std::isfinite(params.edgeMinLength) || !(params.edgeMinLength >= 0.f)) {
		REPORT_WARNING("RemeshIsotropic: invalid edge-length params (min={}, max={}); no-op",
		               params.edgeMinLength, params.edgeMaxLength);
		SyncFacesOnPublicExit();
		return;
	}
	// past the no-op guards every pass relocates vertices, so authored normals
	// cannot survive; the interpolating attribute sites below then see an empty
	// array and have nothing to carry
	InvalidateVertexNormals();
	// the remesh rebuilds the surface: no element has a single source any more
	ClearOrigins();
	ListHalfEdges();
	RemeshData data(*this, params);
	InvalidateFaces();
	if (params.adapt)
		data.BuildSizingField();
	if (!params.vertexSizing.empty())
		data.AdoptSizingField();
#ifdef HALFMESH_TEST_HOOKS
	// test builds: count the operations and time the passes for `stats`
	RemeshStats acc;
	struct PassTimer
	{
		double& seconds;
		std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
		~PassTimer() { seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
	};
	#define HM_REMESH_PASS(pass) \
		const PassTimer timer{acc.pass##Seconds}
	#define HM_REMESH_COUNT(pass, ops) acc.pass##Count += (ops)
#else
	#define HM_REMESH_PASS(pass)
	#define HM_REMESH_COUNT(pass, ops) static_cast<void>(ops)
#endif
	{
		HM_REMESH_PASS(tag);
		data.TagFeatures();
	}
	for (int iter = 0; iter < params.iterations; ++iter) {
		if (params.doSplit) {
			HM_REMESH_PASS(split);
			HM_REMESH_COUNT(split, data.SplitLongEdges());
		}
		if (params.doCollapse) {
			HM_REMESH_PASS(collapse);
			HM_REMESH_COUNT(collapse, data.CollapseShortEdges());
		}
		{
			HM_REMESH_PASS(tag);
			data.RetagCreases();
		}
		if (params.doFlip) {
			HM_REMESH_PASS(flip);
			HM_REMESH_COUNT(flip, data.ImproveValence());
		}
		if (params.doSmooth) {
			HM_REMESH_PASS(smooth);
			if (params.smoothTangential)
				data.TangentialSmoothing(params.smoothIterations, params.smoothDelta);
			else
				data.VertexCoordLaplacian(params.smoothIterations, params.smoothDelta);
		}
		if (params.doProject) {
			HM_REMESH_PASS(project);
			data.ProjectVerticesToSurface();
		}
	}
#undef HM_REMESH_PASS
#undef HM_REMESH_COUNT
#ifdef HALFMESH_TEST_HOOKS
	acc.featureVertices = data.CountFeatureVertices();
	if (stats != nullptr)
		*stats = acc;
#endif
	SyncFacesOnPublicExit();
	ASSERT(ValidateInvariants());
}

Mesh::VIndex Mesh::SubdivideFaces(const std::vector<bool>& selected)
{
	SyncFaces();
	ASSERT(selected.size() == faces.size());
	halfMesh.Clear();
	if (!faceTexcoords.empty() || !faceTexblobs.empty() || !texturesDiffuse.empty())
		REPORT_WARNING("SubdivideFaces: texture attributes dropped: processing methods expect untextured meshes");
	faceTexcoords.clear();
	faceTexblobs.clear();
	texturesDiffuse.clear();
	faceNormals.clear();
	vertexNormals.clear();
	ListVertexFaces();

	// per face touched by a split, the midpoint vertex of each of its edges
	// (edge i is the one opposite corner i), and whether it is split in four
	struct SplitFace
	{
		VIndex idxVert[3] = {math::NO_ID, math::NO_ID, math::NO_ID};
		bool split = false;
	};
	// the corner of f that a (sharing an edge with f) does not have: the edge of f
	// opposite it is the shared one
	const auto sharedEdge = [](const Face& f, const Face& a) {
		for (int i = 0; i < 2; ++i) {
			const VIndex v = f[i];
			if (v != a[0] && v != a[1] && v != a[2])
				return i;
		}
		ASSERT(f[2] != a[0] && f[2] != a[1] && f[2] != a[2]);
		return 2;
	};
	std::unordered_map<FIndex, SplitFace> splits;
	splits.reserve(faces.size());
	std::unordered_map<FIndex, unsigned> counts;
	counts.reserve(12 * 3);
	const VIndex numVerticesOld = static_cast<VIndex>(vertices.size());
	const FIndex numFacesOld = static_cast<FIndex>(faces.size());
	vertices.reserve(vertices.size() * 2);
	faces.reserve(faces.size() * 3);
	const auto addVertex = [this](VIndex a, VIndex b) {
		const VIndex idx = static_cast<VIndex>(vertices.size());
		vertices.emplace_back((vertices[a] + vertices[b]) * Type(0.5));
		if (!vertexColors.empty())
			vertexColors.emplace_back(((vertexColors[a].cast<int>() + vertexColors[b].cast<int>()) / 2).cast<uint8_t>());
		VertexAttributesAppendNew();
		return idx;
	};
	for (FIndex f = 0; f < numFacesOld; ++f) {
		if (!selected[f])
			continue;
		// split the face in four by a vertex at the middle of each edge
		const Face face = faces[f];
		SplitFace& split = splits[f];
		Face newface;
		for (int i = 0; i < 3; ++i) {
			// an edge a neighbour split already has its vertex
			if (split.idxVert[i] == math::NO_ID)
				split.idxVert[i] = addVertex(face[(i + 1) % 3], face[(i + 2) % 3]);
			newface[i] = split.idxVert[i];
		}
		faces.emplace_back(newface);
		for (int i = 0; i < 3; ++i)
			faces.emplace_back(face[i], newface[(i + 2) % 3], newface[(i + 1) % 3]);
		// every piece of a face carries that face's origin
		if (!faceOrigins.empty())
			faceOrigins.resize(faces.size(), faceOrigins[f]);
		split.split = true;
		// tell the three edge-adjacent faces about their split edge
		ASSERT(counts.empty());
		for (int i = 0; i < 3; ++i)
			for (const FIndex g : vertexFaces[face[i]])
				++counts[g];
		for (const auto& gc : counts) {
			ASSERT(gc.second <= 2 || (gc.second == 3 && gc.first == f));
			if (gc.second != 2)
				continue;
			if (gc.first < f && selected[gc.first]) {
				// already split in four, and it gave this edge its vertex
				ASSERT(splits[gc.first].idxVert[sharedEdge(faces[gc.first], face)] == newface[sharedEdge(face, faces[gc.first])]);
				continue;
			}
			const VIndex idxVertex = newface[sharedEdge(face, faces[gc.first])];
			VIndex& idxSplit = splits[gc.first].idxVert[sharedEdge(faces[gc.first], face)];
			ASSERT(idxSplit == math::NO_ID || idxSplit == idxVertex);
			idxSplit = idxVertex;
		}
		counts.clear();
	}

	// the faces split on some edges only: two or three faces, or four if a
	// neighbour split every edge
	for (const auto& s : splits) {
		const SplitFace& split = s.second;
		if (split.split)
			continue;
		int indices[3], count = 0;
		for (int i = 0; i < 3; ++i)
			if (split.idxVert[i] != math::NO_ID)
				indices[count++] = i;
		ASSERT(count > 0);
		const Face face = faces[s.first];
		const VIndex* m = split.idxVert;
		switch (count) {
		case 1: {
			const int i = indices[0];
			faces.emplace_back(m[i], face[(i + 2) % 3], face[i]);
			faces.emplace_back(m[i], face[i], face[(i + 1) % 3]);
			break;
		}
		case 2:
			if (indices[0] == 0) {
				if (indices[1] == 1) {
					faces.emplace_back(m[1], m[0], face[2]);
					faces.emplace_back(face[0], face[1], m[0]);
					faces.emplace_back(face[0], m[0], m[1]);
				} else {
					faces.emplace_back(m[2], face[1], m[0]);
					faces.emplace_back(face[0], m[2], face[2]);
					faces.emplace_back(m[2], m[0], face[2]);
				}
			} else {
				ASSERT(indices[0] == 1 && indices[1] == 2);
				faces.emplace_back(face[0], m[2], m[1]);
				faces.emplace_back(m[1], face[1], face[2]);
				faces.emplace_back(m[2], face[1], m[1]);
			}
			break;
		case 3:
			faces.emplace_back(m[0], m[1], m[2]);
			for (int i = 0; i < 3; ++i)
				faces.emplace_back(face[i], m[(i + 2) % 3], m[(i + 1) % 3]);
			break;
		}
		if (!faceOrigins.empty())
			faceOrigins.resize(faces.size(), faceOrigins[s.first]);
	}

	// drop the faces that were split: swap-pop is safe while every face swapped
	// in is a new one, i.e. while more faces were added than are removed (each
	// split face adds at least two)
	ASSERT(splits.empty() || faces.size() - numFacesOld > splits.size());
	for (const auto& s : splits) {
		faces[s.first] = faces.back();
		faces.pop_back();
		if (!faceOrigins.empty()) {
			faceOrigins[s.first] = faceOrigins.back();
			faceOrigins.pop_back();
		}
	}
	vertexFaces.clear();
	ASSERT(ValidateInvariants());
	return static_cast<VIndex>(vertices.size()) - numVerticesOld;
}

} // namespace halfmesh
