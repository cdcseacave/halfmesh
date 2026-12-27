/*
* MeshHoles.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Hole filling, following the algorithm and structure of the Polygon Mesh
// Processing Library (pmp-library), file
//   src/pmp/algorithms/hole_filling.cpp  (class HoleFilling)
// which in turn implements:
//   P. Liepa, "Filling Holes in Meshes", Eurographics Symposium on Geometry
//   Processing, 2003.
//
// The pipeline per hole is:
//   1. triangulate_hole  — minimum-weight triangulation of the boundary loop by
//                          dynamic programming, minimising a (max-dihedral-angle,
//                          area) Weight lexicographically (Liepa / PMP).
//   2. refine            — isotropic remeshing of the patch (split long edges /
//                          collapse short edges / flip for valence / Laplacian
//                          relaxation / remove caps) to match the surrounding
//                          edge-length density. May add interior vertices.
//   3. fairing           — curvature-/area-minimising Laplacian smoothing of the
//                          patch-interior vertices via an Eigen SPD solve
//                          (SimplicialLDLT), following PMP's relaxation system.
//
// This is a native adaptation, not a transcription: PMP operates on an
// incremental pmp::SurfaceMesh, whereas halfmesh stores faces/vertices in flat
// arrays with a HalfMesh half-edge view rebuilt on demand. We therefore carry
// out the per-hole patch construction and refinement on a small, self-contained
// "patch" sub-mesh (positions + triangles + boundary/interior tags), then append
// the new faces (and any interior vertices) to the parent Mesh. The Weight
// struct, its lexicographic ordering, the DP, and the refine thresholds are kept
// faithful to PMP; the data-structure plumbing is halfmesh-native.

#include <halfmesh/Mesh.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/Util/Loop.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Log.h>
#include <halfmesh/Types.h>

#include "MeshRemeshShared.h"
#include "ParallelFor.h"

#include <BS_thread_pool.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <numbers>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace halfmesh {
namespace {

// ---------------------------------------------------------------------------
// HoleFilling
//
// Self-contained patch-based hole filler. Constructed from the parent Mesh and
// a boundary loop (ordered list of parent vertex indices). It builds the
// minimum-weight triangulation, optionally refines and fairs the patch, then
// the caller harvests the resulting triangles / interior vertices.
//
// Patch representation (local indices 0..P-1):
//   - points:   local vertex positions (double precision for stability)
//   - boundary_: the first B entries (0..B-1) are the hole-boundary vertices, in
//                loop order; they map back to parent vertices via parentVidx
//                and are "locked" (never moved, never collapsed away).
//   - vlocked:  true for the original boundary vertices (locked), false for any
//                interior vertex added during refine.
//   - tris:     patch triangles as triples of local indices.
//   - parentVidx: parent Mesh vertex index for boundary vertices, NO_ID for
//                interior vertices created during refine.
// ---------------------------------------------------------------------------
class HoleFilling
{
	public:
	using Type = Mesh::Type;
	using VIndex = Mesh::VIndex;
	using FIndex = Mesh::FIndex;
	using Point = Eigen::Matrix<double, 3, 1>;

	// mesh:      parent mesh (read for boundary positions / opposite normals)
	// loop:      ordered parent vertex indices forming the boundary loop
	// oppNorms: outward normal of the existing face opposite boundary edge
	//            (loop[i] -> loop[i+1]); used as the dihedral neighbour for the
	//            corresponding boundary edge (PMP opposite_normal()).
	// aliases:   (loop index, parent vertex) pairs naming further coincident
	//            copies of a loop vertex that are welded into it after the fill
	//            (a lobe of a pinched loop); their edges count as its own.
	HoleFilling(const Mesh& mesh,
	            const std::vector<VIndex>& loop,
	            const std::vector<Point>& oppNorms,
	            const std::vector<std::pair<int, VIndex>>& aliases = {}) :
	    nb(static_cast<int>(loop.size())), hm(&mesh.halfMesh), pverts(&mesh.vertices),
	    oppNorms(oppNorms), aliases(aliases)
	{
		points.reserve(loop.size());
		parentVidx.reserve(loop.size());
		vlocked.reserve(loop.size());
		for (VIndex v : loop) {
			const Mesh::Vertex& p = mesh.vertices[v];
			points.emplace_back(p.x(), p.y(), p.z());
			parentVidx.emplace_back(v);
			vlocked.emplace_back(true);
		}
		BuildInteriorEdgeTable();
	}

	// Run stage 1 (always), plus refine/fair when requested.
	// Returns false only if the minimum-weight triangulation failed to produce
	// any triangle (degenerate / non-simple loop).
	bool Fill(bool doRefine, bool doFair)
	{
		if (!TriangulateHole())
			return false;
		if (doRefine)
			Refine(doFair);
		return true;
	}

	// Number of boundary vertices (locked, already in the parent mesh).
	int NumBoundary() const { return nb; }
	// Parent vertex index for local boundary vertex i (0..nb-1).
	VIndex ParentVertex(int i) const { return parentVidx[i]; }
	// Interior vertices added during refine (local indices nb..P-1).
	int NumInterior() const { return static_cast<int>(points.size()) - nb; }
	Mesh::Vertex InteriorPoint(int k) const
	{
		const Point& p = points[nb + k];
		return Mesh::Vertex(static_cast<Type>(p.x()),
		                    static_cast<Type>(p.y()),
		                    static_cast<Type>(p.z()));
	}
	const std::vector<Eigen::Matrix<int, 3, 1>>& Triangles() const { return tris; }

	private:
	// ---- Weight (faithful to PMP HoleFilling::Weight) ----
	struct Weight
	{
		Weight(double angle = std::numeric_limits<double>::max(),
		       double area = std::numeric_limits<double>::max()) :
		    angle(angle), area(area) {}

		Weight operator+(const Weight& rhs) const
		{
			return Weight(std::max(angle, rhs.angle), area + rhs.area);
		}
		bool operator<(const Weight& rhs) const
		{
			return (angle < rhs.angle || (angle == rhs.angle && area < rhs.area));
		}
		double angle;
		double area;
	};

	// ---- geometry helpers (faithful to PMP) ----
	static double ComputeArea(const Point& a, const Point& b, const Point& c)
	{
		// PMP uses squared norm of the cross product as the area term.
		return (b - a).cross(c - a).squaredNorm();
	}
	static Point ComputeNormal(const Point& a, const Point& b, const Point& c)
	{
		return (b - a).cross(c - a).normalized();
	}
	static double ComputeAngle(const Point& n1, const Point& n2)
	{
		return 1.0 - n1.dot(n2);
	}

	// Does an *interior* (non-boundary) edge already exist between the parent
	// vertices of boundary indices i,j?  Faithful to PMP HoleFilling
	// is_interior_edge() and to halfmesh's HalfMesh::TriangulateHole: an existing
	// edge that is itself a mesh boundary edge (the hole's own boundary edges) is
	// *not* an interior edge and so does not forbid the diagonal; an existing
	// interior edge would make the diagonal a duplicate -> forbidden (infinite
	// weight). This correctly handles pinched / adjacent holes where two
	// boundary vertices are already joined through the surrounding mesh.
	//
	// Precomputed once (BuildInteriorEdgeTable) into an nb x nb bitset so the
	// O(n^3) DP does three O(1) table lookups per candidate instead of three
	// parent-mesh half-edge fan walks (hm->EEdge). The predicate is identical, so
	// the triangulation is bit-for-bit unchanged.
	bool IsInteriorEdge(int i, int j) const
	{
		return interiorEdge[i][j] != 0;
	}

	// Fill interiorEdge[i][j] = 1 iff an existing *interior* (non-boundary)
	// parent edge joins the parent vertices of loop indices i and j. Loops that
	// reach HoleFilling are pre-validated simple, so a single-valued parent-vidx
	// hash suffices. Each boundary vertex's outgoing half-edges are enumerated
	// once: O(sum deg) total, replacing O(n^3) EEdge walks.
	void BuildInteriorEdgeTable()
	{
		const int n = nb;
		interiorEdge.assign(n, std::vector<char>(n, 0));
		std::unordered_map<VIndex, int> local;
		local.reserve(static_cast<std::size_t>(n) * 2 + aliases.size());
		for (int i = 0; i < n; ++i)
			if (parentVidx[i] != math::NO_ID)
				local.emplace(parentVidx[i], i);
		for (const auto& [i, copy] : aliases)
			local.emplace(copy, i);
		const auto MarkInteriorEdges = [&](int i, VIndex a) {
			for (const HalfMesh::HIndex he : hm->VOutgoingHalfedges(a)) {
				const auto it = local.find(hm->HeHeadVertex(he));
				if (it == local.end() || it->second == i)
					continue;
				if (!hm->EIsBoundary(hm->HeEdge(he)))
					interiorEdge[i][it->second] = 1; // interior edge -> forbidden
			}
		};
		for (int i = 0; i < n; ++i)
			if (parentVidx[i] != math::NO_ID)
				MarkInteriorEdges(i, parentVidx[i]);
		for (const auto& [i, copy] : aliases)
			MarkInteriorEdges(i, copy);
		// A loop vertex becomes a full interior vertex once THIS hole is filled iff
		// its only boundary wedge is this hole (exactly one outgoing boundary
		// half-edge). Such vertices are scored against interior target valence 6;
		// vertices that stay on another boundary keep target 4 (PMP full-mesh rule).
		becomesInterior.assign(n, false);
		for (int i = 0; i < n; ++i) {
			if (parentVidx[i] == math::NO_ID)
				continue;
			int nbHe = 0;
			for (const HalfMesh::HIndex he : hm->VOutgoingHalfedges(parentVidx[i]))
				if (hm->HeIsBoundary(he))
					++nbHe;
			becomesInterior[i] = (nbHe == 1);
		}
	}

	// opposite normal for boundary edge (i-1 -> i): the existing face across it.
	// PMP indexes opposite_normal(i) = normal of face across halfedge hole_[i],
	// where hole_[i] is the boundary halfedge whose head is vertex i. Our
	// oppNorms[e] is the normal across boundary edge loop[e]->loop[e+1].
	// The halfedge with head i is edge (i-1 -> i) == oppNorms[(i-1+n)%n].
	Point OppositeNormal(int i) const
	{
		const int n = nb;
		return oppNorms[(i - 1 + n) % n];
	}

	Weight ComputeWeight(int i, int j, int k) const
	{
		// forbid diagonals that coincide with an existing edge
		if (IsInteriorEdge(i, j) || IsInteriorEdge(j, k) || IsInteriorEdge(k, i))
			return {};

		const Point& a = points[i];
		const Point& b = points[j];
		const Point& c = points[k];

		const double area = ComputeArea(a, b, c);

		// A collinear triple has an exactly-zero cross product: ComputeNormal's
		// normalized() then yields NaN, ComputeAngle propagates it, and
		// std::max(0.0, NaN) silently DISCARDS it -- the degenerate triangle
		// would score as perfect (angle=0, area=0) and win the DP on both keys.
		// Forbid it outright (same sentinel as the interior-edge case above).
		// `area` is the squared cross norm (length^4 units); dividing by the
		// squared max squared-edge-length makes the guard dimensionless --
		// area / maxEdgeSq^2 <= sin^2(corner angle) -- so it rejects by SHAPE
		// (near-collinearity, angle <~ 1e-6 rad) at any mesh scale, where an
		// absolute threshold wrongly refused every triangle on meshes smaller
		// than ~1e-3 units. Coincident points (maxEdgeSq == 0) and NaN inputs
		// still fail the comparison and are refused.
		const double maxEdgeSq = std::max({(b - a).squaredNorm(),
		                                   (c - b).squaredNorm(),
		                                   (a - c).squaredNorm()});
		if (!(area > 1e-12 * maxEdgeSq * maxEdgeSq))
			return {};

		double angle = 0.0;
		const Point n = ComputeNormal(a, b, c);
		Point n2;

		// ...neighbour to (i,j): the (i,j) sub-polygon's chosen triangle normal,
		// cached when weight[i][j] was finalized (sentinel for an all-forbidden
		// span, which lives only inside an already-infinite branch, so the selected
		// weights are unchanged and never read points[-1]).
		n2 = (i + 1 == j) ? OppositeNormal(j) : normal[i][j];
		angle = std::max(angle, ComputeAngle(n, n2));

		// ...neighbour to (j,k)
		n2 = (j + 1 == k) ? OppositeNormal(k) : normal[j][k];
		angle = std::max(angle, ComputeAngle(n, n2));

		// ...neighbour to (k,i) only for the closing edge (0, n-1)
		if (i == 0 && k + 1 == nb) {
			n2 = OppositeNormal(0);
			angle = std::max(angle, ComputeAngle(n, n2));
		}

		return {angle, area};
	}

	// Liepa / PMP minimum-weight triangulation by dynamic programming.
	bool TriangulateHole()
	{
		const int n = nb;
		if (n < 3)
			return false;

		weight.assign(n, std::vector<Weight>(n, Weight()));
		index.assign(n, std::vector<int>(n, 0));
		// Cache the chosen sub-triangle normal per interval (i,j), filled as
		// weight[i][j] is finalized so ComputeWeight reads it instead of
		// re-normalizing a cross product it already computed. Sentinel (zero) for
		// spans with no valid split (index==-1): those only feed infinite-weight
		// branches, so the selected triangulation is unchanged.
		normal.assign(n, std::vector<Point>(n, Point::Zero()));

		// initialize 2-gons
		for (int i = 0; i < n - 1; ++i) {
			weight[i][i + 1] = Weight(0, 0);
			index[i][i + 1] = -1;
		}

		// n-gons with n>2
		for (int j = 2; j < n; ++j) {
			for (int i = 0; i < n - j; ++i) {
				const int k = i + j;
				Weight wmin = Weight();
				int imin = -1;
				for (int m = i + 1; m < k; ++m) {
					const Weight w =
					    weight[i][m] + ComputeWeight(i, m, k) + weight[m][k];
					if (w < wmin) {
						wmin = w;
						imin = m;
					}
				}
				weight[i][k] = wmin;
				index[i][k] = imin;
				if (imin >= 0)
					normal[i][k] = ComputeNormal(points[i], points[imin], points[k]);
			}
		}

		// emit triangles (iterative split, as PMP)
		std::vector<std::pair<int, int>> todo;
		todo.reserve(n);
		todo.emplace_back(0, n - 1);
		while (!todo.empty()) {
			const std::pair<int, int> tri = todo.back();
			todo.pop_back();
			const int start = tri.first;
			const int end = tri.second;
			if (end - start < 2)
				continue;
			const int split = index[start][end];
			if (split < 0)
				return false; // no valid triangulation
			tris.emplace_back(start, split, end);
			todo.emplace_back(start, split);
			todo.emplace_back(split, end);
		}

		weight.clear();
		index.clear();
		normal.clear();
		return !tris.empty();
	}

	// -----------------------------------------------------------------------
	// Patch adjacency (rebuilt from tris on demand). Edges are undirected pairs
	// (min,max) of local vertex indices. We track, per directed corner, enough
	// to perform flips and to identify interior vs boundary edges.
	// -----------------------------------------------------------------------
	struct EdgeKey
	{
		int a, b;
		EdgeKey(int x, int y) :
		    a(std::min(x, y)), b(std::max(x, y)) {}
		bool operator<(const EdgeKey& o) const
		{
			return a < o.a || (a == o.a && b < o.b);
		}
	};

	// One entry per undirected patch edge: the first two incident triangles (in
	// triangle-scan order) plus the incidence count. count>2 (non-manifold) edges
	// are kept only as a count so the size()!=2 guards still fire; patch edges have
	// at most two incident triangles in practice.
	struct EdgeEntry
	{
		EdgeKey key;
		int t0, t1;
		int count;
	};

	// The undirected-edge table of the patch as it stands: a flat vector sorted
	// by EdgeKey — same iteration order as the old std::map (so refine output is
	// byte-identical) but without per-edge red-black-tree node / std::vector<int>
	// heap allocations. The triangles of an edge are listed in triangle-scan
	// order, which the flip/cap winding (t0 then t1) depends on. The table is
	// kept with the triangles it was built from: a sweep that changes nothing
	// leaves the next sweep its table. The reference holds until the next call.
	const std::vector<EdgeEntry>& EdgeTable()
	{
		if (tableBuilt && tableTris.size() == tris.size() && std::memcmp(tableTris.data(), tris.data(), tris.size() * sizeof(tris[0])) == 0)
			return table;
		tableBuilt = true;
		tableTris = tris;
		tableCorners.clear();
		tableCorners.reserve(tris.size() * 3);
		for (int t = 0; t < static_cast<int>(tris.size()); ++t) {
			const auto& f = tris[t];
			for (int e = 0; e < 3; ++e)
				tableCorners.emplace_back(EdgeKey(f[e], f[(e + 1) % 3]), t);
		}
		// (by triangle within an edge: what a stable sort by edge gave)
		std::sort(tableCorners.begin(), tableCorners.end(),
		          [](const std::pair<EdgeKey, int>& x, const std::pair<EdgeKey, int>& y) {
			          return x.first < y.first || (!(y.first < x.first) && x.second < y.second);
		          });
		const std::vector<std::pair<EdgeKey, int>>& flat = tableCorners;
		std::vector<EdgeEntry>& tbl = table;
		tbl.clear();
		tbl.reserve(flat.size());
		for (std::size_t i = 0; i < flat.size();) {
			std::size_t j = i;
			EdgeEntry e{flat[i].first, flat[i].second, -1, 0};
			while (j < flat.size() && !(flat[i].first < flat[j].first) && !(flat[j].first < flat[i].first)) {
				if (e.count == 0)
					e.t0 = flat[j].second;
				else if (e.count == 1)
					e.t1 = flat[j].second;
				++e.count;
				++j;
			}
			tbl.push_back(e);
			i = j;
		}
		return table;
	}

	// Does the (sorted) edge table contain edge (x,y)?  Binary search by EdgeKey.
	bool EdgeExists(const std::vector<EdgeEntry>& tbl, int x, int y) const
	{
		const EdgeKey k(x, y);
		int lo = 0, hi = static_cast<int>(tbl.size());
		while (lo < hi) {
			const int mid = (lo + hi) / 2;
			if (tbl[mid].key < k)
				lo = mid + 1;
			else
				hi = mid;
		}
		return lo < static_cast<int>(tbl.size()) && !(k < tbl[lo].key) && !(tbl[lo].key < k);
	}

	double EdgeLen(int a, int b) const { return (points[a] - points[b]).norm(); }

	// Edges added by the flips of the current sweep. A sweep tests each new edge
	// against its start-of-sweep table, which cannot see them, and two
	// triangle-disjoint flips can share both opposite corners: both would add the
	// same edge, leaving it on four triangles, and the patch is then rejected.
	using EdgeSet = std::unordered_set<std::uint64_t>;
	static std::uint64_t EdgeId(int x, int y)
	{
		const EdgeKey k(x, y);
		return (static_cast<std::uint64_t>(k.a) << 32) | static_cast<std::uint32_t>(k.b);
	}

	// May a flip add edge c-d? Not if c and d are already joined: in the patch
	// (the sweep's table, or an edge an earlier flip of the sweep added) or
	// through the parent mesh's interior.
	bool FlipEdgeFree(const std::vector<EdgeEntry>& tbl, const EdgeSet& added, int c, int d) const
	{
		return !EdgeExists(tbl, c, d) && !added.contains(EdgeId(c, d)) && !(c < nb && d < nb && IsInteriorEdge(c, d));
	}

	// -----------------------------------------------------------------------
	// Refine — isotropic remeshing of the patch (PMP refine()).
	// -----------------------------------------------------------------------
	void Refine(bool doFair)
	{
		const int n = nb;
		double meanLength = 0.0;
		for (int i = 0; i < n; ++i)
			meanLength += EdgeLen(i, (i + 1) % n);
		meanLength /= static_cast<double>(n);
		if (meanLength <= 0.0)
			return;

		// Bound the refined patch's triangle count: the density target above
		// comes from the hole BOUNDARY's mean edge length, which says nothing
		// about the patch's area, so a large-area hole rimmed by fine edges
		// requests an unbounded refinement (measured on the challenge fixture's
		// 2,739-edge outer scan boundary: 2,737 Liepa triangles split past
		// 701,000 and every subsequent O(T log T) pass ground for >15 minutes).
		// Floor the target edge length so ~budget triangles cover the patch
		// area. Refined edges settle near ~1.1x the target (between the 0.7x
		// collapse and 1.5x split thresholds), giving a mean triangle area of
		// ~0.54 * target^2 (measured on the hemisphere regression test).
		// Disk-like holes density-match to ~nb^2/5 triangles and are
		// unaffected up to nb ~ 280.
		{
			double area = 0.0;
			for (const auto& t : tris)
				area += 0.5 * (points[t[1]] - points[t[0]]).cross(points[t[2]] - points[t[0]]).norm();
			const double budget = std::max(16384.0, 8.0 * n);
			const double lBudget = std::sqrt(area / (0.54 * budget));
			if (lBudget > meanLength) {
				REPORT_STATUS("CloseHoles: coarsening the patch of a {}-edge hole "
				              "(area {:g}) to ~{} triangles",
				              n, area, static_cast<unsigned>(budget));
				meanLength = lBudget;
			}
		}

		const double minLength = 0.7 * meanLength;
		const double maxLength = 1.5 * meanLength;

		for (int iter = 0; iter < 10; ++iter) {
			SplitLongEdges(maxLength);
			CollapseShortEdges(minLength);
			FlipEdges();
			Relaxation();
		}
		RemoveCaps();
		if (doFair)
			Fairing();
	}

	// Split patch edges longer than lmax by inserting their midpoint (PMP
	// split_long_edges). Boundary edges of the hole are left intact (PMP elocked_
	// guard). Each pass builds the edge map once and processes every currently
	// long edge whose triangles have not yet been touched this pass, deferring
	// newly-created edges to the next pass (mirrors PMP's sweep-and-repeat).
	void SplitLongEdges(double lmax)
	{
		const double lmaxSq = lmax * lmax;
		for (int pass = 0; pass < 10; ++pass) {
			const std::vector<EdgeEntry>& tbl = EdgeTable();
			std::vector<char> triDirty(tris.size(), 0);
			bool ok = true;

			for (const auto& e : tbl) {
				const int a = e.key.a;
				const int b = e.key.b;
				if (IsOriginalBoundaryEdge(a, b))
					continue;
				if ((points[a] - points[b]).squaredNorm() <= lmaxSq)
					continue;
				if (e.count > 2)
					continue; // non-manifold patch edge
				const int inc[2] = {e.t0, e.t1};
				bool touched = false;
				for (int i = 0; i < e.count; ++i)
					if (inc[i] >= static_cast<int>(triDirty.size()) || triDirty[inc[i]]) {
						touched = true;
						break;
					}
				if (touched)
					continue;

				const int mid = static_cast<int>(points.size());
				points.emplace_back(0.5 * (points[a] + points[b]));
				vlocked.emplace_back(false);
				parentVidx.emplace_back(math::NO_ID);
				for (int i = 0; i < e.count; ++i) {
					triDirty[inc[i]] = 1;
					SplitTriangleAtEdge(inc[i], a, b, mid);
				}
				ok = false;
			}
			if (ok)
				break;
		}
	}

	// Replace triangle t (which contains edge a-b) by two triangles using mid.
	void SplitTriangleAtEdge(int t, int a, int b, int mid)
	{
		auto& f = tris[t];
		// find local positions of a and b
		int ia = -1, ib = -1;
		for (int e = 0; e < 3; ++e) {
			if (f[e] == a)
				ia = e;
			if (f[e] == b)
				ib = e;
		}
		ASSERT(ia >= 0 && ib >= 0);
		const int ic = 3 - ia - ib; // the third corner
		const int c = f[ic];
		// preserve orientation: original winding f[0],f[1],f[2].
		// Triangle (a, b, c) in original order -> (a, mid, c) and (mid, b, c).
		// Determine the directed order a->b in the face winding.
		bool aBeforeB = ((ia + 1) % 3 == ib);
		if (aBeforeB) {
			// ... a -> b ... with c the remaining vertex
			tris[t] = Eigen::Matrix<int, 3, 1>(a, mid, c);
			tris.emplace_back(mid, b, c);
		} else {
			// b -> a in winding
			tris[t] = Eigen::Matrix<int, 3, 1>(b, mid, c);
			tris.emplace_back(mid, a, c);
		}
	}

	// Collapse patch edges shorter than lmin (PMP collapse_short_edges). Only an
	// unlocked endpoint may be removed; never collapse onto/away a locked
	// (boundary) vertex pair, and never if it would invert the patch.
	//
	// Each pass applies EVERY non-conflicting collapse in the snapshot, mirroring
	// FlipEdges' batching, instead of one-collapse-then-rebuild: marking the whole
	// one-ring of each removed vertex dirty keeps the batched collapses vertex- (and
	// hence triangle-) disjoint, so they commute and CollapseOk stays valid for each
	// against the snapshot. The old code applied one collapse per O(T log T) rebuild
	// (capped at 10 per refine iteration), starving collapses on large patches.
	void CollapseShortEdges(double lmin)
	{
		const double lminSq = lmin * lmin;
		for (int pass = 0; pass < 10; ++pass) {
			const std::vector<EdgeEntry>& tbl = EdgeTable();
			// Per-wave vertex->incident-triangle adjacency (indices into tris).
			// Valid for the whole harvest loop below: collapses are only *collected*
			// here; tris/points are mutated exclusively by ApplyCollapses, AFTER the
			// loop. Rebuilt each pass so CollapseOk never reads it stale. Patch
			// triangles are non-degenerate, so each triangle contributes its index
			// once to each of its three (distinct) corners; v2t[v] is thus ascending.
			// Built for the first short edge that may collapse: most waves have none.
			std::vector<std::vector<int>> v2t;
			std::vector<char> vDirty(points.size(), 0);
			std::vector<std::pair<int, int>> collapses; // (remove, keep), disjoint

			for (const auto& e : tbl) {
				if (e.count != 2)
					continue; // only interior edges
				const int a = e.key.a;
				const int b = e.key.b;
				if ((points[a] - points[b]).squaredNorm() >= lminSq)
					continue;
				int remove = -1, keep = -1;
				if (!vlocked[a]) {
					remove = a;
					keep = b;
				} else if (!vlocked[b]) {
					remove = b;
					keep = a;
				}
				if (remove < 0)
					continue;
				if (vDirty[a] || vDirty[b])
					continue;
				if (v2t.empty()) {
					v2t.resize(points.size());
					for (int t = 0; t < static_cast<int>(tris.size()); ++t) {
						const auto& f = tris[t];
						v2t[f[0]].push_back(t);
						v2t[f[1]].push_back(t);
						v2t[f[2]].push_back(t);
					}
				}
				if (!CollapseOk(remove, keep, v2t))
					continue;
				// mark the one-ring of `remove` dirty so no conflicting collapse
				// joins this batch (keeps the batch vertex/triangle-disjoint). Same
				// vertex set as scanning all of tris, via the per-wave adjacency.
				for (const int t : v2t[remove]) {
					const auto& f = tris[t];
					vDirty[f[0]] = vDirty[f[1]] = vDirty[f[2]] = 1;
				}
				collapses.emplace_back(remove, keep);
			}
			if (collapses.empty())
				break; // converged — a further pass would redo the full O(V+T)
			// ApplyCollapses compaction as pure identity work
			ApplyCollapses(collapses);
		}
	}

	// Apply a batch of vertex-disjoint collapses at once: relabel each removed
	// vertex to its kept vertex in every triangle, drop the (now-degenerate)
	// collapsed triangles, then compact the removed vertex slots in a single sweep
	// (highest index first, so swap-compaction never moves a slot still to remove).
	// One edge-map rebuild thus handles k collapses instead of k rebuilds.
	void ApplyCollapses(const std::vector<std::pair<int, int>>& collapses)
	{
		std::vector<int> vmap(points.size());
		for (int i = 0; i < static_cast<int>(vmap.size()); ++i)
			vmap[i] = i;
		for (const auto& c : collapses)
			vmap[c.first] = c.second; // disjoint -> no chaining

		std::vector<Eigen::Matrix<int, 3, 1>> kept;
		kept.reserve(tris.size());
		for (auto f : tris) {
			for (int e = 0; e < 3; ++e)
				f[e] = vmap[f[e]];
			if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0])
				continue; // collapsed pair -> degenerate, dropped
			kept.push_back(f);
		}
		tris.swap(kept);

		std::vector<int> removed;
		removed.reserve(collapses.size());
		for (const auto& c : collapses)
			removed.push_back(c.first);
		std::sort(removed.begin(), removed.end());
		// Batched swap-with-last compaction: each removed slot (highest first)
		// is refilled by the current last vertex, but the triangle relabel
		// happens ONCE at the end. The per-removal relabel was
		// O(collapses * T) — measured 9.6 s for a single 23k-collapse wave on a
		// 266k-triangle patch (the split cascade overshoots far above the final
		// patch size, so T is large exactly when collapses are many). Chained
		// moves (a moved-in survivor becoming `last` later) are resolved through
		// the occupant map.
		std::vector<int> finalIdx(points.size());
		std::vector<int> occupant(points.size());
		for (int i = 0; i < static_cast<int>(points.size()); ++i)
			finalIdx[i] = occupant[i] = i;
		int last = static_cast<int>(points.size()) - 1;
		for (auto it = removed.rbegin(); it != removed.rend(); ++it) {
			const int idx = *it;
			if (idx != last) {
				points[idx] = points[last];
				vlocked[idx] = vlocked[last];
				parentVidx[idx] = parentVidx[last];
				const int v = occupant[last];
				finalIdx[v] = idx;
				occupant[idx] = v;
			}
			--last;
		}
		points.resize(last + 1);
		vlocked.resize(last + 1);
		parentVidx.resize(last + 1);
		for (auto& f : tris)
			for (int e = 0; e < 3; ++e)
				f[e] = finalIdx[f[e]];
	}

	// Would collapsing `remove` onto `keep` keep the patch valid (no inverted /
	// degenerate triangle, no non-manifold fold, no duplicate face)? Geometric
	// guard analogous to PMP relying on SurfaceMesh::is_collapse_ok.
	// `v2t` is the per-wave vertex->incident-triangle adjacency built by the caller
	// (CollapseShortEdges) against the current tris/points snapshot; both scans
	// below need only the triangles around `remove`/`keep`, so this replaces the old
	// O(V*T) / O(T) full-tris sweeps with O(deg) work. It is a pure function of the
	// same inputs and produces the same booleans, so the predicate is bit-identical.
	bool CollapseOk(int remove, int keep,
	                const std::vector<std::vector<int>>& v2t) const
	{
		ASSERT(v2t.size() == points.size());
		ASSERT(remove >= 0 && keep >= 0 && remove != keep);
		// Freshness: every triangle v2t claims for `remove` must still contain
		// `remove`. v2t is snapshot-derived — sound only while tris is untouched
		// during the harvest loop (ApplyCollapses runs after it) and batched
		// collapses stay disjoint (vDirty marking); this catches an edit that
		// breaks either.
		ASSERT([&]() {
			for (const int t : v2t[remove]) {
				const auto& f = tris[t];
				if (f[0] != remove && f[1] != remove && f[2] != remove)
					return false;
			}
			return true;
		}());
		// Link condition: `remove` and `keep` may share at most the two common
		// neighbours forming the two triangles on edge remove-keep. More would
		// collapse two surviving triangles onto the same vertex triple -> duplicate
		// patch faces (the recent flip gate has an equivalent already-exists guard).
		// Compute the one-ring neighbour set of each endpoint (the other two corners
		// of every incident triangle, deduplicated) and count common neighbours. Each
		// common vertex is counted ONCE regardless of how many triangles witness it,
		// exactly as the old per-vertex outer loop did.
		const auto Ring = [&](int v, std::vector<int>& out) {
			out.clear();
			for (const int t : v2t[v]) {
				const auto& f = tris[t];
				for (int e = 0; e < 3; ++e)
					if (f[e] != v)
						out.push_back(f[e]);
			}
			std::sort(out.begin(), out.end());
			out.erase(std::unique(out.begin(), out.end()), out.end());
		};
		std::vector<int> nr, nk;
		Ring(remove, nr);
		Ring(keep, nk);
		int common = 0;
		for (std::size_t i = 0, j = 0; i < nr.size() && j < nk.size();) {
			if (nr[i] < nk[j]) {
				++i;
			} else if (nk[j] < nr[i]) {
				++j;
			} else {
				// common neighbour; remove/keep can never land here (each Ring
				// excludes its own vertex), but keep the w!=remove,keep guard to
				// mirror the old skip exactly.
				if (nr[i] != remove && nr[i] != keep && ++common > 2)
					return false;
				++i;
				++j;
			}
		}
		if (keep < nb) {
			for (const int w : nr)
				if (w < nb && w != keep && IsInteriorEdge(keep, w))
					return false;
		}
		// Fold-over / degeneracy: only triangles incident to `remove` can change.
		// Iterating v2t[remove] (ascending triangle index) visits exactly the same
		// triangles in the same order as the old full-tris scan filtered by
		// has_remove, so the per-triangle FP test below is byte-for-byte identical.
		for (const int t : v2t[remove]) {
			const auto& f = tris[t];
			bool hasKeep = false;
			for (int e = 0; e < 3; ++e)
				if (f[e] == keep)
					hasKeep = true;
			if (hasKeep)
				continue; // this triangle is removed by the collapse
			// simulate substitution remove->keep; the surviving triangle must be
			// non-degenerate AND keep its orientation (newNormal.dot(oldNormal) > 0),
			// mirroring FlipGeometryOk. A pure degeneracy test let fold-overs pass.
			Point pOld[3], pNew[3];
			for (int e = 0; e < 3; ++e) {
				pOld[e] = points[f[e]];
				pNew[e] = (f[e] == remove) ? points[keep] : points[f[e]];
			}
			const Point oldN = (pOld[1] - pOld[0]).cross(pOld[2] - pOld[0]);
			const Point newN = (pNew[1] - pNew[0]).cross(pNew[2] - pNew[0]);
			if (!(newN.squaredNorm() > 0.0))
				return false; // degenerate
			if (newN.dot(oldN) <= 0.0)
				return false; // fold-over
		}
		return true;
	}

	// Remove an interior vertex slot by swapping the last vertex into it.

	// Flip interior edges to improve vertex valence (PMP flip_edges). Each pass
	// sweeps all edges once over a snapshot map and applies every improving flip
	// whose two triangles are still untouched, then repeats (no mid-sweep
	// rebuild -> no iterator invalidation, no quadratic blow-up).
	void FlipEdges()
	{
		// Full-mesh valence seed for locked boundary vertices: their parent one-ring
		// degree minus the two loop edges (re-counted from the patch emap below), so
		// a boundary vertex is scored against its true post-fill valence instead of
		// appearing under-connected (2-3 vs target) and attracting patch diagonals
		// onto an already-crowded surrounding fan. Matches PMP's full-mesh valence.
		std::vector<int> bseed(nb);
		for (int i = 0; i < nb; ++i)
			bseed[i] = static_cast<int>(hm->VDegree(parentVidx[i])) - 2;
		for (const auto& [i, copy] : aliases)
			bseed[i] += static_cast<int>(hm->VDegree(copy));
		EdgeSet added;
		for (int pass = 0; pass < 10; ++pass) {
			const std::vector<EdgeEntry>& tbl = EdgeTable();
			added.clear();
			std::vector<int> valence(points.size(), 0);
			for (int i = 0; i < nb; ++i)
				valence[i] = bseed[i];
			for (const auto& e : tbl) {
				++valence[e.key.a];
				++valence[e.key.b];
			}
			std::vector<char> triDirty(tris.size(), 0);
			bool flippedAny = false;

			for (const auto& e : tbl) {
				if (e.count != 2)
					continue;
				const int a = e.key.a;
				const int b = e.key.b;
				if (IsOriginalBoundaryEdge(a, b))
					continue;
				const int t0 = e.t0;
				const int t1 = e.t1;
				if (triDirty[t0] || triDirty[t1])
					continue;
				const int c = OppositeCorner(t0, a, b);
				const int d = OppositeCorner(t1, a, b);
				if (c < 0 || d < 0 || c == d)
					continue;
				if (!FlipEdgeFree(tbl, added, c, d))
					continue;
				if (!FlipImprovesValence(a, b, c, d, valence))
					continue;
				if (!FlipGeometryOk(t0, t1, a, b, c, d))
					continue;
				DoFlip(t0, t1, a, b, c, d);
				added.insert(EdgeId(c, d));
				triDirty[t0] = triDirty[t1] = 1;
				--valence[a];
				--valence[b];
				++valence[c];
				++valence[d];
				flippedAny = true;
			}
			if (!flippedAny)
				break;
		}
	}

	// optimal valence: 6 interior, 6 for a boundary vertex that becomes interior
	// once this hole is filled (its only boundary was this hole), else 4 (stays on
	// another boundary) — PMP scores hole-boundary vertices at their post-fill
	// valence, not the locked-boundary default.
	int OptValence(int v, const std::vector<int>&) const
	{
		if (v < nb)
			return detail::IdealValence(!becomesInterior[v]);
		return detail::IdealValence(vlocked[v]);
	}

	bool FlipImprovesValence(int a, int b, int c, int d,
	                         const std::vector<int>& valence) const
	{
		return detail::FlipImprovesValence(
		    valence[a], valence[b], valence[c], valence[d],
		    OptValence(a, valence), OptValence(b, valence),
		    OptValence(c, valence), OptValence(d, valence));
	}

	bool FlipGeometryOk(int t0, int t1, int a, int b, int c, int d) const
	{
		// The two new triangles (with the exact winding DoFlip will assign) must
		// be non-degenerate AND keep the local orientation: flipping a-b -> c-d
		// across a non-planar quad can fold a triangle over, which the old
		// degeneracy-only test let through (the remesher's TestEdgeFlip applies
		// the same normal-consistency gate).
		auto triNormal = [&](int i, int j, int k) {
			return Eigen::Vector3d(
			    (points[j] - points[i]).cross(points[k] - points[i]));
		};
		Eigen::Vector3d new0, new1;
		if (DirectedAB(t0, a, b)) {
			new0 = triNormal(a, d, c);
			new1 = triNormal(b, c, d);
		} else {
			new0 = triNormal(b, d, c);
			new1 = triNormal(a, c, d);
		}
		if (!(new0.squaredNorm() > 0.0) || !(new1.squaredNorm() > 0.0))
			return false;
		const auto& f0 = tris[t0];
		const auto& f1 = tris[t1];
		const Eigen::Vector3d oldN = triNormal(f0[0], f0[1], f0[2]) + triNormal(f1[0], f1[1], f1[2]);
		return new0.dot(oldN) > 0.0 && new1.dot(oldN) > 0.0;
	}

	int OppositeCorner(int t, int a, int b) const
	{
		const auto& f = tris[t];
		for (int e = 0; e < 3; ++e)
			if (f[e] != a && f[e] != b)
				return f[e];
		return -1;
	}

	void DoFlip(int t0, int t1, int a, int b, int c, int d)
	{
		// Replace edge a-b by c-d. Preserve orientation by inheriting winding
		// from the two original triangles: t0 = (a,b,c)-ish, t1 = (b,a,d)-ish.
		// Build new triangles (a,d,c) and (b,c,d) consistent with the originals.
		// Determine directed order of a->b in t0.
		bool aBeforeBT0 = DirectedAB(t0, a, b);
		if (aBeforeBT0) {
			tris[t0] = Eigen::Matrix<int, 3, 1>(a, d, c);
			tris[t1] = Eigen::Matrix<int, 3, 1>(b, c, d);
		} else {
			tris[t0] = Eigen::Matrix<int, 3, 1>(b, d, c);
			tris[t1] = Eigen::Matrix<int, 3, 1>(a, c, d);
		}
	}

	bool DirectedAB(int t, int a, int b) const
	{
		const auto& f = tris[t];
		for (int e = 0; e < 3; ++e)
			if (f[e] == a)
				return f[(e + 1) % 3] == b;
		return false;
	}

	// Membrane (uniform-umbrella) relaxation of the free interior vertices with
	// the boundary locked.  Shared with the isotropic remesher through
	// detail::FairMesh(k=1) (one-ring graph Laplacian, locked verts on the rhs,
	// Eigen SimplicialLDLT).  Leaves positions unchanged on solver failure.
	void Relaxation()
	{
		detail::FairMesh(points, tris, vlocked, /*k=*/1);
	}

	// Remove caps: flip any edge whose opposite triangle has an angle > 170deg
	// (PMP remove_caps). Single sweep over a snapshot map; apply every cap-fixing
	// flip whose two triangles are still untouched (no mid-sweep rebuild).
	void RemoveCaps()
	{
		const double aa = std::cos(170.0 * std::numbers::pi / 180.0);
		const std::vector<EdgeEntry>& tbl = EdgeTable();
		EdgeSet added;
		std::vector<char> triDirty(tris.size(), 0);
		for (const auto& e : tbl) {
			if (e.count != 2)
				continue;
			const int a = e.key.a;
			const int b = e.key.b;
			if (IsOriginalBoundaryEdge(a, b))
				continue;
			const int t0 = e.t0;
			const int t1 = e.t1;
			if (triDirty[t0] || triDirty[t1])
				continue;
			const int vb = OppositeCorner(t0, a, b);
			const int vd = OppositeCorner(t1, a, b);
			if (vb < 0 || vd < 0 || vb == vd)
				continue;
			const double a0 = (points[a] - points[vb]).normalized().dot((points[b] - points[vb]).normalized());
			const double a1 = (points[a] - points[vd]).normalized().dot((points[b] - points[vd]).normalized());
			const double amin = std::min(a0, a1);
			if (amin < aa) {
				if (!FlipEdgeFree(tbl, added, vb, vd))
					continue;
				if (!FlipGeometryOk(t0, t1, a, b, vb, vd))
					continue;
				DoFlip(t0, t1, a, b, vb, vd);
				added.insert(EdgeId(vb, vd));
				triDirty[t0] = triDirty[t1] = 1;
			}
		}
	}

	// Fairing of the patch-interior vertices. Following PMP, fairing is only
	// triggered when refine inserted interior vertices.
	//
	// Thin-plate (bi-Laplacian) fairing via detail::FairMesh(k=2): minimises
	// curvature (PMP minimize_curvature), the dependency-light uniform variant of
	// PMP's cotangent bi-Laplacian. This is the SOTA upgrade over the previous
	// membrane (area-minimising) fairing — a single direct SPD solve replaces the
	// old repeated umbrella relaxation (which, being a direct solve of an
	// unchanged system, only ever produced the membrane result). Falls back to
	// membrane (k=1) if the higher-order solve fails on a degenerate patch.
	//
	// The bi-Laplacian row of a free vertex next to the boundary needs the boundary
	// vertex's FULL one-ring; with patch-only edges L(boundary,.) is truncated, so
	// the solve is blind to the surrounding surface tangent and folds interior
	// triangles on non-planar patches. We therefore augment the system with the
	// parent one-ring of faces around the boundary — appended as LOCKED vertices at
	// their parent positions — so the boundary Laplacian rows are complete and the
	// patch inherits the surrounding slope (PMP runs minimize_curvature on the whole
	// mesh, reaching the second ring outside the hole). The augmentation is local to
	// the solve: only the free interior patch positions are copied back, so
	// Triangles()/NumInterior()/InteriorPoint() never see the appended ring.
	void Fairing()
	{
		bool hasInterior = false;
		for (size_t v = 0; v < vlocked.size(); ++v)
			if (!vlocked[v]) {
				hasInterior = true;
				break;
			}
		if (!hasInterior)
			return;

		// Augmented copies: patch + surrounding parent one-ring (all locked).
		std::vector<Point> augPts = points;
		std::vector<Eigen::Matrix<int, 3, 1>> augTris = tris;
		std::vector<bool> augLocked = vlocked;

		// parent vertex -> augmented local index; boundary loop verts keep 0..nb-1.
		std::unordered_map<VIndex, int> pmap;
		pmap.reserve(static_cast<std::size_t>(nb) * 4);
		for (int i = 0; i < nb; ++i)
			if (parentVidx[i] != math::NO_ID)
				pmap.emplace(parentVidx[i], i);
		for (const auto& [i, copy] : aliases)
			pmap.emplace(copy, i);
		const auto ringLocal = [&](VIndex pv) -> int {
			const auto it = pmap.find(pv);
			if (it != pmap.end())
				return it->second;
			const int idx = static_cast<int>(augPts.size());
			const Mesh::Vertex& p = (*pverts)[pv];
			augPts.emplace_back(p.x(), p.y(), p.z());
			augLocked.push_back(true);
			pmap.emplace(pv, idx);
			return idx;
		};

		// Surrounding parent faces incident to the boundary loop (deduped, ordered
		// for determinism); their edges complete the boundary vertices' one-rings.
		std::set<FIndex> ringFaces;
		for (int i = 0; i < nb; ++i)
			for (const FIndex f : hm->VAdjacentFaces(parentVidx[i]))
				ringFaces.insert(f);
		for (const auto& [i, copy] : aliases)
			for (const FIndex f : hm->VAdjacentFaces(copy))
				ringFaces.insert(f);
		for (const FIndex f : ringFaces) {
			const HalfMesh::Face face = hm->F(f);
			augTris.emplace_back(ringLocal(face[0]), ringLocal(face[1]),
			                     ringLocal(face[2]));
		}

		// Cotangent weights for the thin-plate solve (PMP/Liepa minimize_curvature):
		// they remove the tessellation-density bias of the uniform Laplacian so the
		// faired patch follows geometry, not vertex distribution. Fall back to the
		// uniform membrane (k=1) on solver failure.
		if (detail::FairMesh(augPts, augTris, augLocked, /*k=*/2, /*cotangent=*/true)) {
			// copy back only the free interior patch positions
			for (int v = nb; v < static_cast<int>(points.size()); ++v)
				points[v] = augPts[v];
		} else {
			detail::FairMesh(points, tris, vlocked, /*k=*/1);
		}
	}

	bool IsOriginalBoundaryEdge(int a, int b) const
	{
		// an original boundary edge connects two locked vertices that are
		// consecutive in the loop (indices < nb).
		if (a >= nb || b >= nb)
			return false;
		const int n = nb;
		const int d = std::abs(a - b);
		return d == 1 || d == n - 1;
	}

	// members
	int nb; // number of boundary vertices
	const HalfMesh* hm; // parent half-edge mesh (for interior-edge queries)
	const std::vector<Mesh::Vertex>* pverts; // parent positions (ring-support fairing)
	std::vector<Point> points;
	std::vector<bool> vlocked;
	std::vector<VIndex> parentVidx;
	std::vector<Point> oppNorms;
	std::vector<std::pair<int, VIndex>> aliases;
	std::vector<Eigen::Matrix<int, 3, 1>> tris;
	// EdgeTable(): the table, the triangles it was built from, and its scratch
	std::vector<EdgeEntry> table;
	std::vector<Eigen::Matrix<int, 3, 1>> tableTris;
	std::vector<std::pair<EdgeKey, int>> tableCorners;
	bool tableBuilt{false};

	// interior-edge (forbidden-diagonal) table, precomputed in the constructor
	std::vector<std::vector<char>> interiorEdge;
	// per loop vertex: does it become a full interior vertex once this hole fills?
	std::vector<char> becomesInterior;

	// DP scratch
	std::vector<std::vector<Weight>> weight;
	std::vector<std::vector<int>> index;
	std::vector<std::vector<Point>> normal; // cached sub-triangle normal per (i,j)
};

// ---------------------------------------------------------------------------
// BoundaryLoop — a hole as discovered by walking boundary half-edges.
//   verts:     ordered parent vertex indices (loop[k] -> loop[k+1] is an edge)
//   oppNorms: normalized interior-face normal across boundary edge k
//   oppFace:  the interior face across boundary edge 0 (names the loop's component)
// ---------------------------------------------------------------------------
struct BoundaryLoop
{
	std::vector<Mesh::VIndex> verts;
	std::vector<HoleFilling::Point> oppNorms;
	Mesh::FIndex oppFace{math::NO_ID};
};

// Trace every boundary loop of `hm` (one per connected boundary), recording for
// each boundary edge the normal of the interior face across it (the dihedral
// neighbour used by HoleFilling, mirroring PMP opposite_normal()).
static void EnumerateBoundaryLoops(const HalfMesh& hm,
                                   const std::vector<Mesh::Vertex>& vertices,
                                   std::vector<BoundaryLoop>& loops)
{
	loops.clear();
	const HalfMesh::HIndex nHe = hm.HeSize();
	std::vector<bool> visited(nHe, false);
	for (HalfMesh::HIndex h = 0; h < nHe; ++h) {
		if (visited[h] || !hm.HeIsBoundary(h))
			continue;
		BoundaryLoop loop;
		HalfMesh::HIndex it = h;
		do {
			visited[it] = true;
			const Mesh::VIndex tail = hm.HeVertex(it); // loop[k]
			loop.verts.push_back(tail);
			// interior face across this boundary edge (tail -> head)
			const HalfMesh::HIndex twin = hm.HeTwin(it);
			const Mesh::FIndex f = hm.HeFace(twin);
			HoleFilling::Point n(0, 0, 1);
			if (loop.oppFace == math::NO_ID)
				loop.oppFace = f;
			if (f != math::NO_ID) {
				const HalfMesh::Face face = hm.F(f);
				const Mesh::Vertex& a = vertices[face[0]];
				const Mesh::Vertex& b = vertices[face[1]];
				const Mesh::Vertex& c = vertices[face[2]];
				const Mesh::Normal nn = (b - a).cross(c - a);
				const double len = nn.norm();
				if (len > 0)
					n = HoleFilling::Point(nn.x() / len, nn.y() / len, nn.z() / len);
			}
			loop.oppNorms.push_back(n);
			it = hm.HeNext(it);
		} while (it != h);
		loops.push_back(std::move(loop));
	}
}

// A loop passing twice through one point -- the native removal splits a vertex the
// removed faces pinch into coincident copies, and the holes meeting there merge
// into one loop through them -- has no fold-free single-disk fill: spanning it
// bridges the copies with a triangle laid back to back on its mirror image. It is
// cut at each such point into lobes, every lobe filled through one copy of the
// point; zero-area needle triangles join consecutive copies, so the patch still
// spans the whole loop as one disk, and collapsing each zero-length copy-to-copy
// edge then drops the needles and welds the point back into a single vertex.
// The fold is a property of the positions, so copies are matched by position:
// vertices the input left unwelded at such a point need the same weld to close.
struct PinchedLoop
{
	struct Lobe
	{
		std::vector<Mesh::VIndex> verts;
		std::vector<HoleFilling::Point> oppNorms;
		std::vector<std::pair<int, Mesh::VIndex>> aliases; // the other copies of a lobe vertex
	};
	std::vector<Lobe> lobes;
	std::vector<Mesh::Face> needles;
	std::vector<std::vector<Mesh::VIndex>> welds; // copies of one point, each joined to the next by a needle edge
};

class PinchSplitter
{
	public:
	explicit PinchSplitter(const Mesh& mesh) :
	    mesh(mesh) {}

	// False for a loop through distinct points, and for one whose repeats no lobe
	// can span or whose copies could not be welded (they already share a neighbour).
	bool Split(const BoundaryLoop& loop, PinchedLoop& out)
	{
		const std::size_t n = loop.verts.size();
		where.clear();
		bool repeats = false;
		for (std::size_t k = 0; k < n && !repeats; ++k)
			repeats = !where.emplace(Position(loop.verts[k]), 0).second;
		if (!repeats)
			return false;

		// Walk the loop keeping a stack of distinct points; meeting a point again
		// closes the lobe from its first visit, which is then entered through the
		// new copy. A lobe needs three points: a shorter one is a slit or a
		// zero-length edge, and the copy stays a point of its own.
		out = PinchedLoop();
		where.clear();
		points.clear();
		stack.clear();
		lobePoints.clear();
		for (std::size_t k = 0; k < n; ++k) {
			const Mesh::VIndex v = loop.verts[k];
			const auto it = where.find(Position(v));
			if (it != where.end() && stack.size() - it->second >= 3) {
				const std::size_t s = it->second;
				EmitLobe(s, v, out);
				for (std::size_t i = s + 1; i < stack.size(); ++i) {
					const auto popped = where.find(Position(points[stack[i]].copies.back()));
					if (popped != where.end() && popped->second == i)
						where.erase(popped);
				}
				stack.resize(s + 1);
				points[stack[s]].copies.emplace_back(v);
				points[stack[s]].oppNorm = loop.oppNorms[k];
			} else {
				where.emplace(Position(v), stack.size());
				stack.emplace_back(points.size());
				points.push_back({{v}, loop.oppNorms[k]});
			}
		}
		if (stack.size() < 3)
			return false;
		EmitLobe(0, math::NO_ID, out);

		// a collapse is valid only if the copies' one-rings are disjoint (the link
		// condition), which split copies always satisfy
		for (const std::vector<Mesh::VIndex>& copies : out.welds) {
			ring.clear();
			for (const Mesh::VIndex copy : copies) {
				ring.emplace_back(copy);
				for (const Mesh::VIndex neighbour : mesh.halfMesh.VAdjacentVertices(copy))
					ring.emplace_back(neighbour);
			}
			std::sort(ring.begin(), ring.end());
			if (std::adjacent_find(ring.begin(), ring.end()) != ring.end())
				return false;
		}
		// every lobe vertex learns all copies of its point, the later ones included
		for (std::size_t l = 0; l < out.lobes.size(); ++l) {
			PinchedLoop::Lobe& lobe = out.lobes[l];
			for (std::size_t i = 0; i < lobe.verts.size(); ++i)
				for (const Mesh::VIndex copy : points[lobePoints[l][i]].copies)
					if (copy != lobe.verts[i])
						lobe.aliases.emplace_back(static_cast<int>(i), copy);
		}
		return true;
	}

	private:
	struct Point
	{
		std::vector<Mesh::VIndex> copies; // in loop order
		HoleFilling::Point oppNorm; // across the edge leaving the last copy
	};
	struct PositionHash
	{
		std::size_t operator()(const Mesh::Vertex& p) const
		{
			std::size_t h = 0;
			for (int k = 0; k < 3; ++k) {
				const float c = p[k] + 0.f; // -0 hashes as +0, which it equals
				uint32_t bits;
				std::memcpy(&bits, &c, sizeof(bits));
				h = h * 0x9E3779B97F4A7C15ull + bits;
			}
			return h;
		}
	};
	const Mesh::Vertex& Position(Mesh::VIndex v) const { return mesh.vertices[v]; }

	// Emit the lobe stack[s..top], entered through copy `in` of its first point
	// (NO_ID: the last lobe, closed by the loop itself). Each point is filled
	// through its last copy; needles fanned from the preceding point join the copy
	// the lobe enters by to that one.
	void EmitLobe(std::size_t s, Mesh::VIndex in, PinchedLoop& out)
	{
		PinchedLoop::Lobe lobe;
		std::vector<std::size_t>& ids = lobePoints.emplace_back();
		for (std::size_t i = s; i < stack.size(); ++i) {
			const Point& point = points[stack[i]];
			const Mesh::VIndex previous = points[stack[i == s ? stack.size() - 1 : i - 1]].copies.back();
			if (i == s && in != math::NO_ID) {
				out.needles.emplace_back(previous, in, point.copies.back());
			} else if (point.copies.size() > 1) {
				for (std::size_t c = 0; c + 1 < point.copies.size(); ++c)
					out.needles.emplace_back(previous, point.copies[c], point.copies[c + 1]);
				out.welds.emplace_back(point.copies);
			}
			lobe.verts.emplace_back(point.copies.back());
			lobe.oppNorms.emplace_back(point.oppNorm);
			ids.emplace_back(stack[i]);
		}
		out.lobes.emplace_back(std::move(lobe));
	}

	const Mesh& mesh;
	std::unordered_map<Mesh::Vertex, std::size_t, PositionHash> where; // point -> stack slot
	std::vector<Point> points;
	std::vector<std::size_t> stack; // into points
	std::vector<std::vector<std::size_t>> lobePoints; // per emitted lobe, its points
	std::vector<Mesh::VIndex> ring;
};

// Welding frees vertex slots while loops are still being attached; the last vertex
// moves into each, so a loop attached later finds its vertices through here.
class VertexSlots
{
	public:
	Mesh::VIndex operator()(Mesh::VIndex v) const
	{
		const auto it = slotOf.find(v);
		return it == slotOf.end() ? v : it->second;
	}
	// the vertex in slot `last` moves to the freed slot (none if they coincide)
	void Move(Mesh::VIndex last, Mesh::VIndex freed)
	{
		const auto it = originalIn.find(last);
		const Mesh::VIndex original = it == originalIn.end() ? last : it->second;
		originalIn[last] = math::NO_ID; // a vertex appended there later is new
		if (freed == last)
			return;
		originalIn[freed] = original;
		if (original != math::NO_ID)
			slotOf[original] = freed;
	}

	private:
	std::unordered_map<Mesh::VIndex, Mesh::VIndex> slotOf; // loop vertex -> its slot now
	std::unordered_map<Mesh::VIndex, Mesh::VIndex> originalIn; // moved-into slot -> loop vertex
};

// Collapse the needle edges joining the copies of one point, leaving one vertex:
// return the copy that stands for them (read its slot through `slots`).
static Mesh::VIndex WeldCopies(Mesh& mesh, const std::vector<Mesh::VIndex>& copies, VertexSlots& slots)
{
	Mesh::VIndex kept = copies.front();
	for (std::size_t c = 1; c < copies.size(); ++c) {
		const Mesh::VIndex a = slots(kept);
		const Mesh::EIndex edge = mesh.halfMesh.EEdge(a, slots(copies[c]));
		// the link condition holds: the copies' parent one-rings are disjoint
		// (PinchSplitter), and an edge between two welded points that already
		// exists through other copies is forbidden to the lobe fill by its aliases
		ASSERT(edge != math::NO_ID && mesh.halfMesh.EIsCollapseValidTopologically(edge));
		HalfMesh::RemovedData removed;
		mesh.halfMesh.ERemove(edge, removed);
		const Mesh::VIndex freed = removed.verts[0];
		if (freed == a)
			kept = copies[c];
		const Mesh::VIndex last = static_cast<Mesh::VIndex>(mesh.vertices.size() - 1);
		mesh.vertices[freed] = mesh.vertices.back();
		mesh.vertices.pop_back();
		mesh.VertexAttributesSwapPop(freed, {});
		slots.Move(last, freed);
	}
	return kept;
}

static unsigned FillBoundaryLoops(Mesh& mesh,
                                  const std::vector<BoundaryLoop>& loops, const std::vector<unsigned>& candidates,
                                  std::vector<std::vector<Mesh::FIndex>>* holesFaces,
                                  bool refine = true, bool fair = true,
                                  std::vector<std::vector<Mesh::VIndex>>* rims = nullptr,
                                  unsigned threads = 0)
{
	// Stage 2/3 (refine + fairing) remesh the patch to the surrounding density and
	// smooth its interior, adding vertices; callers that only want the hole spanned
	// (decimation) pass refine=false. Neither stage removes boundary vertices, and
	// both degrade gracefully if the SPD solve fails.

	// The patches append interior vertices that no authored normal covers, so the
	// per-vertex normal array cannot stay parallel to `vertices` and is dropped.
	// Here rather than in CloseHoles because RemoveVerticesAndFill fills directly,
	// and only when there is something to fill, so a mesh with no fillable loop
	// keeps its normals.
	if (candidates.empty())
		return 0; // nor a thread pool to start
	mesh.InvalidateVertexNormals();

	// Fill holes in parallel and harvest sequentially (phased launch-then-harvest).
	// Each HoleFilling only reads immutable parent state, and fixed harvest order
	// keeps appended vertices/faces deterministic. A pinched loop is filled as
	// several lobes, [firstLobe[c], firstLobe[c + 1]) of candidate c.
	std::vector<HoleFilling> hfs;
	hfs.reserve(candidates.size());
	std::vector<std::size_t> firstLobe;
	firstLobe.reserve(candidates.size() + 1);
	std::vector<PinchedLoop> pinched;
	std::vector<int> pinchedOf(candidates.size(), -1);
	PinchSplitter splitter(mesh);
	PinchedLoop split;
	for (std::size_t c = 0; c < candidates.size(); ++c) {
		const BoundaryLoop& loop = loops[candidates[c]];
		firstLobe.emplace_back(hfs.size());
		if (!splitter.Split(loop, split)) {
			hfs.emplace_back(mesh, loop.verts, loop.oppNorms);
			continue;
		}
		for (const PinchedLoop::Lobe& lobe : split.lobes)
			hfs.emplace_back(mesh, lobe.verts, lobe.oppNorms, lobe.aliases);
		pinchedOf[c] = static_cast<int>(pinched.size());
		pinched.emplace_back(std::move(split));
	}
	firstLobe.emplace_back(hfs.size());
	std::vector<char> ok(hfs.size(), 0);
	// (a fill costs by the size of its loop, and the loops are far from equal)
	std::vector<std::size_t> largestFirst(hfs.size());
	std::iota(largestFirst.begin(), largestFirst.end(), std::size_t(0));
	std::stable_sort(largestFirst.begin(), largestFirst.end(), [&hfs](std::size_t a, std::size_t b) { return hfs[a].NumBoundary() > hfs[b].NumBoundary(); });
	BS::light_thread_pool pool(threads);
	detail::ParallelForEach(pool, hfs.size(), [&](std::size_t i) {
		const std::size_t j = largestFirst[i];
		ok[j] = hfs[j].Fill(refine, refine && fair);
	});

	unsigned closed = 0;
	VertexSlots slots;
	std::vector<unsigned> filled; // the loops closed, for their rims
	// a welded-away copy of a pinched loop -> the vertex that stands for its point
	std::unordered_map<Mesh::VIndex, Mesh::VIndex> weldedInto;
	std::vector<Mesh::Face> patchFaces;
	for (std::size_t c = 0; c < candidates.size(); ++c) {
		if (!std::all_of(ok.begin() + firstLobe[c], ok.begin() + firstLobe[c + 1], [](char filled) { return filled != 0; }))
			continue;
		const std::size_t vertexStart = mesh.vertices.size();
		patchFaces.clear();
		for (std::size_t j = firstLobe[c]; j < firstLobe[c + 1]; ++j) {
			const HoleFilling& hf = hfs[j];
			const int nb = hf.NumBoundary();

			// Interior points are new geometry with no source vertex, so give them the
			// mean colour of the loop they patch -- vertexColors is a per-vertex array
			// and must stay parallel to `vertices` (see Mesh::vertexColors).
			Mesh::Pixel interiorColor(0, 0, 0);
			if (!mesh.vertexColors.empty() && nb > 0) {
				Eigen::Vector3i sum = Eigen::Vector3i::Zero();
				for (int k = 0; k < nb; ++k)
					sum += mesh.vertexColors[slots(hf.ParentVertex(k))].cast<int>();
				interiorColor = (sum / nb).cast<uint8_t>();
			}

			const Mesh::VIndex interiorStart = static_cast<Mesh::VIndex>(mesh.vertices.size());
			for (int k = 0; k < hf.NumInterior(); ++k) {
				mesh.vertices.emplace_back(hf.InteriorPoint(k));
				mesh.halfMesh.vHalfedges.emplace_back(math::NO_ID);
				if (!mesh.vertexColors.empty())
					mesh.vertexColors.emplace_back(interiorColor);
				mesh.VertexAttributesAppendNew();
			}

			auto LocalToParent = [&](int local) -> Mesh::VIndex {
				return (local < nb) ? slots(hf.ParentVertex(local)) : interiorStart + static_cast<Mesh::VIndex>(local - nb);
			};
			for (const auto& t : hf.Triangles()) {
				const Mesh::Face face(LocalToParent(t[0]), LocalToParent(t[1]), LocalToParent(t[2]));
				if (face[0] != face[1] && face[1] != face[2] && face[2] != face[0])
					patchFaces.emplace_back(face);
			}
		}
		const PinchedLoop* plan = pinchedOf[c] < 0 ? nullptr : &pinched[pinchedOf[c]];
		if (plan != nullptr)
			for (const Mesh::Face& needle : plan->needles)
				patchFaces.emplace_back(slots(needle[0]), slots(needle[1]), slots(needle[2]));

		const Mesh::FIndex faceStart = mesh.halfMesh.FSize();
		if (patchFaces.empty() || !mesh.halfMesh.FAddDisk(patchFaces)) {
			mesh.vertices.resize(vertexStart);
			mesh.halfMesh.vHalfedges.resize(vertexStart);
			if (!mesh.vertexColors.empty())
				mesh.vertexColors.resize(vertexStart);
			if (!mesh.vertexOrigins.empty())
				mesh.vertexOrigins.resize(vertexStart);
			continue;
		}
		ASSERT([&]() {
			for (Mesh::VIndex vertex = static_cast<Mesh::VIndex>(vertexStart); vertex < mesh.vertices.size(); ++vertex)
				if (mesh.halfMesh.VHalfedge(vertex) == math::NO_ID)
					return false;
			return true;
		}());
		ASSERT(mesh.halfMesh.FSize() == faceStart + patchFaces.size());
		// each collapse drops two of this patch's needles and refills their slots
		// from the face tail, which is this patch too: it stays one append range
		if (plan != nullptr)
			for (const std::vector<Mesh::VIndex>& copies : plan->welds) {
				const Mesh::VIndex kept = WeldCopies(mesh, copies, slots);
				for (const Mesh::VIndex copy : copies)
					if (copy != kept)
						weldedInto.emplace(copy, kept);
			}

		if (holesFaces != nullptr) {
			std::vector<Mesh::FIndex> newFaces(mesh.halfMesh.FSize() - faceStart);
			std::iota(newFaces.begin(), newFaces.end(), faceStart);
			holesFaces->emplace_back(std::move(newFaces));
		}
		filled.emplace_back(candidates[c]);
		++closed;
	}

	// read the rims last: a weld moves vertices, those of earlier rims included
	if (rims != nullptr)
		for (const unsigned idxLoop : filled) {
			std::vector<Mesh::VIndex>& rim = rims->emplace_back();
			rim.reserve(loops[idxLoop].verts.size());
			for (const Mesh::VIndex vertex : loops[idxLoop].verts) {
				const auto it = weldedInto.find(vertex);
				rim.emplace_back(slots(it == weldedInto.end() ? vertex : it->second));
			}
		}

	if (closed > 0)
		mesh.InvalidateFaces();
	return closed;
}

// A loop whose vector area reaches this share of its component's surface outlines
// the component rather than perforating it. An isolated triangle or a flat
// fragment scores ~1 and its cap would retrace it back to back (the triangle's
// cap is the triangle reversed); a hole scores the share of the surface it would
// add: small on a closed surface, 0.58 for a cube corner, 0.5 for a hemisphere.
// The rule is by area, so a large hole in a thin sheet (a washer whose inner
// radius is over 0.65 of its outer one) also stays open, and so does the missing
// side of a shallow shell (the base of a tetrahedron under 0.2 of its base
// side tall).
constexpr double OUTLINE_AREA_SHARE = 0.75;

// Does a loop outline its component (see OUTLINE_AREA_SHARE)? The component's
// area is accumulated from the loop's face only until it rules the loop out, so a
// small hole in a large surface costs the few faces around it rather than the
// component; a flood that exhausts its component caches the area for its other
// loops. The partial sums grow monotonically, so stopping early gives the verdict
// the full sum would.
class OutlineRule
{
	public:
	OutlineRule(const HalfMesh& hm, const std::vector<Mesh::Vertex>& vertices) :
	    hm(hm), vertices(vertices) {}
	bool Outlines(const BoundaryLoop& loop)
	{
		if (loop.oppFace == math::NO_ID)
			return false;
		// measured about the loop centroid so far-from-origin loops keep precision
		Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
		for (const Mesh::VIndex vertex : loop.verts)
			centroid += vertices[vertex].cast<double>();
		centroid /= double(loop.verts.size());
		Eigen::Vector3d vectorArea = Eigen::Vector3d::Zero();
		for (std::size_t k = 0; k < loop.verts.size(); ++k) {
			const Eigen::Vector3d p = vertices[loop.verts[k]].cast<double>() - centroid;
			const Eigen::Vector3d q = vertices[loop.verts[(k + 1) % loop.verts.size()]].cast<double>() - centroid;
			vectorArea += 0.5 * p.cross(q);
		}
		const double loopArea = vectorArea.norm();
		const double area = ComponentAreaUpTo(loop.oppFace, loopArea);
		return area > 0 && loopArea >= OUTLINE_AREA_SHARE * area;
	}

	private:
	// the area of the seed's component, or any partial sum already too large for
	// a loop of `loopArea` to outline
	double ComponentAreaUpTo(Mesh::FIndex seed, double loopArea)
	{
		if (stamp.empty())
			stamp.assign(hm.FSize(), 0);
		if (componentArea[stamp[seed]] >= 0)
			return componentArea[stamp[seed]];
		const unsigned id = static_cast<unsigned>(componentArea.size());
		componentArea.push_back(-1);
		double area = 0.0;
		stamp[seed] = id;
		stack.assign(1, seed);
		while (!stack.empty()) {
			if (OUTLINE_AREA_SHARE * area > loopArea)
				return area; // not cached: the flood stopped short of the component
			const Mesh::FIndex f = stack.back();
			stack.pop_back();
			const HalfMesh::Face face = hm.F(f);
			const Eigen::Vector3d a = vertices[face[0]].cast<double>();
			const Eigen::Vector3d b = vertices[face[1]].cast<double>();
			const Eigen::Vector3d c = vertices[face[2]].cast<double>();
			area += 0.5 * (b - a).cross(c - a).norm();
			const HalfMesh::HIndex start = hm.FHalfedge(f);
			HalfMesh::HIndex he = start;
			do {
				const Mesh::FIndex g = hm.HeFace(hm.HeTwin(he));
				if (g != math::NO_ID && stamp[g] != id) {
					stamp[g] = id;
					stack.push_back(g);
				}
			} while ((he = hm.HeNext(he)) != start);
		}
		componentArea[id] = area;
		return area;
	}

	const HalfMesh& hm;
	const std::vector<Mesh::Vertex>& vertices;
	std::vector<unsigned> stamp; // per face: the last flood that reached it
	std::vector<double> componentArea{-1}; // per flood: its component's area, -1 if cut short
	std::vector<Mesh::FIndex> stack;
};

// A boundary loop that visits a vertex twice pinches the surface there and has no
// triangulation, so every filler has to reject it. Tested with one reusable stamp
// array per enumeration instead of a hash set per loop.
class LoopSimplicity
{
	public:
	explicit LoopSimplicity(std::size_t numVertices) :
	    stamp(numVertices, 0) {}
	bool IsSimple(const std::vector<Mesh::VIndex>& verts)
	{
		++current;
		for (const Mesh::VIndex vertex : verts) {
			if (stamp[vertex] == current)
				return false;
			stamp[vertex] = current;
		}
		return true;
	}

	private:
	std::vector<unsigned> stamp;
	unsigned current{0};
};

} // anonymous namespace

// ---------------------------------------------------------------------------
// Mesh::CloseHoles
//
// Enumerate the mesh's boundary loops (holes) and fill every one within the
// limits and masks of CloseHolesParams that does not outline its own connected
// component (OUTLINE_AREA_SHARE), by Liepa minimum-weight triangulation,
// optionally followed by refining and fairing the patch (PMP pipeline). New
// patch triangles are appended to `faces` and the interior vertices added by
// refine/fairing are appended to `vertices`. Returns the number of holes closed.
// ---------------------------------------------------------------------------
unsigned Mesh::CloseHoles(unsigned maxHoleEdges,
                          std::vector<std::vector<FIndex>>* holesFaces)
{
	if (vertices.empty() || (faces.empty() && halfMesh.Empty()))
		return 0;
	// 0 is a no-op here, and "no edge limit" in CloseHolesParams
	if (maxHoleEdges == 0) {
		SyncFacesOnPublicExit();
		return 0;
	}
	CloseHolesParams params;
	params.maxHoleEdges = maxHoleEdges;
	return CloseHolesImpl(params, holesFaces, nullptr);
}

unsigned Mesh::CloseHoles(const CloseHolesParams& params, CloseHolesResult* result)
{
	if (result)
		*result = CloseHolesResult();
	if (vertices.empty() || (faces.empty() && halfMesh.Empty()))
		return 0;
	const auto wrongSize = [this](std::size_t size) { return size != 0 && size != vertices.size(); };
	if (wrongSize(params.exclude.size()) || wrongSize(params.only.size())) {
		REPORT_WARNING("CloseHoles: a mask does not have one entry for each of the {} vertices "
		               "(exclude {}, only {}); nothing done",
		               vertices.size(), params.exclude.size(), params.only.size());
		return 0;
	}
	return CloseHolesImpl(params, result ? &result->faces : nullptr, result ? &result->rims : nullptr);
}

unsigned Mesh::CloseHolesImpl(const CloseHolesParams& params, std::vector<std::vector<FIndex>>* holesFaces,
                              std::vector<std::vector<VIndex>>* rims)
{
	std::vector<VIndex> vertexSources;
	ListHalfEdges(vertexSources);
	if (halfMesh.Empty()) {
		SyncFacesOnPublicExit();
		return 0;
	}

	std::vector<BoundaryLoop> loops;
	EnumerateBoundaryLoops(halfMesh, vertices, loops);
	if (loops.empty()) {
		SyncFacesOnPublicExit();
		return 0;
	}

	// the masks speak of the vertices as passed in, which the repair may have
	// renumbered
	const auto Masked = [&vertexSources](std::span<const uint8_t> mask, VIndex v) {
		return mask[vertexSources.empty() ? v : vertexSources[v]] != 0;
	};
	// is the loop within every limit and mask that is set?
	const auto Wanted = [&](const std::vector<VIndex>& verts) {
		if (params.maxHoleEdges != 0 && verts.size() > params.maxHoleEdges)
			return false;
		for (const VIndex v : verts)
			if ((!params.exclude.empty() && Masked(params.exclude, v)) || (!params.only.empty() && !Masked(params.only, v)))
				return false;
		if (params.maxPerimeter > 0) {
			double perimeter = 0;
			for (std::size_t k = 0; k < verts.size(); ++k)
				perimeter += (vertices[verts[(k + 1) % verts.size()]].cast<double>() - vertices[verts[k]].cast<double>()).norm();
			if (perimeter > params.maxPerimeter)
				return false;
		}
		if (params.maxDiameter > 0) {
			// the two rim vertices furthest apart are no closer than the longest
			// side of the rim's box and no further than its diagonal: only a rim
			// between the two is measured pair by pair
			Eigen::AlignedBox<double, 3> box;
			for (const VIndex v : verts)
				box.extend(vertices[v].cast<double>());
			const double limit = params.maxDiameter;
			if (box.sizes().maxCoeff() > limit)
				return false;
			if (box.diagonal().norm() > limit)
				for (std::size_t i = 0; i < verts.size(); ++i)
					for (std::size_t j = i + 1; j < verts.size(); ++j)
						if ((vertices[verts[i]].cast<double>() - vertices[verts[j]].cast<double>()).squaredNorm() > limit * limit)
							return false;
		}
		return true;
	};

	// Collect the simple, triangulable loops asked for: a closed loop spans as
	// many edges as it has vertices, needs at least 3 to be triangulable, and
	// must not repeat a vertex. Components are labelled after the build has split
	// non-manifold vertices, so a triangle pinched to another rim by one vertex is
	// an isolated component.
	std::vector<unsigned> candidates;
	candidates.reserve(loops.size());
	LoopSimplicity simplicity(vertices.size());
	OutlineRule outline(halfMesh, vertices);
	for (unsigned idxLoop = 0; idxLoop < loops.size(); ++idxLoop) {
		const BoundaryLoop& loop = loops[idxLoop];
		if (loop.verts.size() < 3 || !Wanted(loop.verts))
			continue;
		if (simplicity.IsSimple(loop.verts) && !outline.Outlines(loop))
			candidates.push_back(idxLoop);
	}
	const bool refine = params.fill != CloseHolesParams::Fill::Triangulate;
	const bool fair = params.fill == CloseHolesParams::Fill::RefineAndFair;
	const unsigned closed = FillBoundaryLoops(*this, loops, candidates, holesFaces, refine, fair, rims, params.threads);
	SyncFacesOnPublicExit();
	// cheap contract check only; the O(F log F) ValidateHalfMesh() rebuild-and-compare
	// is run by the test suite after every native mutator (see tests/AGENTS.md)
	ASSERT(ValidateInvariants());
	return closed;
}

// ---------------------------------------------------------------------------
// Mesh::RemoveVerticesAndFill
//
// Remove the selected vertices with their incident faces, then span ONLY the
// boundary loops that removal opened. Classification runs on the untouched
// connectivity, before the removal renumbers anything:
//   - a removed region that already reaches a boundary widens an existing hole
//     rather than creating one, so what it leaves behind stays open;
//   - an interior edge that loses exactly one of its two faces is "exposed" and
//     becomes part of a new loop.
// The verdict is carried across the removal on the edges' ORIGINAL vertex pairs,
// which the reported pinch-splits and swap-pops let us recover.
// ---------------------------------------------------------------------------
unsigned Mesh::RemoveVerticesAndFill(std::vector<VIndex> vertexRemoves)
{
	if (vertices.empty() || vertexRemoves.empty() || (faces.empty() && halfMesh.Empty()))
		return 0;
	ListHalfEdges();
	if (halfMesh.Empty()) {
		SyncFacesOnPublicExit();
		return 0;
	}
	std::sort(vertexRemoves.begin(), vertexRemoves.end());
	vertexRemoves.erase(std::unique(vertexRemoves.begin(), vertexRemoves.end()), vertexRemoves.end());
	// out-of-range selections are dropped rather than indexed (mirrors FRemoveBulk);
	// the assert still flags them while developing
	ASSERT(vertexRemoves.back() < halfMesh.VSize());
	vertexRemoves.erase(std::lower_bound(vertexRemoves.begin(), vertexRemoves.end(), halfMesh.VSize()),
	                    vertexRemoves.end());
	if (vertexRemoves.empty()) {
		SyncFacesOnPublicExit();
		return 0;
	}

	std::vector<bool> removedVertex(halfMesh.VSize(), false);
	for (const VIndex vertex : vertexRemoves)
		removedVertex[vertex] = true;

	// Group the removed vertices into connected regions (union-find over the
	// half-edge's own edges) and flag the regions that already touch a boundary.
	std::vector<VIndex> regionParent(halfMesh.VSize());
	std::iota(regionParent.begin(), regionParent.end(), VIndex(0));
	const auto FindRegion = [&regionParent](VIndex vertex) {
		VIndex root = vertex;
		while (regionParent[root] != root)
			root = regionParent[root];
		while (regionParent[vertex] != root) { // path compression
			const VIndex next = regionParent[vertex];
			regionParent[vertex] = root;
			vertex = next;
		}
		return root;
	};
	for (EIndex edge = 0; edge < halfMesh.ESize(); ++edge) {
		const auto endpoints = halfMesh.EVertices(edge);
		if (!removedVertex[endpoints.first] || !removedVertex[endpoints.second])
			continue;
		const VIndex rootA = FindRegion(endpoints.first);
		const VIndex rootB = FindRegion(endpoints.second);
		if (rootA != rootB)
			regionParent[rootB] = rootA;
	}
	std::vector<bool> regionAtBoundary(halfMesh.VSize(), false);
	for (const VIndex vertex : vertexRemoves)
		if (halfMesh.VIsBoundary(vertex))
			regionAtBoundary[FindRegion(vertex)] = true;

	// Every face with a removed corner goes; remember whether the region taking it
	// away reaches a boundary, so the edges it exposes inherit that verdict.
	std::vector<FIndex> faceRemoves;
	std::vector<bool> removedFace(halfMesh.FSize(), false);
	std::vector<bool> removedFaceAtBoundary(halfMesh.FSize(), false);
	for (FIndex idxFace = 0; idxFace < halfMesh.FSize(); ++idxFace) {
		const Face face = halfMesh.F(idxFace);
		bool remove = false;
		bool atBoundary = false;
		for (int corner = 0; corner < 3; ++corner) {
			if (!removedVertex[face[corner]])
				continue;
			remove = true;
			atBoundary = atBoundary || regionAtBoundary[FindRegion(face[corner])];
		}
		if (!remove)
			continue;
		removedFace[idxFace] = true;
		removedFaceAtBoundary[idxFace] = atBoundary;
		faceRemoves.emplace_back(idxFace);
	}
	if (faceRemoves.empty()) {
		SyncFacesOnPublicExit();
		return 0;
	}

	// Flag the surviving edges that decide a loop's fate. Keyed by ORIGINAL vertex
	// pair because the removal renumbers edges; only flagged edges are stored, so
	// the map is the size of the removal frontier rather than of the mesh.
	enum : uint8_t {
		EDGE_WAS_BOUNDARY = 1, // already open before this call
		EDGE_EXPOSED = 2, // interior edge losing exactly one of its two faces
		EDGE_EXPOSED_AT_BOUNDARY = 4, // ... to a region that reaches a boundary
	};
	const auto EdgeKey = [](VIndex a, VIndex b) {
		if (a > b)
			std::swap(a, b);
		return (static_cast<uint64_t>(a) << 32) | b;
	};
	std::unordered_map<uint64_t, uint8_t> edgeFlags;
	for (EIndex edge = 0; edge < halfMesh.ESize(); ++edge) {
		const auto endpoints = halfMesh.EVertices(edge);
		if (removedVertex[endpoints.first] || removedVertex[endpoints.second])
			continue; // the edge goes with the region; it can bound no survivor
		const HIndex even = halfMesh.EHalfedge(edge);
		const FIndex faceEven = halfMesh.HeFace(even);
		const FIndex faceOdd = halfMesh.HeFace(halfMesh.HeTwin(even));
		uint8_t flags = 0;
		if (faceEven == math::NO_ID || faceOdd == math::NO_ID) {
			flags = EDGE_WAS_BOUNDARY;
		} else if (removedFace[faceEven] != removedFace[faceOdd]) {
			flags = EDGE_EXPOSED;
			if (removedFaceAtBoundary[removedFace[faceEven] ? faceEven : faceOdd])
				flags |= EDGE_EXPOSED_AT_BOUNDARY;
		}
		if (flags != 0)
			edgeFlags.emplace(EdgeKey(endpoints.first, endpoints.second), flags);
	}

	const VIndex originalVertexCount = halfMesh.VSize();
	std::vector<VIndex> removedVerts;
	std::vector<VIndex> splitSrcVerts;
	if (!RemoveFacesHalfEdgeImpl(faceRemoves, removedVerts, splitSrcVerts)) {
		SyncFacesOnPublicExit();
		return 0;
	}
	// Map every surviving slot back to the vertex it stands for: pinch duplicates
	// inherit their source, and replaying the reported removals mirrors the
	// primitive's own swap-pop order.
	std::vector<VIndex> vertexOrigin(originalVertexCount);
	std::iota(vertexOrigin.begin(), vertexOrigin.end(), VIndex(0));
	for (const VIndex source : splitSrcVerts)
		vertexOrigin.emplace_back(vertexOrigin[source]);
	for (const VIndex removed : removedVerts) {
		vertexOrigin[removed] = vertexOrigin.back();
		vertexOrigin.pop_back();
	}
	ASSERT(vertexOrigin.size() == vertices.size());

	std::vector<BoundaryLoop> loops;
	EnumerateBoundaryLoops(halfMesh, vertices, loops);
	std::vector<unsigned> candidates;
	LoopSimplicity simplicity(halfMesh.VSize());
	OutlineRule outline(halfMesh, vertices);
	for (unsigned idxLoop = 0; idxLoop < loops.size(); ++idxLoop) {
		const BoundaryLoop& loop = loops[idxLoop];
		if (loop.verts.size() < 3 || !simplicity.IsSimple(loop.verts))
			continue;
		uint8_t seen = 0;
		for (std::size_t i = 0; i < loop.verts.size(); ++i) {
			const VIndex tail = vertexOrigin[loop.verts[i]];
			const VIndex head = vertexOrigin[loop.verts[(i + 1) % loop.verts.size()]];
			const auto flags = edgeFlags.find(EdgeKey(tail, head));
			if (flags != edgeFlags.end())
				seen |= flags->second;
		}
		// a hole this call opened: at least one newly exposed edge, and nothing
		// tying the loop back to a boundary that was already open; as in
		// CloseHoles, a loop outlining its component is no hole (tested last, on
		// the opened loops only, so the cost follows the removal)
		if ((seen & EDGE_EXPOSED) != 0 && (seen & (EDGE_WAS_BOUNDARY | EDGE_EXPOSED_AT_BOUNDARY)) == 0 && !outline.Outlines(loop))
			candidates.emplace_back(idxLoop);
	}
	// Span the exposed loops without refining: this path decimates, so re-adding
	// interior vertices to match the surrounding density would undo the removal.
	const unsigned closed = FillBoundaryLoops(*this, loops, candidates, nullptr, false);
	SyncFacesOnPublicExit();
	// cheap contract check only; the O(F log F) ValidateHalfMesh() rebuild-and-compare
	// is run by the test suite after every native mutator (see tests/AGENTS.md)
	ASSERT(ValidateInvariants());
	return closed;
}

} // namespace halfmesh
