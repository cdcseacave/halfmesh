/*
* Decimator.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "Decimator.h"

#include <halfmesh/Mesh.h>
#include <halfmesh/PriorityQueue.h>
#include <halfmesh/TriangleBVH.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Geometry.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace halfmesh {
namespace detail {

// The lowest is concave and linear between the lines where two planes meet,
// so it peaks at a corner, where such a line crosses a side, or where all
// three planes meet.
float HighestOfLowest(const float plane[3][3])
{
	// in doubles: the crossings divide by differences of nearly equal values
	const auto Lowest = [&](double w0, double w1, double w2) {
		return std::min({plane[0][0] * w0 + plane[0][1] * w1 + plane[0][2] * w2, plane[1][0] * w0 + plane[1][1] * w1 + plane[1][2] * w2, plane[2][0] * w0 + plane[2][1] * w1 + plane[2][2] * w2});
	};
	double highest = std::max({Lowest(1, 0, 0), Lowest(0, 1, 0), Lowest(0, 0, 1)});
	for (int from = 0; from < 3; ++from) {
		const int to = (from + 1) % 3;
		for (int i = 0; i < 3; ++i) {
			const int j = (i + 1) % 3;
			// planes i and j along the side from -> to
			const double gap = double(plane[j][from]) - plane[i][from];
			const double closing = (double(plane[i][to]) - plane[i][from]) - (double(plane[j][to]) - plane[j][from]);
			const double t = closing != 0 ? gap / closing : -1.0;
			if (!(t > 0 && t < 1))
				continue;
			double weights[3] = {0, 0, 0};
			weights[from] = 1 - t;
			weights[to] = t;
			highest = std::max(highest, Lowest(weights[0], weights[1], weights[2]));
		}
	}
	// all three equal: two equations in the weights of corners 1 and 2
	const auto Rise = [&](int i, int c) { return double(plane[i][c]) - plane[i][0]; };
	const double a1 = Rise(0, 1) - Rise(1, 1), a2 = Rise(0, 2) - Rise(1, 2), a0 = double(plane[1][0]) - plane[0][0];
	const double b1 = Rise(0, 1) - Rise(2, 1), b2 = Rise(0, 2) - Rise(2, 2), b0 = double(plane[2][0]) - plane[0][0];
	const double determinant = a1 * b2 - a2 * b1;
	if (determinant != 0) {
		const double w1 = (a0 * b2 - a2 * b0) / determinant, w2 = (a1 * b0 - a0 * b1) / determinant;
		if (w1 > 0 && w2 > 0 && w1 + w2 < 1)
			highest = std::max(highest, Lowest(1 - w1 - w2, w1, w2));
	}
	return static_cast<float>(highest);
}

// The planes are set up in doubles: the offset of a plane is as large as the
// mesh is far from the origin, and squared in the quadric.
DecimatorPart::Quadric PlaneQuadric(const HalfMesh::Vertex& a, const HalfMesh::Vertex& b, const HalfMesh::Vertex& c, Eigen::Matrix<real, 3, 1>& normal)
{
	typedef Eigen::Matrix<real, 3, 1> Vector;
	const Vector origin = a.cast<real>();
	normal = (b.cast<real>() - origin).cross(c.cast<real>() - origin);
	const real lenSq = normal.squaredNorm();
	if (!(lenSq > 0))
		return DecimatorPart::Quadric(0, 0, 0, 0);
	const Vector unit = normal / std::sqrt(lenSq);
	return DecimatorPart::Quadric(unit.x(), unit.y(), unit.z(), -unit.dot(origin));
}

DecimatorPart::Quadric OpenEdgeQuadric(const HalfMesh::Vertex& tail, const HalfMesh::Vertex& head, const Eigen::Matrix<real, 3, 1>& faceNormal)
{
	// weight of the plane against one face plane, as a factor on its normal
	constexpr real kOpenEdgeMultiplier = 3;
	typedef Eigen::Matrix<real, 3, 1> Vector;
	const Vector at = head.cast<real>();
	const Vector across = (at - tail.cast<real>()).cross(faceNormal);
	const real lenSq = across.squaredNorm();
	if (!(lenSq > 0))
		return DecimatorPart::Quadric(0, 0, 0, 0);
	const Vector normal = across * (kOpenEdgeMultiplier / std::sqrt(lenSq));
	return DecimatorPart::Quadric(normal.x(), normal.y(), normal.z(), -normal.dot(at));
}

namespace {

typedef HalfMesh::Type Type;
typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::Face Face;
typedef HalfMesh::VIndex VIndex;
typedef HalfMesh::FIndex FIndex;
typedef HalfMesh::EIndex EIndex;
typedef HalfMesh::HIndex HIndex;
typedef DecimatorPart::Quadric Quadric;

// `quadrics`: the sum of the plane quadrics of every incident face. `lines`:
// what orders and places without being part of the bound, the plane through
// each open edge and the regularizer. Faces and half-edges are visited in
// index order: the summation order is part of the result.
void BuildQuadrics(const HalfMesh& halfMesh, const std::vector<Vertex>& vertices, std::vector<Quadric>& quadrics, std::vector<Quadric>& lines, float regularize)
{
	typedef Eigen::Matrix<real, 3, 1> Vector;
	quadrics.assign(vertices.size(), Quadric(0, 0, 0, 0));
	lines.assign(vertices.size(), Quadric(0, 0, 0, 0));
	// area-weighted normal and face count per vertex, for the regularizer
	std::vector<Vector> normals(regularize > 0 ? vertices.size() : 0, Vector::Zero());
	std::vector<uint32_t> degrees(normals.size(), 0);
	const FIndex numFaces = halfMesh.FSize();
	for (FIndex iF = 0; iF < numFaces; ++iF) {
		const Face face = halfMesh.F(iF);
		Vector normal;
		const Quadric q = PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], normal);
		for (HIndex iHe : halfMesh.FAdjacentHalfedges(iF)) {
			const VIndex iV0 = halfMesh.HeTailVertex(iHe);
			quadrics[iV0] += q;
			if (!normals.empty()) {
				normals[iV0] += normal;
				++degrees[iV0];
			}
			if (!halfMesh.EHeIsBoundary(iHe))
				continue;
			const VIndex iV1 = halfMesh.HeHeadVertex(iHe);
			const Quadric open = OpenEdgeQuadric(vertices[iV0], vertices[iV1], normal);
			lines[iV0] += open;
			lines[iV1] += open;
		}
	}
	for (size_t v = 0; v < normals.size(); ++v) {
		const real length = normals[v].norm();
		if (length > 0)
			lines[v] += LineQuadric(vertices[v], normals[v] / length, real(regularize) * degrees[v]);
	}
}

template <typename T>
void SwapPop(std::vector<T>& values, size_t index)
{
	values[index] = values.back();
	values.pop_back();
}

// a piece of a new edge is not cut below this share of the mean edge length of
// the reference
constexpr float kShortestShare = 1.f / 32;
// a reference vertex this close to the face that owned it, as a share of its
// squared tolerance, looks no further for a closer face
constexpr float kOwnerShare = 0.25f;
// one new edge is cut no more often than this, and one new face likewise
constexpr unsigned kMostCuts = 512;
// places for the reference edges of one candidate, as a bit count
constexpr unsigned kCutBits = 10;
// new edges one reference edge is recorded to cross, and faces it is followed over
constexpr unsigned kMostCrossings = 3;
constexpr unsigned kMostSteps = 8;
// reference faces known at one point of a new edge
constexpr unsigned kMostFaces = 6;
// a piece of a new face is not cut below this share of the tolerance
constexpr float kSmallestPiece = 0.25f;
// a new face at an open edge is tested whole once it is turned further than
// this against the reference face nearest one of its corners (the cosine)
constexpr float kCosTurned = 0.9659258f;
// With DecimatorPart::wholeFaces. A strip this wide along the sides of a face,
// as a share of the tolerance, goes with the sides: narrower than the floats
// tell apart there.
constexpr float kSideStrip = 1e-4f;
// a face whose inside is nowhere further from its sides than this share of
// what the sides leave of the tolerance is not looked under
constexpr float kNearSides = 0.25f;
// a border of the reference under a face may come this share of the way from
// the sides to the middle
constexpr float kMostBand = 0.99f;
// A band wider than its sides leave of the tolerance is cut in pieces by
// itself while it is no deeper than this share of the way to the middle of
// the face; a deeper one costs more than the face cut whole.
constexpr float kNarrowBand = 0.25f;
// faces around one collapse that are compared as two height fields
constexpr unsigned kMostFan = 24;
// what a bound from such a comparison is held to be larger by, for its floats
constexpr float kGapMargin = 1.001f;
// one gap measured from either side of an edge: well inside that margin
constexpr float kSameGap = 1.0001f;
// halvings that find how far along an edge a face holds it
constexpr int kReachSteps = 24;
// faces a reference vertex is taken downhill over before the tree is asked
constexpr unsigned kMostDownhill = 16;
// HeightGap() of a collapse that moves a vertex on an open edge
constexpr float kGapOpen = -2.f;
// the name of a survivor that is on neither endpoint
constexpr VIndex kNewVertex = math::NO_ID - 2;

// Two lines over [0,1] bound a distance from above: one starts at `from0` and
// rises by `rise0` to the far end, the other starts at the far end at `from1`
// and rises by `rise1` back to the start. Returns the largest value the lower
// of the two takes, and in `at` where.
float HighestOfLower(float from0, float rise0, float from1, float rise1, float* at = nullptr)
{
	float where = 0.5f, highest;
	if (rise0 <= 0) {
		highest = from0;
	} else if (rise1 <= 0) {
		highest = from1;
	} else {
		where = std::clamp((rise1 + from1 - from0) / (rise0 + rise1), 0.f, 1.f);
		highest = std::min(from0 + rise0 * where, from1 + rise1 * (1 - where));
	}
	if (at)
		*at = where;
	return highest;
}

// The points where two segments come closest: `s` along a0 -> a1 and `t` along
// b0 -> b1, each in [0,1].
void ClosestOnSegments(const Vertex& a0, const Vertex& a1, const Vertex& b0, const Vertex& b1, Type& s, Type& t)
{
	const Vertex d1 = a1 - a0, d2 = b1 - b0, r = a0 - b0;
	const Type a = d1.squaredNorm(), e = d2.squaredNorm(), f = d2.dot(r);
	if (!(a > 0) && !(e > 0)) {
		s = t = 0;
		return;
	}
	if (!(a > 0)) {
		s = 0;
		t = std::clamp(f / e, Type(0), Type(1));
		return;
	}
	const Type c = d1.dot(r);
	if (!(e > 0)) {
		t = 0;
		s = std::clamp(-c / a, Type(0), Type(1));
		return;
	}
	const Type b = d1.dot(d2), denominator = a * e - b * b;
	s = denominator > 0 ? std::clamp((b * f - c * e) / denominator, Type(0), Type(1)) : Type(0);
	t = (b * s + f) / e;
	if (t < 0) {
		t = 0;
		s = std::clamp(-c / a, Type(0), Type(1));
	} else if (t > 1) {
		t = 1;
		s = std::clamp((b - c) / a, Type(0), Type(1));
	}
}

// The largest gap between the faces before a collapse and the faces after it,
// measured along their mean normal; below zero when it does not bound their
// distance (kGapOpen when a vertex that moves is on an open edge). It does
// when no face of either set is turned away from that normal and one of the
// two is a single turn of faces around a vertex inside: both are then height
// fields over the outline they share. Their difference is linear between the
// vertices of either and the points where an edge of one crosses an edge of
// the other, so it is largest at one of those.
// The collapse of v0-v1 into `at`: `keep` stays in place and takes `removed`,
// or with keep == NO_ID both move; `survivor` names the vertex that results.
float HeightGap(const HalfMesh& halfMesh, const std::vector<Vertex>& vertices, VIndex v0, VIndex v1, VIndex keep, VIndex removed, VIndex survivor, const Vertex& at)
{
	const bool both = keep == math::NO_ID;
	if (both ? halfMesh.VIsBoundary(v0) || halfMesh.VIsBoundary(v1) : halfMesh.VIsBoundary(removed))
		return kGapOpen;
	struct Flat
	{
		Vertex x[3];
		VIndex id[3];
	};
	Flat before[kMostFan], after[kMostFan];
	unsigned numBefore = 0, numAfter = 0;
	Vertex normal = Vertex::Zero();
	const VIndex movers[2] = {both ? v0 : removed, both ? v1 : VIndex(math::NO_ID)};
	for (const VIndex mover : movers) {
		if (mover == math::NO_ID)
			continue;
		for (const FIndex iF : halfMesh.VAdjacentFaces(mover)) {
			const Face face = halfMesh.F(iF);
			const bool has0 = face[0] == v0 || face[1] == v0 || face[2] == v0;
			const bool has1 = face[0] == v1 || face[1] == v1 || face[2] == v1;
			if (has0 && has1 && mover != movers[0])
				continue; // the faces of the edge are listed once
			if (numBefore == kMostFan)
				return -1;
			Flat& old = before[numBefore++];
			for (int c = 0; c < 3; ++c) {
				old.x[c] = vertices[face[c]];
				old.id[c] = face[c];
			}
			normal += (old.x[1] - old.x[0]).cross(old.x[2] - old.x[0]);
			if (has0 && has1)
				continue;
			Flat& fresh = after[numAfter++];
			for (int c = 0; c < 3; ++c) {
				fresh.x[c] = face[c] == mover ? at : vertices[face[c]];
				fresh.id[c] = face[c] == mover ? survivor : face[c];
			}
			normal += (fresh.x[1] - fresh.x[0]).cross(fresh.x[2] - fresh.x[0]);
		}
	}
	const Type length = normal.norm();
	if (!(length > 0))
		return -1;
	normal /= length;
	// a frame at the survivor with the normal as its height
	Vertex side = std::abs(normal.x()) < Type(0.7) ? Vertex(1, 0, 0) : Vertex(0, 1, 0);
	side = (side - normal * side.dot(normal)).normalized();
	const Vertex other = normal.cross(side);
	const auto Lay = [&](const Vertex& x) {
		const Vertex offset = x - at;
		return Vertex(offset.dot(side), offset.dot(other), offset.dot(normal));
	};
	const auto Area = [](const Vertex& a, const Vertex& b, const Vertex& c) { return (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x()); };
	const auto LayAll = [&](Flat* faces, unsigned count) {
		for (unsigned i = 0; i < count; ++i) {
			for (int c = 0; c < 3; ++c)
				faces[i].x[c] = Lay(faces[i].x[c]);
			if (!(Area(faces[i].x[0], faces[i].x[1], faces[i].x[2]) > 0))
				return false;
		}
		return true;
	};
	if (!LayAll(before, numBefore) || !LayAll(after, numAfter))
		return -1;
	// one turn: the faces around the vertex inside pass a direction once
	const VIndex hub = both ? survivor : removed;
	const Flat* around = both ? after : before;
	unsigned turns = 0;
	for (unsigned i = 0; i < (both ? numAfter : numBefore); ++i)
		for (int c = 0; c < 3; ++c)
			if (around[i].id[c] == hub && around[i].x[(c + 1) % 3].y() <= around[i].x[c].y() && around[i].x[(c + 2) % 3].y() > around[i].x[c].y())
				++turns;
	if (turns != 1)
		return -1;
	// the height of a set of faces under a point; false outside all of them
	const auto Height = [&](const Flat* faces, unsigned count, const Vertex& q, Type& height) {
		for (unsigned i = 0; i < count; ++i) {
			const Type a0 = Area(q, faces[i].x[1], faces[i].x[2]), a1 = Area(faces[i].x[0], q, faces[i].x[2]), a2 = Area(faces[i].x[0], faces[i].x[1], q);
			if (a0 >= 0 && a1 >= 0 && a2 >= 0 && a0 + a1 + a2 > 0) {
				height = (a0 * faces[i].x[0].z() + a1 * faces[i].x[1].z() + a2 * faces[i].x[2].z()) / (a0 + a1 + a2);
				return true;
			}
		}
		return false;
	};
	Type gap = 0, height;
	for (const VIndex mover : movers) {
		if (mover == math::NO_ID)
			continue;
		const Vertex q = Lay(vertices[mover]);
		if (!Height(after, numAfter, q, height))
			return -1;
		gap = std::max(gap, std::abs(q.z() - height));
	}
	if (both) {
		if (!Height(before, numBefore, Vertex::Zero(), height))
			return -1;
		gap = std::max(gap, std::abs(height));
	}
	// each edge that goes against each edge that comes
	const auto Moves = [&](VIndex id) { return both ? id == v0 || id == v1 : id == removed; };
	for (unsigned i = 0; i < numBefore; ++i)
		for (int c = 0; c < 3; ++c) {
			const int d = (c + 1) % 3;
			if (!Moves(before[i].id[c]) || (Moves(before[i].id[d]) && before[i].id[c] > before[i].id[d]))
				continue;
			const Vertex& a = before[i].x[c];
			const Vertex& b = before[i].x[d];
			for (unsigned j = 0; j < numAfter; ++j)
				for (int k = 0; k < 3; ++k) {
					const int l = (k + 1) % 3;
					if (after[j].id[k] != survivor || after[j].id[l] == before[i].id[d])
						continue;
					const Vertex& g = after[j].x[k];
					const Vertex& h = after[j].x[l];
					const Type d1 = Area(g, h, a), d2 = Area(g, h, b), d3 = Area(a, b, g), d4 = Area(a, b, h);
					if ((d1 > 0) == (d2 > 0) || (d3 > 0) == (d4 > 0) || d1 == d2 || d3 == d4)
						continue;
					const Type s = d1 / (d1 - d2), t = d3 / (d3 - d4);
					gap = std::max(gap, std::abs(a.z() + s * (b.z() - a.z()) - g.z() - t * (h.z() - g.z())));
				}
		}
	return static_cast<float>(gap);
}

// the shortest piece of an edge that is still cut, and the reach of a query
void ReferenceScale(const Mesh& reference, const std::vector<float>& tolerances, float& shortest, float& reach)
{
	double edges = 0;
	for (const Face& face : reference.faces)
		for (int c = 0; c < 3; ++c)
			edges += (reference.vertices[face[c]] - reference.vertices[face[(c + 1) % 3]]).norm();
	shortest = reference.faces.empty() ? 0.f : static_cast<float>(edges / (3 * reference.faces.size())) * kShortestShare;
	float largest = 0;
	for (const float tolerance : tolerances)
		largest = std::max(largest, tolerance);
	reach = std::sqrt(largest) * 1.001f + std::numeric_limits<float>::min();
}

// the faces at each vertex, in their order
void FacesAtVertices(const Mesh& reference, std::vector<uint32_t>& start, std::vector<uint32_t>& at)
{
	const size_t numRef = reference.vertices.size();
	start.assign(numRef + 1, 0);
	for (const Face& face : reference.faces)
		for (int c = 0; c < 3; ++c)
			++start[face[c] + 1];
	for (size_t r = 0; r < numRef; ++r)
		start[r + 1] += start[r];
	at.resize(start[numRef]);
	std::vector<uint32_t> next(start.begin(), start.end() - 1);
	for (size_t f = 0; f < reference.faces.size(); ++f)
		for (int c = 0; c < 3; ++c)
			at[next[reference.faces[f][c]]++] = static_cast<uint32_t>(f);
}

// The face across each side of each face: side c runs from corner c to the
// next. NO_ID where no single other face has the side, or it runs the same way
// there.
void FacesAcross(const Mesh& reference, const std::vector<uint32_t>& start, const std::vector<uint32_t>& at, std::vector<uint32_t>& across)
{
	across.assign(reference.faces.size() * 3, math::NO_ID);
	for (size_t f = 0; f < reference.faces.size(); ++f)
		for (int c = 0; c < 3; ++c) {
			if (across[3 * f + c] != math::NO_ID)
				continue;
			const uint32_t a = reference.faces[f][c], b = reference.faces[f][(c + 1) % 3];
			unsigned same = 0, opposite = 0;
			size_t other = 0;
			for (uint32_t i = start[a]; i < start[a + 1]; ++i) {
				const Face& corners = reference.faces[at[i]];
				for (int k = 0; k < 3; ++k) {
					same += corners[k] == a && corners[(k + 1) % 3] == b;
					if (corners[k] == b && corners[(k + 1) % 3] == a) {
						++opposite;
						other = 3 * size_t(at[i]) + k;
					}
				}
			}
			if (same == 1 && opposite == 1) {
				across[3 * f + c] = static_cast<uint32_t>(other / 3);
				across[other] = static_cast<uint32_t>(f);
			}
		}
}

// The distance bound of one run: the reference surface, the face that holds
// each reference vertex, and the two-sided test of a collapse: the reference
// vertices and edges against the faces after it, and its new edges against the
// reference.
// Faces are named by their slot, the index they had on entry, which the
// half-edge structure keeps in `faceSlot` through its renumbering.
class DistanceBound
{
	public:
	DistanceBound(DecimatorPart& part, const HalfMesh& halfMesh, std::vector<uint32_t>& faceSlot) :
	    part(part), halfMesh(halfMesh), faceSlot(faceSlot), refTolerance(part.shared ? *part.shared->tolerance : part.refTolerance), refSpent(part.shared ? *part.shared->spent : part.refSpent), refIndex(part.refIndex), ownedHead(part.ownedHead), ownedNext(part.shared ? *part.shared->ownedNext : part.ownedNext), faceError(part.faceError), throughHead(part.throughHead), throughPool(part.throughPool), reference(part.shared ? part.shared->mesh : ownReference), refStart(part.shared ? *part.shared->start : ownStart), refAt(part.shared ? *part.shared->at : ownAt), refAcross(part.shared ? part.shared->across : ownAcross)
	{
		const size_t numVertices = part.vertices.size(), numFaces = part.faces.size();
		const bool own = !part.shared && part.refVertices.empty();
		if (own) {
			part.refVertices = part.vertices;
			part.refFaces = part.faces;
			part.refId = part.vertexId;
			refIndex.resize(numVertices);
			std::iota(refIndex.begin(), refIndex.end(), 0u);
		}
		if (!part.shared) {
			ownReference.vertices = std::move(part.refVertices);
			ownReference.faces = std::move(part.refFaces);
		}
		numRef = static_cast<uint32_t>(reference.vertices.size());
		ASSERT(refIndex.size() == numVertices && refTolerance.size() == numRef);
		ASSERT(refSpent.empty() || refSpent.size() == numRef);
		ASSERT(ownedHead.empty() || ownedHead.size() == numFaces);
		ASSERT(ownedNext.empty() || ownedNext.size() == numRef);
		ASSERT(faceError.empty() || faceError.size() == numFaces);
		if (ownedHead.empty())
			ownedHead.assign(numFaces, math::NO_ID);
		if (ownedNext.empty())
			ownedNext.assign(numRef, math::NO_ID);
		if (faceError.empty())
			faceError.assign(numFaces, 0.f);
		faceSlot.resize(numFaces);
		std::iota(faceSlot.begin(), faceSlot.end(), 0u);
		slotFace = faceSlot;
		if (part.shared) {
			bvh = &*part.shared->tree;
			shortest = part.shared->shortest;
			reach = part.shared->reach;
		} else {
			// few queries for each face of the reference: the tree that is quick to build
			ownTree.emplace(reference, 4u, TriangleBVH::Split::Morton);
			bvh = &*ownTree;
			ReferenceScale(reference, refTolerance, shortest, reach);
			FacesAtVertices(reference, ownStart, ownAt);
			if (part.wholeFaces)
				FacesAcross(reference, ownStart, ownAt, ownAcross);
		}
		if (part.wholeFaces) {
			ASSERT(refAcross.size() == reference.faces.size() * 3);
			walkStamp.assign(reference.faces.size(), 0);
		}
		// who stands for each reference vertex
		holder.assign(numRef, kOutside);
		for (size_t f = 0; f < numFaces; ++f)
			for (uint32_t r = ownedHead[f]; r != math::NO_ID; r = ownedNext[r])
				holder[r] = static_cast<uint32_t>(f);
		hint.resize(numVertices);
		near.resize(numVertices);
		for (size_t v = 0; v < numVertices; ++v) {
			if (refIndex[v] != math::NO_ID)
				holder[refIndex[v]] = kPresent | static_cast<uint32_t>(v);
			// (the last of its faces: the queries of a vertex start from one)
			const bool known = refIndex[v] != math::NO_ID && refStart[refIndex[v]] < refStart[refIndex[v] + 1];
			hint[v] = known ? refAt[refStart[refIndex[v] + 1] - 1] : uint32_t(math::NO_ID);
			near[v] = known ? 0.f : -1.f;
		}
		stamp.assign(numRef, 0);
		tentative.resize(numRef);
		slotStamp.assign(numFaces, 0);
		slotFan.resize(numFaces);
		witness.assign(numFaces, math::NO_ID);
		startHolder = part.shared ? part.shared->holder : &part.refHolder;
		ASSERT(!part.handsOver || (startHolder && startHolder->size() == numRef));
		outlineAt.reserve(part.outlineEdges.size());
		for (uint32_t i = 0; i < part.outlineEdges.size(); ++i)
			outlineAt.emplace((uint64_t(part.outlineEdges[i].a) << 32) | part.outlineEdges[i].b, i);
		if (part.handsOver) {
			for (uint32_t i = 0; i < part.outlineEdges.size(); ++i)
				for (uint32_t t = (*part.callerThroughHead)[part.outlineEdges[i].inside]; t != math::NO_ID; t = (*part.callerThroughPool)[t].next)
					outlineThrough.push_back({PairKey((*part.callerThroughPool)[t].ra, (*part.callerThroughPool)[t].rb), i});
			std::sort(outlineThrough.begin(), outlineThrough.end());
		}
		ASSERT(throughHead.empty() || throughHead.size() == numFaces);
		if (throughHead.empty())
			throughHead.assign(numFaces, math::NO_ID);
		// The smallest tolerance among what each face stands for. A face of the
		// reference stands for itself; one that comes from an earlier run may
		// stand for anything in the part.
		float smallest = part.shared ? part.shared->smallest : std::numeric_limits<float>::max();
		if (!part.shared)
			for (const float tolerance : refTolerance)
				if (tolerance > 0)
					smallest = std::min(smallest, tolerance);
		least.resize(numFaces);
		for (size_t f = 0; f < numFaces; ++f) {
			float tolerance = own || part.unmeasured ? std::numeric_limits<float>::max() : smallest;
			const auto Take = [&](uint32_t r) { tolerance = refTolerance[r] > 0 ? std::min(tolerance, refTolerance[r]) : 0.f; };
			for (int c = 0; c < 3; ++c)
				if (refIndex[part.faces[f][c]] != math::NO_ID)
					Take(refIndex[part.faces[f][c]]);
			for (uint32_t r = ownedHead[f]; r != math::NO_ID; r = ownedNext[r])
				Take(r);
			least[f] = tolerance;
		}
		shortcut = refSpent.empty() && part.faceErrorBothWays;
	}

	// tolerance of a vertex that has not moved
	float Tolerance(VIndex v) const { return refIndex[v] != math::NO_ID ? refTolerance[refIndex[v]] : 0.f; }

	// The collapse of v0-v1 into `p`: `keep` stays in place and takes `removed`,
	// or with keep == NO_ID both move. `source` is the endpoint the survivor
	// stands exactly on, if any. True when the reference around the changed
	// faces stays within its tolerance of the new faces, and the new faces
	// within the tolerance of the reference; Commit() then records it.
	bool Check(VIndex v0, VIndex v1, VIndex keep, VIndex removed, VIndex source, const Vertex& p)
	{
		const std::vector<Vertex>& vertices = part.vertices;
		++checkId;
		fan.clear();
		points.clear();
		wings.clear();
		neighbors.clear();
		crossings.clear();
		beyond.clear();
		passes.clear();
#ifdef HALFMESH_TEST_HOOKS
		passed = false;
		++part.numMeasured;
#endif
		ratio = 0;
		leastSeen = std::numeric_limits<float>::max();
		survivorAt = p;
		ends[0] = v0;
		ends[1] = v1;
		seen.clear();
		survivorId = keep != math::NO_ID ? keep : source != math::NO_ID ? source
		                                                                : kNewVertex;
		const VIndex movers[2] = {keep == math::NO_ID ? v0 : removed, keep == math::NO_ID ? v1 : VIndex(math::NO_ID)};
		for (const VIndex mover : movers) {
			if (mover == math::NO_ID)
				continue;
			for (const FIndex iF : halfMesh.VAdjacentFaces(mover)) {
				const Face face = halfMesh.F(iF);
				const bool has0 = face[0] == v0 || face[1] == v0 || face[2] == v0;
				const bool has1 = face[0] == v1 || face[1] == v1 || face[2] == v1;
				FanFace entry;
				entry.slot = faceSlot[iF];
				entry.face = iF;
				entry.kept = !(has0 && has1);
				entry.error = 0;
				if (!entry.kept && mover != movers[0])
					continue; // the faces of the edge are listed once
				for (int c = 0; c < 3; ++c) {
					entry.ids[c] = face[c] == mover ? VIndex(math::NO_ID) : face[c];
					entry.name[c] = face[c] == mover ? survivorId : face[c];
					entry.corner[c] = face[c] == mover ? p : vertices[face[c]];
					entry.spoke[c] = math::NO_ID;
					if (!entry.kept && face[c] != v0 && face[c] != v1)
						wings.push_back(face[c]);
				}
				slotStamp[entry.slot] = checkId;
				slotFan[entry.slot] = static_cast<uint32_t>(fan.size());
				fan.push_back(entry);
			}
		}
		// A candidate that was refused is tried again when a face near it
		// changes, and often the same reference vertex refuses it again: the one
		// that last found no face of a fan is asked first, before any is listed.
		// It decides as the loop below would, so it only refuses sooner.
		for (const FanFace& face : fan) {
			const uint32_t r = witness[face.slot];
			if (r == math::NO_ID)
				continue;
			// (one that another face holds by now has nothing to say here)
			bool stays = holder[r] != face.slot;
			for (uint32_t i = 0; i < fan.size() && !stays; ++i)
				stays = fan[i].kept && DistanceSq(fan[i], reference.vertices[r]) <= refTolerance[r];
			if (!stays)
				return false;
			witness[face.slot] = math::NO_ID;
		}
		// A point is no nearer to a face than to its plane, or to a sphere around
		// it: a face that cannot beat the best so far is not measured. A little
		// under, to stay a lower bound in floats.
		for (FanFace& face : fan) {
			if (!face.kept)
				continue;
			face.center = (face.corner[0] + face.corner[1] + face.corner[2]) / Type(3);
			face.radius = std::sqrt(std::max({(face.corner[0] - face.center).squaredNorm(), (face.corner[1] - face.center).squaredNorm(), (face.corner[2] - face.center).squaredNorm()}));
			const Vertex normal = (face.corner[1] - face.corner[0]).cross(face.corner[2] - face.corner[0]);
			const Type length = normal.norm();
			face.normal = length > 0 ? Vertex(normal / length) : Vertex(Vertex::Zero());
			// the new edges: from the survivor to each vertex around it
			for (int c = 0; c < 3; ++c) {
				const VIndex neighbor = face.ids[c];
				if (neighbor == math::NO_ID)
					continue;
				const auto found = std::find(neighbors.begin(), neighbors.end(), neighbor);
				face.spoke[c] = static_cast<uint32_t>(found - neighbors.begin());
				if (found == neighbors.end())
					neighbors.push_back(neighbor);
			}
		}
		// Input to output. A reference vertex is held by one face, which it stays
		// within its tolerance of: the vertices the changed faces held, and the
		// endpoints that leave their reference vertex, each look for a face of
		// the new fan.
		for (const VIndex mover : movers)
			if (mover != math::NO_ID && mover != source && refIndex[mover] != math::NO_ID)
				points.push_back({refIndex[mover], math::NO_ID});
		for (uint32_t i = 0; i < fan.size(); ++i)
			for (uint32_t r = ownedHead[fan[i].slot]; r != math::NO_ID; r = ownedNext[r])
				points.push_back({r, i});
		for (Point& point : points) {
			const Vertex& q = reference.vertices[point.ref];
			const float tolerance = refTolerance[point.ref];
			float best = std::numeric_limits<float>::max();
			uint32_t owner = math::NO_ID;
			if (point.owner != math::NO_ID && fan[point.owner].kept) {
				best = DistanceSq(fan[point.owner], q);
				owner = point.owner;
			}
			if (owner == math::NO_ID || !(best <= kOwnerShare * tolerance))
				for (uint32_t i = 0; i < fan.size(); ++i) {
					if (!fan[i].kept || i == point.owner || NoNearerSq(fan[i], q) >= best)
						continue;
					const float distanceSq = DistanceSq(fan[i], q);
					if (distanceSq < best) {
						best = distanceSq;
						owner = i;
					}
				}
			if (owner == math::NO_ID || !(best <= tolerance)) {
				if (point.owner != math::NO_ID)
					witness[fan[point.owner].slot] = point.ref;
				return false;
			}
			point.owner = owner;
			stamp[point.ref] = checkId;
			tentative[point.ref] = owner;
			fan[owner].error = std::max(fan[owner].error, std::sqrt(best) + (refSpent.empty() ? 0.f : refSpent[point.ref]));
			leastSeen = std::min(leastSeen, tolerance);
			if (tolerance > 0)
				ratio = std::max(ratio, best / tolerance);
		}
		// Where the faces before the collapse and those after it are two height
		// fields over one outline, no point of either is further from the other
		// than the two are apart in height, HeightGap(). `faceError` says how
		// far the faces before are from what they stand for, and it from them:
		// the faces after are no further than that and the gap. Under the
		// smallest tolerance among what they stand for, nothing is left to
		// measure.
		if (shortcut) {
			float most = 0, tolerance = std::numeric_limits<float>::max();
			for (const FanFace& entry : fan) {
				most = std::max(most, faceError[entry.slot]);
				tolerance = std::min(tolerance, least[entry.slot]);
			}
			if (tolerance > 0 && most * most < tolerance) {
				const float gap = HeightGap(halfMesh, vertices, v0, v1, keep, removed, survivorId, p);
				const float all = (most + gap) * kGapMargin;
				if (gap >= 0 && all * all <= tolerance) {
					for (FanFace& entry : fan)
						entry.error = std::max(entry.error, all);
					ratio = std::max(ratio, all * all / tolerance);
					sampled = 0;
					// An edge that passed over a face before passes over one
					// after, and which is not looked up. One with an end that
					// a face of the fan holds is followed, for the faces it
					// passes over, and where that fails it passes over any.
					const auto OverAny = [this](uint32_t ra, uint32_t rb) {
						for (const FanFace& after : fan)
							if (after.kept)
								passes.push_back({after.slot, ra, rb});
					};
					for (const FanFace& before : fan)
						for (uint32_t t = throughHead[before.slot]; t != math::NO_ID; t = throughPool[t].next)
							if (stamp[throughPool[t].ra] != checkId && stamp[throughPool[t].rb] != checkId)
								OverAny(throughPool[t].ra, throughPool[t].rb);
					for (const Point& point : points)
						for (uint32_t at = refStart[point.ref]; at < refStart[point.ref + 1]; ++at) {
							const Face& corners = reference.faces[refAt[at]];
							const bool held[3] = {stamp[corners[0]] == checkId, stamp[corners[1]] == checkId, stamp[corners[2]] == checkId};
							const int first = held[0] ? 0 : held[1] ? 1
							                                        : 2;
							if (corners[first] != point.ref)
								continue;
							for (int c = 0; c < 3; ++c) {
								const int next = (c + 1) % 3;
								if ((!held[c] && !held[next]) || (held[c] && held[next] && tentative[corners[c]] == tentative[corners[next]]))
									continue;
								const size_t known = passes.size(), measured = beyond.size();
								if (!EdgeCovered(corners[c], corners[next])) {
									passes.resize(known);
									beyond.resize(measured);
									OverAny(corners[c], corners[next]);
								}
							}
						}
#ifdef HALFMESH_TEST_HOOKS
					passed = true;
#endif
					// the survivor is measured when a later collapse asks
					survivorHint = source != math::NO_ID ? hint[source] : hint[v0] != math::NO_ID ? hint[v0]
					                                                                              : hint[v1];
					survivorNear = source != math::NO_ID ? near[source] : -1.f;
					survivorRef = source != math::NO_ID ? refIndex[source] : uint32_t(math::NO_ID);
					return true;
				}
			}
		}
		// The distance to one face is convex, so a reference edge whose two ends
		// one face holds lies within the tolerance of that face. Any other edge
		// at a vertex that changed hands is followed from face to face,
		// EdgeCovered(). Each triangle is taken at its first such corner. Where
		// an edge was found this close to a new edge, the point of the new edge
		// there is as close to the triangles of the edge: kept for the other
		// direction, below.
		sampled = 0;
		for (const Point& point : points)
			for (uint32_t at = refStart[point.ref]; at < refStart[point.ref + 1]; ++at) {
				const Face& corners = reference.faces[refAt[at]];
				const bool held[3] = {stamp[corners[0]] == checkId, stamp[corners[1]] == checkId, stamp[corners[2]] == checkId};
				const int first = held[0] ? 0 : held[1] ? 1
				                                        : 2;
				if (corners[first] != point.ref)
					continue;
				if (held[0] && held[1] && held[2] && tentative[corners[0]] == tentative[corners[1]] && tentative[corners[1]] == tentative[corners[2]])
					continue;
				const float toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
				leastSeen = std::min(leastSeen, toleranceSq);
				for (int c = 0; c < 3; ++c) {
					const int next = (c + 1) % 3;
					if (!held[c] && !held[next])
						continue;
					if (held[c] && held[next] && tentative[corners[c]] == tentative[corners[next]])
						continue;
					const Cut* cut = EdgeCovered(corners[c], corners[next]);
					if (!cut)
						return false;
					// what the cuts say of the new edges holds for the tolerance
					// of the triangle, the smallest of its three
					for (unsigned i = 0; i < cut->count; ++i)
						if (cut->gap[i] * cut->gap[i] <= toleranceSq) {
							if (cut->along[i] <= 0)
								seen.push_back({cut->gap[i], refAt[at], toleranceSq});
							else
								crossings.push_back({cut->spoke[i], math::NO_ID, cut->along[i], {cut->gap[i], refAt[at], toleranceSq}});
						}
					if (cut->atSurvivor >= 0 && cut->atSurvivor * cut->atSurvivor <= toleranceSq)
						seen.push_back({cut->atSurvivor, refAt[at], toleranceSq});
				}
			}
		// The edges that pass over a face that changes, with both ends held
		// elsewhere: followed again from one end to the other. One with an end
		// that changed hands was taken above.
		for (const FanFace& entry : fan)
			for (uint32_t t = throughHead[entry.slot]; t != math::NO_ID; t = throughPool[t].next) {
				const uint32_t ra = throughPool[t].ra, rb = throughPool[t].rb;
				if (stamp[ra] != checkId && stamp[rb] != checkId && !ThroughCovered(ra, rb))
					return false;
			}
		// Output to input. The distance to one triangle is convex along a
		// segment: between two points of a new edge that are within the
		// tolerance of the same reference triangle, the edge is too. The points
		// known are the survivor, those where reference edges were found next
		// to the new edge above, and the vertex at its far end; a piece between
		// two of them with no triangle in common is measured against the
		// reference itself, SegmentWithin(). Inside a new
		// face the gap to a reference that continues under it peaks at a vertex
		// of one of the two surfaces or where their edges cross, which the edges
		// and the test above cover; where the reference ends, a face may be
		// tested itself, below.
		// The survivor: where it was measured before, else the nearest of the
		// triangles a cut found next to it, else of the faces its endpoints
		// were nearest to, and only then a query.
		Hit hitSurvivor;
		Stop first;
		first.along = 0;
		first.count = 0;
		if (source != math::NO_ID) {
			if (!VertexHit(source, hitSurvivor))
				return false;
		} else {
			hitSurvivor.face = math::NO_ID;
			hitSurvivor.distance = std::numeric_limits<float>::max();
			for (const Hit& hit : seen)
				if (hit.distance < hitSurvivor.distance)
					hitSurvivor = hit;
			if (hitSurvivor.face == math::NO_ID) {
				for (const VIndex end : {v0, v1}) {
					if (hint[end] == math::NO_ID || hint[end] == hitSurvivor.face)
						continue;
					const Face& corners = reference.faces[hint[end]];
					const float toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
					const float distanceSq = ToFaceSq(hint[end], p);
					if (distanceSq <= toleranceSq && distanceSq < hitSurvivor.distance * hitSurvivor.distance)
						hitSurvivor = {std::sqrt(distanceSq), hint[end], toleranceSq};
				}
			}
			if (hitSurvivor.face == math::NO_ID) {
				if (!Query(p, hint[v0] != math::NO_ID ? hint[v0] : hint[v1], hitSurvivor))
					return false;
			} else {
				Record(hitSurvivor.distance, hitSurvivor.face, hitSurvivor.toleranceSq);
			}
		}
		first.Add(hitSurvivor);
		for (const Hit& hit : seen)
			first.Add(hit);
		survivorHint = hitSurvivor.face;
		survivorNear = hitSurvivor.distance;
		spokeHead.assign(neighbors.size(), math::NO_ID);
		for (uint32_t i = 0; i < crossings.size(); ++i) {
			crossings[i].next = spokeHead[crossings[i].spoke];
			spokeHead[crossings[i].spoke] = i;
		}
		for (uint32_t n = 0; n < neighbors.size(); ++n) {
			const VIndex neighbor = neighbors[n];
			// with one endpoint in place, its edge to a wing is where it was
			if (keep != math::NO_ID && std::find(wings.begin(), wings.end(), neighbor) != wings.end())
				continue;
			Hit hitNeighbor;
			if (!VertexHit(neighbor, hitNeighbor))
				return false;
			// From the survivor outward through the points where reference edges
			// were cut along this edge. An edge is cut once for each triangle
			// it is a side of, and two stops with a triangle in common lie along
			// it: the edge between them is as close to it as they are.
			covered.clear();
			for (uint32_t i = spokeHead[n]; i != math::NO_ID; i = crossings[i].next)
				covered.push_back(i);
			std::sort(covered.begin(), covered.end(), [this](uint32_t a, uint32_t b) { return crossings[a].along < crossings[b].along; });
			const Vertex& end = vertices[neighbor];
			Stop last = first;
			const auto Reach = [&](const Stop& stop) {
				for (unsigned i = 0; i < stop.count; ++i)
					for (unsigned j = 0; j < last.count; ++j)
						if (stop.hit[i].face == last.hit[j].face) {
							Record(std::max(stop.hit[i].distance, last.hit[j].distance), stop.hit[i].face, stop.hit[i].toleranceSq);
							return true;
						}
				return SegmentWithin(p + (end - p) * last.along, last.hit[0], p + (end - p) * stop.along, stop.hit[0]);
			};
			for (size_t i = 0; i < covered.size();) {
				Stop stop;
				stop.along = crossings[covered[i]].along;
				stop.count = 0;
				for (; i < covered.size() && crossings[covered[i]].along == stop.along; ++i)
					stop.Add(crossings[covered[i]].hit);
				if (!Reach(stop))
					return false;
				last = stop;
			}
			// a vertex that sits on a corner of a triangle the last stop is on
			// lies on that triangle
			bool onLast = false;
			if (refIndex[neighbor] != math::NO_ID)
				for (unsigned i = 0; i < last.count && !onLast; ++i) {
					const Face& corners = reference.faces[last.hit[i].face];
					if (corners[0] == refIndex[neighbor] || corners[1] == refIndex[neighbor] || corners[2] == refIndex[neighbor]) {
						Record(last.hit[i].distance, last.hit[i].face, last.hit[i].toleranceSq);
						onLast = true;
					}
				}
			Stop stop;
			stop.along = 1;
			stop.count = 0;
			stop.Add(hitNeighbor);
			if (!onLast && !Reach(stop))
				return false;
		}
		// Along an open edge the reference ends, and a new face there that is
		// turned against it may reach over the gap beyond, where nothing of the
		// reference is close and no vertex or edge of it speaks: such a face is tested
		// whole. The distance to one triangle is convex over a piece of the
		// face, so it lies under the plane through its values at the corners,
		// and the reference is no further than the lowest of the three planes
		// the corners' faces give. A piece is within the tolerance once that
		// says so, or once it is small enough for the distances at its corners
		// to; any other piece is cut in two.
		// The reference ends under a face that a vertex of one of its open edges
		// lies over, or that holds one, or that such an edge passes over. Where
		// one open edge alone crosses a face from a corner of it, the distance
		// to that edge is convex over what of the face lies beyond. With no open
		// edge across it a face lies over the reference all of it or none of
		// it, which its middle tells.
		// The outline of a piece cut from a larger mesh is an open edge of the
		// piece only: the input goes on beyond a frozen vertex.
		const auto Open = [&](VIndex v) { return halfMesh.VIsBoundary(v) && (part.frozen.empty() || !part.frozen[v]); };
		const bool survivorOpen = Open(v0) || Open(v1);
		// With `wholeFaces` every new face is shown whole: by the reference
		// that lies straight under it, else cut in pieces as above.
		const auto FaceWithin = [&](FanFace& entry) {
			bool open = survivorOpen, turned = false;
			for (int c = 0; c < 3; ++c)
				open = open || (entry.ids[c] != math::NO_ID && Open(entry.ids[c]));
			if (!open && !part.wholeFaces)
				return true;
			pieces.clear();
			pieces.emplace_back();
			for (int c = 0; c < 3; ++c) {
				Hit& hit = pieces[0].hit[c];
				pieces[0].x[c] = entry.corner[c];
				if (entry.ids[c] == math::NO_ID)
					hit = hitSurvivor;
				else if (!VertexHit(entry.ids[c], hit))
					return false;
				const Face& corners = reference.faces[hit.face];
				const Vertex normal = (reference.vertices[corners[1]] - reference.vertices[corners[0]]).cross(reference.vertices[corners[2]] - reference.vertices[corners[0]]);
				turned = turned || !(std::abs(normal.dot(entry.normal)) >= kCosTurned * normal.norm());
			}
			const uint32_t index = static_cast<uint32_t>(&entry - fan.data());
			if (part.wholeFaces) {
				seeds.clear();
				for (const Point& point : points)
					if (point.owner == index)
						seeds.push_back(point.ref);
				// Its sides: the new ones were measured above, and one that
				// is where it was is a side of this face or of one that goes.
				float known = sampled, smallest = leastSeen, whole;
				for (const FanFace& before : fan)
					if (!before.kept || before.slot == entry.slot) {
						known = std::max(known, faceError[before.slot]);
						smallest = std::min(smallest, least[before.slot]);
					}
				if (!WholeWithin(known, smallest, std::max(entry.error, known), whole))
					return false;
				entry.error = std::max(entry.error, whole);
				return true;
			}
			if (!turned)
				return true;
			bool ends = false;
			for (size_t i = 0; i < points.size() && !ends; ++i)
				ends = (points[i].owner == index || Over(entry.corner, entry.normal, reference.vertices[points[i].ref])) && OnOpenEdge(points[i].ref);
			for (size_t i = 0; i < passes.size() && !ends; ++i)
				ends = passes[i].slot == entry.slot && OnOpenEdge(passes[i].ra) && OnOpenEdge(passes[i].rb);
			if (!ends) {
				Hit hitCenter;
				if (!Query(entry.center, pieces[0].hit[0].face, hitCenter))
					return false;
				ends = !GoesOnUnder(entry.center, hitCenter.face);
			}
#ifdef HALFMESH_TEST_HOOKS
			++part.numTurned;
			part.numWhole += ends;
#endif
			return !ends || PiecesWithin();
		};
		for (FanFace& entry : fan)
			if (entry.kept && !FaceWithin(entry))
				return false;
		for (FanFace& entry : fan)
			entry.error = std::max(entry.error, sampled);
		survivorRef = source != math::NO_ID ? refIndex[source] : uint32_t(math::NO_ID);
		return true;
	}

	// Record the collapse the last Check() accepted; before the structure changes.
	void Commit()
	{
		for (const FanFace& entry : fan)
			ownedHead[entry.slot] = math::NO_ID;
		for (const Point& point : points) {
			const uint32_t slot = fan[point.owner].slot;
			ownedNext[point.ref] = ownedHead[slot];
			ownedHead[slot] = point.ref;
			holder[point.ref] = slot;
		}
		// A face keeps what it held: its third edge is where it was and is not
		// measured again. The faces that go leave theirs to the faces that
		// stay, which take over their edges.
		float left = 0;
		for (const FanFace& entry : fan)
			if (!entry.kept)
				left = std::max(left, faceError[entry.slot]);
		for (const FanFace& entry : fan)
			if (entry.kept)
				faceError[entry.slot] = std::max({faceError[entry.slot], entry.error, left});
		// what the faces before stood for, the faces after do, with what was
		// measured against them
		float tolerance = leastSeen;
		for (const FanFace& entry : fan)
			tolerance = std::min(tolerance, least[entry.slot]);
		for (const FanFace& entry : fan)
			if (entry.kept)
				least[entry.slot] = tolerance;
		// and a face further out, the piece of a reference edge that was
		// followed over it
		for (const Beyond& one : beyond) {
			faceError[one.slot] = std::max(faceError[one.slot], one.error);
			least[one.slot] = std::min(least[one.slot], one.toleranceSq);
		}
		// the edges that passed over the faces before were followed again
		for (const FanFace& entry : fan)
			DropThrough(entry.slot);
		for (const Passed& one : passes)
			AddThrough(one.slot, one.ra, one.rb);
		part.maxRatio = std::max(part.maxRatio, ratio);
#ifdef HALFMESH_TEST_HOOKS
		part.numShortcuts += passed;
#endif
	}

	// A part that comes with nothing on record, DecimatorPart::unmeasured: give
	// each reference vertex without a vertex on it to the nearest face, and
	// measure the whole part the way Check() measures a fan. Input to output,
	// the reference vertices against the faces that take them and the reference
	// edges from face to face; output to input, the vertices and the edges
	// against the reference, and a turned face at an open edge whole. What is
	// measured is written to `faceError` and `least` as Commit() would. False
	// when something is not shown within its tolerance: `offending` then lists
	// the reference vertices around each such place.
	bool Adopt(std::vector<uint32_t>& offending)
	{
		ASSERT(!part.shared && refSpent.empty());
		const std::vector<Vertex>& vertices = part.vertices;
		const VIndex numVertices = static_cast<VIndex>(vertices.size());
		const FIndex numFaces = static_cast<FIndex>(part.faces.size());
		throughPool.clear();
		throughFree = math::NO_ID;
		std::fill(throughHead.begin(), throughHead.end(), uint32_t(math::NO_ID));
		// no fan: every face is one a collapse leaves as it is
		++checkId;
		fan.clear();
		beyond.clear();
		ratio = 0;
		std::vector<uint8_t> blamed(numRef, 0);
		const auto Blame = [&](uint32_t r) {
			if (!blamed[r]) {
				blamed[r] = 1;
				offending.push_back(r);
			}
		};
		const auto BlameFace = [&](FIndex iF) {
			const Face face = halfMesh.F(iF);
			for (int c = 0; c < 3; ++c)
				if (refIndex[face[c]] != math::NO_ID)
					Blame(refIndex[face[c]]);
			for (uint32_t r = ownedHead[faceSlot[iF]]; r != math::NO_ID; r = ownedNext[r])
				Blame(r);
		};
		const auto BlameAround = [&](VIndex v) {
			for (const FIndex iF : halfMesh.VAdjacentFaces(v))
				BlameFace(iF);
			const TriangleBVH::NearestNeighbor nearest = bvh->NearestPoint(vertices[v]);
			if (nearest.IsValid())
				for (int c = 0; c < 3; ++c)
					Blame(reference.faces[nearest.idxFace][c]);
		};
		// Input to output, the vertices: each to a face it is within its
		// tolerance of. From the face of a neighbor that has one, downhill over
		// the faces next to it; where that does not end within the tolerance,
		// the nearest face of all.
		Mesh surface;
		std::optional<TriangleBVH> tree;
		const auto Tree = [&]() -> const TriangleBVH& {
			if (!tree) {
				surface.vertices = vertices;
				surface.faces = part.faces;
				tree.emplace(surface, 4u, TriangleBVH::Split::Morton);
			}
			return *tree;
		};
		// how far a face is looked for, for a squared tolerance: a little
		// over it, the distance itself being compared after
		const auto Within = [](float toleranceSq) { return std::min(std::sqrt(toleranceSq) * 1.001f + std::numeric_limits<float>::min(), std::numeric_limits<float>::max()); };
		const auto ToFaceSq = [&](FIndex iF, const Vertex& x) {
			const Face face = halfMesh.F(iF);
			return math::DistanceBetweenTriangleAndPointSquared<Type>(vertices[face[0]], vertices[face[1]], vertices[face[2]], x, nullptr);
		};
		{
			std::vector<uint32_t> queue;
			queue.reserve(numRef);
			for (uint32_t r = 0; r < numRef; ++r)
				if (holder[r] != kOutside)
					queue.push_back(r);
			const auto Take = [&](uint32_t r, FIndex from) {
				const Vertex& q = reference.vertices[r];
				const float tolerance = refTolerance[r];
				FIndex at = from;
				float best = std::numeric_limits<float>::max();
				if (at != math::NO_ID) {
					best = ToFaceSq(at, q);
					for (unsigned step = 0; step < kMostDownhill; ++step) {
						FIndex better = math::NO_ID;
						for (int c = 0; c < 3; ++c) {
							const HIndex twin = halfMesh.HeTwin(halfMesh.FHalfEdgeNth(at, c));
							if (halfMesh.HeIsBoundary(twin))
								continue;
							const float distanceSq = ToFaceSq(halfMesh.HeFace(twin), q);
							if (distanceSq < best) {
								best = distanceSq;
								better = halfMesh.HeFace(twin);
							}
						}
						if (better == math::NO_ID)
							break;
						at = better;
					}
				}
				if ((at == math::NO_ID || !(best <= tolerance)) && tolerance > 0) {
					const TriangleBVH::NearestNeighbor nearest = Tree().NearestPoint(q, Within(tolerance));
					if (nearest.IsValid()) {
						at = nearest.idxFace;
						best = ToFaceSq(at, q);
					}
				}
				if (at == math::NO_ID || !(best <= tolerance)) {
					Blame(r);
					holder[r] = kUnheld;
					return;
				}
				const uint32_t slot = faceSlot[at];
				ownedNext[r] = ownedHead[slot];
				ownedHead[slot] = r;
				holder[r] = slot;
				faceError[slot] = std::max(faceError[slot], std::sqrt(best) + (refSpent.empty() ? 0.f : refSpent[r]));
				least[slot] = std::min(least[slot], tolerance);
				ratio = std::max(ratio, best / tolerance);
			};
			const auto FaceOf = [&](uint32_t r) {
				if (holder[r] == kUnheld)
					return FIndex(math::NO_ID);
				if (!(holder[r] & kPresent))
					return FIndex(slotFace[holder[r]]);
				for (const FIndex iF : halfMesh.VAdjacentFaces(holder[r] & ~kPresent))
					return iF;
				return FIndex(math::NO_ID);
			};
			for (size_t next = 0; next < queue.size(); ++next) {
				const uint32_t r = queue[next];
				const FIndex from = FaceOf(r);
				for (uint32_t at = refStart[r]; at < refStart[r + 1]; ++at)
					for (const uint32_t other : {reference.faces[refAt[at]][0], reference.faces[refAt[at]][1], reference.faces[refAt[at]][2]})
						if (holder[other] == kOutside) {
							Take(other, from);
							queue.push_back(other);
						}
			}
			// what no vertex of the part leads to
			for (uint32_t r = 0; r < numRef; ++r)
				if (holder[r] == kOutside && refStart[r] < refStart[r + 1])
					Take(r, math::NO_ID);
			for (uint32_t r = 0; r < numRef; ++r)
				if (holder[r] == kUnheld)
					holder[r] = kOutside;
		}
		// Output to input, the vertices.
		std::vector<Hit> hits(numVertices);
		std::vector<float> vertexError(numVertices, 0.f);
		std::vector<uint8_t> vertexOut(numVertices, 0);
		for (VIndex v = 0; v < numVertices; ++v) {
			sampled = 0;
			if (!VertexHit(v, hits[v])) {
				vertexOut[v] = 1;
				BlameAround(v);
				continue;
			}
			vertexError[v] = sampled;
		}
		// Input to output, the edges: each once, from its lower end or as the
		// only side on it. An edge both of whose ends one face holds, or has as
		// a corner, lies within the tolerance of that face; any other is
		// followed from the face that holds one end to the other end.
		const auto ApplyBeyond = [&]() {
			for (const Beyond& one : beyond) {
				faceError[one.slot] = std::max(faceError[one.slot], one.error);
				least[one.slot] = std::min(least[one.slot], one.toleranceSq);
			}
			beyond.clear();
		};
		// An edge the walk does not follow to its end is measured against the
		// faces themselves: a piece of it lies within the tolerance of a face
		// that both its ends are within the tolerance of, and any other piece
		// is cut in two at a point that has to be within it of some face.
		struct Span
		{
			Vertex x0, x1;
			FIndex face0, face1;
			float distance0, distance1;
		};
		std::vector<Span> spans;
		const auto ToFace = [&](FIndex iF, const Vertex& x) { return std::sqrt(ToFaceSq(iF, x)); };
		const auto EdgeMeasured = [&](uint32_t ra, uint32_t rb) {
			const float toleranceSq = std::min(refTolerance[ra], refTolerance[rb]);
			if (!(toleranceSq > 0))
				return false;
			const float tolerance = std::sqrt(toleranceSq), within = Within(toleranceSq);
			const float spent = refSpent.empty() ? 0.f : std::max(refSpent[ra], refSpent[rb]);
			const auto Hold = [&](FIndex iF, float distance) {
				AddThrough(faceSlot[iF], ra, rb);
				faceError[faceSlot[iF]] = std::max(faceError[faceSlot[iF]], distance + spent);
				least[faceSlot[iF]] = std::min(least[faceSlot[iF]], toleranceSq);
				ratio = std::max(ratio, distance * distance / toleranceSq);
			};
			const TriangleBVH::NearestNeighbor at0 = Tree().NearestPoint(reference.vertices[ra], within), at1 = Tree().NearestPoint(reference.vertices[rb], within);
			if (!at0.IsValid() || !at1.IsValid())
				return false;
			spans.clear();
			spans.push_back({reference.vertices[ra], reference.vertices[rb], at0.idxFace, at1.idxFace, ToFace(at0.idxFace, reference.vertices[ra]), ToFace(at1.idxFace, reference.vertices[rb])});
			unsigned cuts = 0;
			while (!spans.empty()) {
				const Span span = spans.back();
				spans.pop_back();
				if (!(span.distance0 <= tolerance) || !(span.distance1 <= tolerance))
					return false;
				if (span.face0 == span.face1) {
					Hold(span.face0, std::max(span.distance0, span.distance1));
					continue;
				}
				const float across0 = ToFace(span.face0, span.x1);
				if (across0 <= tolerance) {
					Hold(span.face0, std::max(span.distance0, across0));
					continue;
				}
				const float across1 = ToFace(span.face1, span.x0);
				if (across1 <= tolerance) {
					Hold(span.face1, std::max(span.distance1, across1));
					continue;
				}
				const float length = (span.x1 - span.x0).norm();
				const float reachable = (span.distance0 + span.distance1 + length) / 2;
				if (reachable <= tolerance) {
					Hold(span.face0, reachable);
					Hold(span.face1, reachable);
					continue;
				}
				if (++cuts > kMostCuts)
					return false;
				const Vertex middle = (span.x0 + span.x1) / Type(2);
				const TriangleBVH::NearestNeighbor at = Tree().NearestPoint(middle, within, span.face0);
				if (!at.IsValid())
					return false;
				const float distance = ToFace(at.idxFace, middle);
				spans.push_back({span.x0, middle, span.face0, at.idxFace, span.distance0, distance});
				spans.push_back({middle, span.x1, at.idxFace, span.face1, distance, span.distance1});
			}
			return true;
		};
		// Where a walk takes a reference edge over an edge of the part, the
		// point of that edge there is as close to the two triangles of the
		// reference edge: kept for the other direction, below.
		struct Passing
		{
			uint32_t edge; // of the part: its even half-edge, which `along` runs with
			Type along;
			float gap;
			uint32_t face[2]; // of the reference; NO_ID: none on that side
		};
		std::vector<Passing> passings;
		std::vector<Crossed> steps;
		crossed = &steps;
		Cut none;
		for (uint32_t iR = 0; iR < reference.faces.size(); ++iR)
			for (int c = 0; c < 3; ++c) {
				const Face& corners = reference.faces[iR];
				uint32_t ra = corners[c], rb = corners[(c + 1) % 3];
				// the face on the other side: the one with the same edge reversed
				uint32_t opposite = math::NO_ID;
				const auto Opposite = [&]() {
					for (uint32_t at = refStart[corners[c]]; at < refStart[corners[c] + 1] && opposite == math::NO_ID; ++at) {
						const Face& other = reference.faces[refAt[at]];
						const uint32_t head = corners[c], tail = corners[(c + 1) % 3];
						if ((other[0] == tail && other[1] == head) || (other[1] == tail && other[2] == head) || (other[2] == tail && other[0] == head))
							opposite = refAt[at];
					}
				};
				if (ra > rb) {
					Opposite();
					if (opposite != math::NO_ID)
						continue;
				}
				steps.clear();
				between.clear();
				if (holder[ra] == kOutside || holder[rb] == kOutside)
					continue;
				// from a face that holds an end
				if (holder[ra] & kPresent)
					std::swap(ra, rb);
				bool covered = false;
				Cover start;
				if (holder[ra] & kPresent) {
					// both ends are vertices: an edge of the part, or followed
					// from a face at one of them
					const VIndex va = holder[ra] & ~kPresent, vb = holder[rb] & ~kPresent;
					for (const FIndex iF : halfMesh.VAdjacentFaces(va)) {
						const Face face = halfMesh.F(iF);
						covered = covered || face[0] == vb || face[1] == vb || face[2] == vb;
					}
					if (!covered)
						for (const FIndex iF : halfMesh.VAdjacentFaces(va)) {
							if (CoverOfFace(iF, start) && EdgeWalk(ra, rb, none, start)) {
								covered = true;
								break;
							}
						}
				} else if (holder[rb] & kPresent) {
					covered = CoverOfFace(slotFace[holder[ra]], start) && (HasCorner(start, holder[rb] & ~kPresent) || EdgeWalk(ra, rb, none, start));
				} else {
					covered = holder[ra] == holder[rb] || (CoverOfFace(slotFace[holder[ra]], start) && EdgeWalk(ra, rb, none, start)) || (CoverOfFace(slotFace[holder[rb]], start) && EdgeWalk(rb, ra, none, start));
				}
				ApplyBeyond();
				if (!steps.empty()) {
					Opposite();
					for (const Crossed& step : steps)
						passings.push_back({step.edge >> 1, step.edge & 1 ? Type(1) - step.along : step.along, step.gap, {iR, opposite}});
				}
				if (covered)
					for (const uint32_t slot : between)
						AddThrough(slot, ra, rb);
				if (!covered) {
					covered = EdgeMeasured(ra, rb);
				}
				if (!covered) {
					Blame(ra);
					Blame(rb);
				}
			}
		crossed = nullptr;
		std::sort(passings.begin(), passings.end(), [](const Passing& a, const Passing& b) { return a.edge != b.edge ? a.edge < b.edge : a.along < b.along; });
		// Output to input, the edges: each once. One that runs along a reference
		// edge lies on the reference. Any other, from one end to the other
		// through the points where reference edges were taken over it: two
		// stops with a reference triangle in common have the edge between them
		// as close to it as they are, and a piece between two that have none is
		// measured against the reference.
		const auto OnCorner = [&](const Stop& stop, uint32_t r) {
			for (unsigned i = 0; i < stop.count; ++i) {
				const Face& corners = reference.faces[stop.hit[i].face];
				if (corners[0] == r || corners[1] == r || corners[2] == r) {
					Record(stop.hit[i].distance, stop.hit[i].face, stop.hit[i].toleranceSq);
					return true;
				}
			}
			return false;
		};
		for (FIndex iF = 0; iF < numFaces; ++iF)
			for (int c = 0; c < 3; ++c) {
				const HIndex side = halfMesh.FHalfEdgeNth(iF, c);
				const bool open = halfMesh.HeIsBoundary(halfMesh.HeTwin(side));
				if (!open && (side & 1))
					continue;
				const HIndex edge = side & ~HIndex(1);
				const VIndex a = halfMesh.HeVertex(edge), b = halfMesh.HeVertex(edge ^ 1);
				if (vertexOut[a] || vertexOut[b])
					continue;
				sampled = 0;
				leastSeen = std::numeric_limits<float>::max();
				bool along = false;
				if (refIndex[a] != math::NO_ID && refIndex[b] != math::NO_ID)
					for (uint32_t at = refStart[refIndex[a]]; at < refStart[refIndex[a] + 1] && !along; ++at) {
						const Face& other = reference.faces[refAt[at]];
						if (other[0] == refIndex[b] || other[1] == refIndex[b] || other[2] == refIndex[b]) {
							along = true;
							leastSeen = std::min({refTolerance[other[0]], refTolerance[other[1]], refTolerance[other[2]]});
						}
					}
				if (!along) {
					const Vertex& xa = vertices[a];
					const Vertex& xb = vertices[b];
					Stop last;
					last.along = 0;
					last.count = 0;
					last.Add(hits[a]);
					bool within = true, atStart = true;
					const auto Reach = [&](const Stop& stop, bool atEnd) {
						for (unsigned i = 0; i < stop.count; ++i)
							for (unsigned j = 0; j < last.count; ++j)
								if (stop.hit[i].face == last.hit[j].face) {
									Record(std::max(stop.hit[i].distance, last.hit[j].distance), stop.hit[i].face, stop.hit[i].toleranceSq);
									return true;
								}
						// an end that sits on a corner of a triangle the other stop
						// is on lies on that triangle
						if (atStart && refIndex[a] != math::NO_ID && OnCorner(stop, refIndex[a]))
							return true;
						if (atEnd && refIndex[b] != math::NO_ID && OnCorner(last, refIndex[b]))
							return true;
						return SegmentWithin(xa + (xb - xa) * last.along, last.hit[0], xa + (xb - xa) * stop.along, stop.hit[0]);
					};
					auto at = std::lower_bound(passings.begin(), passings.end(), uint32_t(edge >> 1), [](const Passing& one, uint32_t key) { return one.edge < key; });
					while (within && at != passings.end() && at->edge == uint32_t(edge >> 1)) {
						Stop stop;
						stop.along = at->along;
						stop.count = 0;
						for (; at != passings.end() && at->edge == uint32_t(edge >> 1) && at->along == stop.along; ++at)
							for (const uint32_t face : at->face) {
								if (face == math::NO_ID)
									continue;
								const Face& corners = reference.faces[face];
								const float toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
								if (at->gap * at->gap <= toleranceSq)
									stop.Add({at->gap, face, toleranceSq});
							}
						if (stop.count == 0)
							continue;
						within = Reach(stop, false);
						last = stop;
						atStart = false;
					}
					if (within) {
						Stop stop;
						stop.along = 1;
						stop.count = 0;
						stop.Add(hits[b]);
						within = Reach(stop, true);
					}
					if (!within) {
						BlameAround(a);
						BlameAround(b);
						continue;
					}
				}
				for (const FIndex beside : {iF, open ? iF : halfMesh.HeFace(halfMesh.HeTwin(side))}) {
					faceError[faceSlot[beside]] = std::max(faceError[faceSlot[beside]], sampled);
					least[faceSlot[beside]] = std::min(least[faceSlot[beside]], leastSeen);
				}
			}
		// A turned face at an open edge that the reference ends under, whole: as
		// in Check(), with the faces across its edges for those around it. With
		// `wholeFaces`, every face.
		const auto Open = [&](VIndex v) { return halfMesh.VIsBoundary(v) && (part.frozen.empty() || !part.frozen[v]); };
		for (FIndex iF = 0; iF < numFaces; ++iF) {
			const Face face = halfMesh.F(iF);
			const uint32_t slot = faceSlot[iF];
			if (vertexOut[face[0]] || vertexOut[face[1]] || vertexOut[face[2]])
				continue;
			for (int c = 0; c < 3; ++c) {
				faceError[slot] = std::max(faceError[slot], vertexError[face[c]]);
				least[slot] = std::min(least[slot], hits[face[c]].toleranceSq);
			}
			if (!part.wholeFaces && !Open(face[0]) && !Open(face[1]) && !Open(face[2]))
				continue;
			const Vertex normal = (vertices[face[1]] - vertices[face[0]]).cross(vertices[face[2]] - vertices[face[0]]);
			const Type length = normal.norm();
			const Vertex unit = length > 0 ? Vertex(normal / length) : Vertex(Vertex::Zero());
			bool turned = false;
			pieces.clear();
			pieces.emplace_back();
			for (int c = 0; c < 3; ++c) {
				pieces[0].x[c] = vertices[face[c]];
				pieces[0].hit[c] = hits[face[c]];
				const Face& corners = reference.faces[hits[face[c]].face];
				const Vertex across = (reference.vertices[corners[1]] - reference.vertices[corners[0]]).cross(reference.vertices[corners[2]] - reference.vertices[corners[0]]);
				turned = turned || !(std::abs(across.dot(unit)) >= kCosTurned * across.norm());
			}
			if (part.wholeFaces) {
				seeds.clear();
				for (uint32_t r = ownedHead[slot]; r != math::NO_ID; r = ownedNext[r])
					seeds.push_back(r);
				sampled = 0;
				leastSeen = std::numeric_limits<float>::max();
				float whole;
				if (!WholeWithin(faceError[slot], least[slot], faceError[slot], whole)) {
					BlameFace(iF);
					for (int c = 0; c < 3; ++c)
						BlameAround(face[c]);
					continue;
				}
				faceError[slot] = std::max(faceError[slot], whole);
				least[slot] = std::min(least[slot], leastSeen);
				continue;
			}
			if (!turned)
				continue;
			bool ends = false;
			for (uint32_t r = ownedHead[slot]; r != math::NO_ID && !ends; r = ownedNext[r])
				ends = OnOpenEdge(r);
			for (uint32_t t = throughHead[slot]; t != math::NO_ID && !ends; t = throughPool[t].next)
				ends = OnOpenEdge(throughPool[t].ra) && OnOpenEdge(throughPool[t].rb);
			for (const HIndex side : halfMesh.FAdjacentHalfedges(iF)) {
				if (ends || halfMesh.HeIsBoundary(halfMesh.HeTwin(side)))
					continue;
				for (uint32_t r = ownedHead[faceSlot[halfMesh.HeFace(halfMesh.HeTwin(side))]]; r != math::NO_ID && !ends; r = ownedNext[r])
					ends = Over(pieces[0].x, unit, reference.vertices[r]) && OnOpenEdge(r);
			}
			sampled = 0;
			leastSeen = std::numeric_limits<float>::max();
			bool within = true;
			if (!ends) {
				const Vertex center = (pieces[0].x[0] + pieces[0].x[1] + pieces[0].x[2]) / Type(3);
				Hit hitCenter;
				within = Query(center, pieces[0].hit[0].face, hitCenter);
				ends = within && !GoesOnUnder(center, hitCenter.face);
			}
#ifdef HALFMESH_TEST_HOOKS
			++part.numTurned;
			part.numWhole += ends;
#endif
			if (!within || (ends && !PiecesWithin())) {
				BlameFace(iF);
				for (int c = 0; c < 3; ++c)
					BlameAround(face[c]);
				continue;
			}
			faceError[slot] = std::max(faceError[slot], sampled);
			least[slot] = std::min(least[slot], leastSeen);
		}
		part.maxRatio = std::max(part.maxRatio, ratio);
		// and the reference vertices next to those named: what is wrong at a
		// place is wrong with the faces around it
		for (size_t i = 0, count = offending.size(); i < count; ++i)
			for (uint32_t at = refStart[offending[i]]; at < refStart[offending[i] + 1]; ++at)
				for (int c = 0; c < 3; ++c)
					Blame(reference.faces[refAt[at]][c]);
		return offending.empty();
	}

	// A part that comes with its lists and no record of the reference edges
	// that pass over its faces, DecimatorPart::unrecorded: each edge with an
	// end the part holds is followed once, as Adopt() follows it, and goes on
	// record at the faces it passes over. Nothing is refused here: an edge
	// that is not followed to its end is followed again by the collapse that
	// takes an end of it, which is then refused.
	void RecordEdges()
	{
		++checkId;
		fan.clear();
		beyond.clear();
		recording = true;
		Cut none;
		for (uint32_t iR = 0; iR < reference.faces.size(); ++iR)
			for (int c = 0; c < 3; ++c) {
				const Face& corners = reference.faces[iR];
				uint32_t ra = corners[c], rb = corners[(c + 1) % 3];
				if (holder[ra] == kOutside && holder[rb] == kOutside)
					continue;
				if (holder[ra] == holder[rb] && !(holder[ra] & kPresent))
					continue;
				// each edge once: from its lower end, or as the only side on it
				if (ra > rb) {
					bool opposite = false;
					for (uint32_t at = refStart[ra]; at < refStart[ra + 1] && !opposite; ++at) {
						const Face& other = reference.faces[refAt[at]];
						opposite = (other[0] == rb && other[1] == ra) || (other[1] == rb && other[2] == ra) || (other[2] == rb && other[0] == ra);
					}
					if (opposite)
						continue;
				}
				// from an end the part holds, a face before a vertex
				if (holder[ra] == kOutside || ((holder[ra] & kPresent) && !(holder[rb] & kPresent)))
					std::swap(ra, rb);
				between.clear();
				exited = kNoExit;
				bool covered = false;
				Cover start;
				if (holder[ra] & kPresent) {
					// from a vertex: an edge of the part passes over no face, and
					// one that leaves at the frozen outline lies in faces that
					// are not the part's
					const VIndex va = holder[ra] & ~kPresent;
					bool along = holder[rb] == kOutside && !part.frozen.empty() && part.frozen[va];
					if (holder[rb] != kOutside)
						for (const FIndex iF : halfMesh.VAdjacentFaces(va)) {
							const Face face = halfMesh.F(iF);
							const VIndex vb = holder[rb] & ~kPresent;
							along = along || face[0] == vb || face[1] == vb || face[2] == vb;
						}
					if (along)
						continue;
					for (const FIndex iF : halfMesh.VAdjacentFaces(va)) {
						between.clear();
						exited = kNoExit;
						if (CoverOfFace(iF, start) && EdgeWalk(ra, rb, none, start)) {
							covered = true;
							break;
						}
					}
				} else if (holder[rb] == kOutside || (holder[rb] & kPresent)) {
					covered = CoverOfFace(slotFace[holder[ra]], start) && ((holder[rb] != kOutside && HasCorner(start, holder[rb] & ~kPresent)) || EdgeWalk(ra, rb, none, start));
				} else {
					covered = CoverOfFace(slotFace[holder[ra]], start) && EdgeWalk(ra, rb, none, start);
					if (!covered) {
						between.clear();
						std::swap(ra, rb);
						covered = CoverOfFace(slotFace[holder[ra]], start) && EdgeWalk(ra, rb, none, start);
					}
				}
				for (const Beyond& one : beyond) {
					faceError[one.slot] = std::max(faceError[one.slot], one.error);
					least[one.slot] = std::min(least[one.slot], one.toleranceSq);
				}
				beyond.clear();
				if (!covered)
					continue;
				for (const uint32_t slot : between)
					AddThrough(slot, ra, rb);
				if (exited != kNoExit)
					exits.emplace(PairKey(ra, rb), exited);
			}
		recording = false;
#ifdef HALFMESH_TEST_HOOKS
		part.numExits = exits.size();
#endif
	}

	// The rows follow the structure: `removed` left and the last vertex took its
	// index, the survivor is `vertexMoved`, and the last faces took the indices
	// of those that went.
	void Renumber(VIndex removed, VIndex vertexMoved, const HalfMesh::RemovedData& removedData)
	{
		SwapPop(refIndex, removed);
		SwapPop(hint, removed);
		SwapPop(near, removed);
		refIndex[vertexMoved] = survivorRef;
		hint[vertexMoved] = survivorHint;
		near[vertexMoved] = survivorNear;
		if (removed < refIndex.size() && refIndex[removed] != math::NO_ID)
			holder[refIndex[removed]] = kPresent | removed;
		if (survivorRef != math::NO_ID)
			holder[survivorRef] = kPresent | vertexMoved;
		for (uint8_t i = 0; i < removedData.numFaces; ++i)
			if (removedData.faces[i] < faceSlot.size())
				slotFace[faceSlot[removedData.faces[i]]] = removedData.faces[i];
	}

	// the per-face rows in the order of the faces that are left
	void Finish()
	{
		const size_t numFaces = faceSlot.size();
		std::vector<uint32_t> heads(numFaces), ids(numFaces), throughs(numFaces);
		std::vector<float> errors(numFaces);
		for (size_t f = 0; f < numFaces; ++f) {
			heads[f] = ownedHead[faceSlot[f]];
			errors[f] = faceError[faceSlot[f]];
			ids[f] = part.faceId[faceSlot[f]];
			throughs[f] = throughHead[faceSlot[f]];
		}
		ownedHead = std::move(heads);
		faceError = std::move(errors);
		part.faceId = std::move(ids);
		throughHead = std::move(throughs);
	}

#ifdef HALFMESH_TEST_HOOKS
	bool TriangleWithinForTest(const Vertex corners[3])
	{
		sampled = ratio = 0;
		pieces.clear();
		pieces.emplace_back();
		for (int c = 0; c < 3; ++c) {
			pieces[0].x[c] = corners[c];
			if (!Query(corners[c], math::NO_ID, pieces[0].hit[c]))
				return false;
		}
		return PiecesWithin();
	}
#endif

	private:
	// a reference vertex no face of this part stands for
	static constexpr uint32_t kOutside = math::NO_ID;
	// Adopt(), while it gives the reference vertices out: one that found no face
	static constexpr uint32_t kUnheld = math::NO_ID - 1;
	// in `holder`: a vertex of the part sits on the reference vertex, by its index
	static constexpr uint32_t kPresent = 0x80000000u;
	struct FanFace
	{
		uint32_t slot;
		FIndex face;
		bool kept; // false: a face of the edge, which the collapse removes
		VIndex ids[3]; // NO_ID at the corner that moves
		VIndex name[3]; // the vertex at each corner after the collapse
		uint32_t spoke[3]; // the new edge that ends at the corner, by its place in `neighbors`
		Vertex corner[3]; // after the collapse
		float error;
		// its plane and a sphere around it, after the collapse
		Vertex normal, center;
		Type radius;
	};
	struct Point
	{
		uint32_t ref; // a reference vertex
		uint32_t owner; // index into the fan
	};
	// the nearest point of the reference to a point of the output
	struct Hit
	{
		float distance;
		uint32_t face;
		float toleranceSq; // the smallest of the face's vertices
	};
	// A point of a new edge, by its share of the way from the survivor, next to
	// which a side of a reference triangle was cut: the triangle and how close.
	struct Crossing
	{
		uint32_t spoke, next;
		Type along;
		Hit hit;
	};
	// a point of a new edge with the reference known there, on a few faces
	struct Stop
	{
		Type along;
		unsigned count;
		Hit hit[kMostFaces];
		void Add(const Hit& one)
		{
			for (unsigned i = 0; i < count; ++i)
				if (hit[i].face == one.face)
					return;
			if (count < kMostFaces)
				hit[count++] = one;
		}
	};
	// What is known of a reference edge for the candidate: whether it is
	// covered, and when one point of it was found within the tolerance of a
	// new edge, that edge, how far along it from the survivor, and how close.
	struct Cut
	{
		uint32_t check{0};
		uint64_t key;
		bool covered;
		uint8_t count;
		uint32_t spoke[kMostCrossings];
		Type along[kMostCrossings];
		float gap[kMostCrossings];
		float atSurvivor; // how close the edge passes the survivor when a cut is there, else below zero
		void Cross(uint32_t onSpoke, Type at, float by)
		{
			if (count < kMostCrossings) {
				spoke[count] = onSpoke;
				along[count] = at;
				gap[count++] = by;
			}
		}
	};
	// A face a reference vertex is measured against: one of the new fan, or one
	// the collapse leaves as it is.
	struct Cover
	{
		uint32_t fanIndex; // NO_ID: not of the fan
		uint32_t slot;
		FIndex face;
		VIndex name[3];
		uint32_t spoke[3];
		Vertex corner[3];
	};
	// a face next to another, and the half-edge of it along the edge they share
	struct Side
	{
		FIndex face;
		uint32_t slot;
		HIndex twin;
	};
	static float DistanceSq(const FanFace& face, const Vertex& q)
	{
		return math::DistanceBetweenTriangleAndPointSquared<Type>(face.corner[0], face.corner[1], face.corner[2], q, nullptr);
	}
	static float DistanceSq(const Cover& cover, const Vertex& q)
	{
		return math::DistanceBetweenTriangleAndPointSquared<Type>(cover.corner[0], cover.corner[1], cover.corner[2], q, nullptr);
	}
	static Type NoNearerSq(const FanFace& face, const Vertex& q)
	{
		const Vertex offset = q - face.center;
		const Type least = std::max(std::abs(offset.dot(face.normal)), offset.norm() - face.radius);
		return least > 0 ? least * least * Type(0.999) : Type(0);
	}
	Cover CoverOfFan(uint32_t index) const
	{
		const FanFace& entry = fan[index];
		Cover cover;
		cover.fanIndex = index;
		cover.slot = entry.slot;
		cover.face = entry.face;
		for (int c = 0; c < 3; ++c) {
			cover.name[c] = entry.name[c];
			cover.spoke[c] = entry.spoke[c];
			cover.corner[c] = entry.corner[c];
		}
		return cover;
	}
	// a face of the part by its index; false for one the collapse removes
	bool CoverOfFace(FIndex iF, Cover& cover) const
	{
		const uint32_t slot = faceSlot[iF];
		if (slotStamp[slot] == checkId) {
			if (!fan[slotFan[slot]].kept)
				return false;
			cover = CoverOfFan(slotFan[slot]);
			return true;
		}
		const Face face = halfMesh.F(iF);
		cover.fanIndex = math::NO_ID;
		cover.slot = slot;
		cover.face = iF;
		for (int c = 0; c < 3; ++c) {
			cover.name[c] = face[c];
			cover.spoke[c] = math::NO_ID;
			cover.corner[c] = part.vertices[face[c]];
		}
		return true;
	}
	static bool HasCorner(const Cover& cover, VIndex name) { return cover.name[0] == name || cover.name[1] == name || cover.name[2] == name; }
	// the same for the face beyond a side
	bool CornerAt(const Side& side, VIndex name) const
	{
		if (slotStamp[side.slot] == checkId) {
			const FanFace& entry = fan[slotFan[side.slot]];
			return entry.name[0] == name || entry.name[1] == name || entry.name[2] == name;
		}
		const Face face = halfMesh.F(side.face);
		return face[0] == name || face[1] == name || face[2] == name;
	}
	// records what a face of the fan was measured to stand for
	void RecordIn(const Cover& cover, float distance, float spent, float toleranceSq)
	{
		if (cover.fanIndex != math::NO_ID)
			fan[cover.fanIndex].error = std::max(fan[cover.fanIndex].error, distance + spent);
		else if (distance + spent > faceError[cover.slot] || toleranceSq < least[cover.slot])
			beyond.push_back({cover.slot, distance + spent, toleranceSq});
		if (toleranceSq > 0)
			ratio = std::max(ratio, distance * distance / toleranceSq);
	}
	// Whether the reference edge between two vertices, at least one of which
	// changed hands, lies within the tolerance of the faces after the collapse:
	// null when not. An end keeps its own tolerance; a point inside the edge
	// takes the smaller of the two, which is no more than what lies between
	// them. Asked once per candidate and edge.
	const Cut* EdgeCovered(uint32_t ra, uint32_t rb)
	{
		const uint64_t key = ra < rb ? (uint64_t(ra) << 32) | rb : (uint64_t(rb) << 32) | ra;
		size_t place = (key * 0x9E3779B97F4A7C15ull) >> (64 - kCutBits);
		Cut* cut = nullptr;
		for (unsigned probe = 0; probe < 8; ++probe, place = (place + 1) & ((size_t(1) << kCutBits) - 1)) {
			if (cuts[place].check != checkId) {
				cut = &cuts[place];
				break;
			}
			if (cuts[place].key == key)
				return cuts[place].covered ? &cuts[place] : nullptr;
		}
		if (!cut)
			cut = &spare;
		cut->check = checkId;
		cut->key = key;
		cut->count = 0;
		cut->atSurvivor = -1;
		leastSeen = std::min({leastSeen, refTolerance[ra], refTolerance[rb]});
		between.clear();
		cut->covered = stamp[ra] == checkId || stamp[rb] == checkId ? EdgeWithin(ra, rb, *cut) : ThroughWithin(ra, rb, *cut);
		if (cut->covered)
			for (const uint32_t slot : between)
				passes.push_back({slot, ra, rb});
		return cut->covered ? cut : nullptr;
	}
	// the same for an edge neither end of which changed hands, that passes
	// over a face that changes
	bool ThroughCovered(uint32_t ra, uint32_t rb) { return EdgeCovered(ra, rb) != nullptr; }
	bool ThroughWithin(uint32_t ra, uint32_t rb, Cut& cut)
	{
		// from the end the piece holds
		if (holder[ra] == kOutside)
			std::swap(ra, rb);
		if (holder[ra] == kOutside)
			return false;
		Cover start;
		if (!(holder[ra] & kPresent))
			return CoverOfFace(slotFace[holder[ra]], start) && EdgeWalk(ra, rb, cut, start);
		// a vertex sits on it: from a face at the vertex, after the collapse
		const VIndex at = holder[ra] & ~kPresent;
		for (const FIndex iF : halfMesh.VAdjacentFaces(at))
			if (CoverOfFace(iF, start) && EdgeWalk(ra, rb, cut, start))
				return true;
		if (at == survivorId)
			for (uint32_t i = 0; i < fan.size(); ++i)
				if (fan[i].kept && EdgeWalk(ra, rb, cut, CoverOfFan(i)))
					return true;
		return false;
	}
	void DropThrough(uint32_t slot)
	{
		for (uint32_t t = throughHead[slot]; t != math::NO_ID;) {
			const uint32_t next = throughPool[t].next;
			throughPool[t].next = throughFree;
			throughFree = t;
			t = next;
		}
		throughHead[slot] = math::NO_ID;
	}
	void AddThrough(uint32_t slot, uint32_t ra, uint32_t rb)
	{
		if (ra > rb)
			std::swap(ra, rb);
		for (uint32_t t = throughHead[slot]; t != math::NO_ID; t = throughPool[t].next)
			if (throughPool[t].ra == ra && throughPool[t].rb == rb)
				return;
		uint32_t t = throughFree;
		if (t != math::NO_ID) {
			throughFree = throughPool[t].next;
		} else {
			t = static_cast<uint32_t>(throughPool.size());
			throughPool.emplace_back();
		}
		throughPool[t] = {ra, rb, throughHead[slot]};
		throughHead[slot] = t;
#ifdef HALFMESH_TEST_HOOKS
		++part.numThrough;
#endif
	}
	// The face on the other side of the edge that leaves corner `c` of a face,
	// after the collapse; false at an open edge.
	bool Beside(const Cover& from, int c, Side& to) const
	{
		to.twin = halfMesh.HeTwin(halfMesh.FHalfEdgeNth(from.face, c));
		if (halfMesh.HeIsBoundary(to.twin))
			return false;
		to.face = halfMesh.HeFace(to.twin);
		to.slot = faceSlot[to.face];
		if (slotStamp[to.slot] != checkId || fan[slotFan[to.slot]].kept)
			return true;
		// a face of the edge closes: on through its other side
		const HIndex next = halfMesh.HeNext(to.twin);
		const VIndex tail = halfMesh.HeVertex(next), head = halfMesh.HeHeadVertex(next);
		const bool closing = (tail == ends[0] || tail == ends[1]) && (head == ends[0] || head == ends[1]);
		to.twin = halfMesh.HeTwin(closing ? halfMesh.HeNext(next) : next);
		if (halfMesh.HeIsBoundary(to.twin))
			return false;
		to.face = halfMesh.HeFace(to.twin);
		to.slot = faceSlot[to.face];
		return slotStamp[to.slot] != checkId || fan[slotFan[to.slot]].kept;
	}
	// the corner of a face at which the half-edge leaves
	int CornerOf(const Side& side) const
	{
		const HIndex start = halfMesh.FHalfedge(side.face);
		return start == side.twin ? 0 : halfMesh.HeNext(start) == side.twin ? 1
		                                                                    : 2;
	}
	// The reference edge from a vertex a face of the fan holds, followed over
	// the faces after the collapse to the face that holds its other end, or to
	// the vertex that sits on it. Where it leaves a face, the point of what is
	// left of it nearest the edge it leaves by has to be within the tolerance
	// of that edge, and so of the faces on both sides: each face then holds
	// its part, the distance to it being convex. False when the edge is not
	// followed to its end this way, which says nothing about it.
	// The faces in between are listed in `between`: each holds a piece of the
	// edge and no end of it, which goes on record for a later collapse that
	// changes the face.
	// Its helpers are small, and each step calls several: all inlined.
#ifdef __GNUC__
	[[gnu::flatten]]
#endif
	bool EdgeWalk(uint32_t ra, uint32_t rb, Cut& cut, const Cover& start)
	{
		between.clear();
		uint32_t targetSlot = math::NO_ID;
		VIndex targetVertex = math::NO_ID;
		// the far end is held beyond the outline of the piece
		const bool leaves = stamp[rb] != checkId && holder[rb] == kOutside;
		if (stamp[rb] == checkId)
			targetSlot = fan[tentative[rb]].slot;
		else if (leaves)
			;
		else if (holder[rb] & kPresent)
			targetVertex = holder[rb] & ~kPresent;
		else
			targetSlot = holder[rb];
		const Vertex& xb = reference.vertices[rb];
		const float toleranceSq = std::min(refTolerance[ra], refTolerance[rb]);
		const float spent = refSpent.empty() ? 0.f : std::max(refSpent[ra], refSpent[rb]);
		Vertex x = reference.vertices[ra];
		Cover current = start, target;
		if (!leaves && targetVertex == math::NO_ID && !CoverOfFace(slotFace[targetSlot], target))
			return false;
		const auto Frozen = [this](VIndex name) { return name < part.frozen.size() && part.frozen[name]; };
		const Handover handover = !leaves ? Handover{} : part.handsOver ? HandoverOf(ra, rb)
		                                                                : ExitOf(ra, rb);
		int entry = -1;
		for (unsigned step = 0; step < kMostSteps; ++step) {
			if (leaves) {
				// a face that holds the far end too holds what is left
				const float distanceSq = DistanceSq(current, xb);
				if (distanceSq <= refTolerance[rb]) {
					RecordIn(current, std::sqrt(distanceSq), spent, refTolerance[rb]);
					// (it holds the end without the end being its own)
					if (entry >= 0)
						between.push_back(current.slot);
					return true;
				}
				// at the point where the edge is handed over: the face holds it
				// up to there, or the faces before it did
				if (handover.pointed) {
					const float gapSq = DistanceSq(current, handover.point);
					if (gapSq <= toleranceSq) {
						RecordIn(current, std::sqrt(gapSq), spent, toleranceSq);
						if (entry >= 0)
							between.push_back(current.slot);
						return true;
					}
					if ((handover.point - x).dot(xb - x) <= 0)
						return true;
				}
			} else if (targetVertex != math::NO_ID ? HasCorner(current, targetVertex) : current.slot == targetSlot) {
				return true;
			}
			Side next{};
			int chosen = -1, score = -1;
			float gapSq = 0;
			Type where = 0, along = 0;
			const auto Nearest = [&](int c, Type& s, Type& u) {
				const Vertex& e0 = current.corner[c];
				const Vertex& e1 = current.corner[(c + 1) % 3];
				ClosestOnSegments(x, xb, e0, e1, s, u);
				return ((x + (xb - x) * s) - (e0 + (e1 - e0) * u)).squaredNorm();
			};
			// A side towards the face looked for comes before any other, as ranked
			// below: where there is one and it is near enough, the others need no
			// measuring.
			if (targetSlot != math::NO_ID) {
				int towards = -1;
				unsigned count = 0;
				for (int c = 0; c < 3; ++c) {
					Side side{};
					if (c != entry && Beside(current, c, side) && side.slot == targetSlot) {
						++count;
						towards = c;
						next = side;
					}
				}
				if (count == 1) {
					gapSq = Nearest(towards, where, along);
					if (gapSq <= toleranceSq)
						chosen = towards;
				}
			}
			for (int c = 0; c < 3 && (chosen < 0 || score >= 0); ++c) {
				if (c == entry)
					continue;
				Type s, u;
				const float distanceSq = Nearest(c, s, u);
				if (!(distanceSq <= toleranceSq))
					continue;
				Side tried;
				if (!Beside(current, c, tried)) {
					// Out through the frozen outline, at an edge where the edge
					// may be handed over: the face beyond holds what is left
					// of it from a point this close to that side on.
					if (leaves && Frozen(current.name[c]) && Frozen(current.name[(c + 1) % 3]) && HandsOverAt(handover, current.name[c], current.name[(c + 1) % 3], std::sqrt(distanceSq) + spent)) {
						RecordIn(current, std::sqrt(distanceSq), spent, toleranceSq);
						if (entry >= 0)
							between.push_back(current.slot);
						return true;
					}
					continue;
				}
				// towards the face looked for, then where the edge runs over
				// the side and not past an end of it
				const bool there = !leaves && (targetVertex != math::NO_ID ? CornerAt(tried, targetVertex) : tried.slot == targetSlot);
				const int rank = (there ? 4 : 0) + (u > 0 && u < 1 && s > 0 ? 2 : 0);
				if (rank > score || (rank == score && distanceSq < gapSq)) {
					score = rank;
					chosen = c;
					gapSq = distanceSq;
					where = s;
					along = u;
					next = tried;
				}
			}
			if (chosen < 0)
				return false;
			// a face entered by one side and left by another holds the piece
			// between the two
			if (entry >= 0)
				between.push_back(current.slot);
			const float gap = std::sqrt(gapSq);
			RecordIn(current, gap, spent, toleranceSq);
			const Cover left = current;
			CoverOfFace(next.face, current);
			RecordIn(current, gap, spent, toleranceSq);
			if (crossed)
				crossed->push_back({halfMesh.FHalfEdgeNth(left.face, chosen), along, gap});
			// a new edge: between two faces of the fan, from the survivor
			if (left.fanIndex != math::NO_ID && current.fanIndex != math::NO_ID) {
				const int c1 = (chosen + 1) % 3;
				if (left.name[chosen] == survivorId)
					cut.Cross(left.spoke[c1], along, gap);
				else if (left.name[c1] == survivorId)
					cut.Cross(left.spoke[chosen], 1 - along, gap);
			}
			x += (xb - x) * where;
			entry = CornerOf(next);
			// The cut is within the tolerance of the face it enters. Once it is
			// also within the tolerance of the face at the far end, or of the
			// vertex there, that one holds the rest.
			if (leaves)
				continue;
			if (targetVertex != math::NO_ID) {
				const float restSq = (xb - x).squaredNorm();
				if (restSq <= toleranceSq) {
					// a face at the vertex stands for what is left
					Cover at;
					for (const FIndex iF : halfMesh.VAdjacentFaces(targetVertex))
						if (CoverOfFace(iF, at)) {
							RecordIn(at, std::sqrt(restSq), spent, toleranceSq);
							break;
						}
					return true;
				}
			} else if (current.slot != targetSlot) {
				const float distanceSq = DistanceSq(target, x);
				if (distanceSq <= toleranceSq) {
					RecordIn(target, std::sqrt(distanceSq), spent, toleranceSq);
					return true;
				}
			}
		}
		return false;
	}
	static uint64_t PairKey(uint32_t a, uint32_t b) { return a < b ? (uint64_t(a) << 32) | b : (uint64_t(b) << 32) | a; }
	// Where the reference edge from `ra`, held in the piece, to `rb`, held
	// beyond it, is handed over: at an edge of the outline, no further from it
	// than the face beyond stood for already, at a point of the reference edge
	// itself, or nowhere. See DecimatorPart::outlineEdges.
	// A part with nothing known beyond its outline (DecimatorPart::unrecorded)
	// has the edge of the outline each reference edge left by before the first
	// collapse, `exit`: the outline stays, so the point of the reference edge
	// nearest to it does, and what lies beyond is asked for no more of the
	// edge than at the start.
	struct Handover
	{
		uint32_t edge{math::NO_ID}; // into the outline edges
		float most{0};
		bool pointed{false};
		Vertex point;
		uint64_t exit{kNoExit};
	};
	static constexpr uint64_t kNoExit = ~uint64_t(0);
	Handover ExitOf(uint32_t ra, uint32_t rb) const
	{
		Handover at;
		if (part.unrecorded && !recording) {
			const auto found = exits.find(PairKey(ra, rb));
			if (found != exits.end())
				at.exit = found->second;
		}
		return at;
	}
	bool HandsOverAt(const Handover& handover, VIndex va, VIndex vb, float gap)
	{
		if (!part.handsOver) {
			if (!part.unrecorded)
				return true;
			const uint64_t side = PairKey(part.vertexId[va], part.vertexId[vb]);
			if (recording)
				exited = side;
			return recording || handover.exit == side;
		}
		if (handover.edge == math::NO_ID)
			return false;
		const DecimatorPart::OutlineEdge& edge = part.outlineEdges[handover.edge];
		const uint32_t a = part.vertexId[va], b = part.vertexId[vb];
		return gap <= handover.most && ((a == edge.a && b == edge.b) || (a == edge.b && b == edge.a));
	}
	Handover HandoverOf(uint32_t ra, uint32_t rb) const
	{
		Handover none;
		const uint32_t inside = (*startHolder)[ra], beyond = (*startHolder)[rb];
		if (inside == math::NO_ID || beyond == math::NO_ID || ((inside | beyond) & DecimatorPart::kOnVertex))
			return none;
		const std::vector<Face>& faces = *part.callerFaces;
		const std::vector<float>& errors = *part.callerFaceError;
		const uint64_t key = part.shared ? PairKey(ra, rb) : PairKey(part.refId[ra], part.refId[rb]);
		const auto OnRecord = [&](uint32_t face) {
			if (face == inside || face == beyond)
				return true;
			for (uint32_t t = (*part.callerThroughHead)[face]; t != math::NO_ID; t = (*part.callerThroughPool)[t].next)
				if (PairKey((*part.callerThroughPool)[t].ra, (*part.callerThroughPool)[t].rb) == key)
					return true;
			return false;
		};
		// the edges of the outline with the edge on record on both sides
		uint32_t found[2];
		unsigned count = 0;
		const auto Take = [&](uint32_t edge) {
			if (count < 2 && !(count == 1 && found[0] == edge) && OnRecord(part.outlineEdges[edge].beyond))
				found[count++] = edge;
		};
		for (auto other = std::lower_bound(outlineThrough.begin(), outlineThrough.end(), std::pair<uint64_t, uint32_t>(key, 0)); other != outlineThrough.end() && other->first == key; ++other)
			Take(other->second);
		const Face& holds = faces[inside];
		for (int c = 0; c < 3; ++c) {
			const auto side = outlineAt.find(PairKey(holds[c], holds[(c + 1) % 3]));
			if (side != outlineAt.end() && part.outlineEdges[side->second].inside == inside)
				Take(side->second);
		}
		if (count > 1)
			return none;
		const std::vector<Vertex>& positions = *part.callerVertices;
		const float toleranceSq = std::min(refTolerance[ra], refTolerance[rb]);
		const float spent = refSpent.empty() ? 0.f : std::max(refSpent[ra], refSpent[rb]);
		if (count == 0) {
			// None. The two holders may hold the whole edge between them as they
			// were: each from its end up to some point. Then it is handed over
			// at the point half way between the two, which the piece beyond
			// finds too, the edge taken from its lower end.
			const bool swapped = part.shared ? ra > rb : part.refId[ra] > part.refId[rb];
			const Vertex& x0 = reference.vertices[swapped ? rb : ra];
			const Vertex& x1 = reference.vertices[swapped ? ra : rb];
			const auto Reach = [&](uint32_t face, const Vertex& from, const Vertex& to) {
				const Face& corners = faces[face];
				const float most = errors[face] * kSameGap;
				const auto Within = [&](Type t) {
					const float distanceSq = math::DistanceBetweenTriangleAndPointSquared<Type>(positions[corners[0]], positions[corners[1]], positions[corners[2]], Vertex(from + (to - from) * t), nullptr);
					return (t <= 0 || distanceSq <= toleranceSq) && std::sqrt(distanceSq) + spent <= most;
				};
				if (!Within(0))
					return Type(-1);
				if (Within(1))
					return Type(1);
				Type low = 0, high = 1;
				for (int i = 0; i < kReachSteps; ++i) {
					const Type middle = (low + high) / 2;
					(Within(middle) ? low : high) = middle;
				}
				return low;
			};
			const Type reach0 = Reach(swapped ? beyond : inside, x0, x1);
			const Type reach1 = reach0 < 0 ? Type(-1) : Reach(swapped ? inside : beyond, x1, x0);
			if (reach1 < 0 || reach0 + reach1 < 1)
				return none;
			Handover at;
			at.pointed = true;
			at.point = x0 + (x1 - x0) * ((reach0 + (1 - reach1)) / 2);
			return at;
		}
		// one: the face beyond it holds the edge up to the far end, or up to a
		// point from which the holder of that end does
		const uint32_t next = part.outlineEdges[found[0]].beyond;
		Handover at;
		at.edge = found[0];
		at.most = errors[next] * kSameGap;
		if (next == beyond)
			return at;
		const Vertex& xa = reference.vertices[ra];
		const Vertex& xb = reference.vertices[rb];
		const Face& nearFace = faces[next];
		const Face& farFace = faces[beyond];
		// (a point of the edge this near a side of one face, and that near the other)
		const auto Joins = [&](const Face& one, float mostOne, const Face& other, float mostOther, bool sharedOnly) {
			for (int c = 0; c < 3; ++c) {
				const VIndex a = one[c], b = one[(c + 1) % 3];
				const bool shared = (a == other[0] || a == other[1] || a == other[2]) && (b == other[0] || b == other[1] || b == other[2]);
				if (sharedOnly && !shared)
					continue;
				Type s, u;
				ClosestOnSegments(xa, xb, positions[a], positions[b], s, u);
				const Vertex q = xa + (xb - xa) * s;
				const float gapSq = (q - (positions[a] + (positions[b] - positions[a]) * u)).squaredNorm();
				if (!(gapSq <= toleranceSq) || !(std::sqrt(gapSq) + spent <= mostOne))
					continue;
				if (shared && std::sqrt(gapSq) + spent <= mostOther)
					return true;
				const float distanceSq = math::DistanceBetweenTriangleAndPointSquared<Type>(positions[other[0]], positions[other[1]], positions[other[2]], q, nullptr);
				if (distanceSq <= toleranceSq && std::sqrt(distanceSq) + spent <= mostOther)
					return true;
			}
			return false;
		};
		// Two faces that run in different pieces meet at a side: the piece of the
		// far end then hands the edge over at that side.
		const bool together = (*part.callerFaceChunk)[next] == (*part.callerFaceChunk)[beyond];
		const float mostFar = errors[beyond] * kSameGap;
		if (Joins(nearFace, at.most, farFace, mostFar, !together) || (together && Joins(farFace, mostFar, nearFace, at.most, false)))
			return at;
		return none;
	}
	bool EdgeWithin(uint32_t ra, uint32_t rb, Cut& cut)
	{
		if (stamp[ra] != checkId)
			std::swap(ra, rb);
		const Vertex& xa = reference.vertices[ra];
		const Vertex& xb = reference.vertices[rb];
		const float toleranceSq = std::min(refTolerance[ra], refTolerance[rb]);
		const float spent = refSpent.empty() ? 0.f : std::max(refSpent[ra], refSpent[rb]);
		FanFace& faceA = fan[tentative[ra]];
		const auto Held = [&](FanFace& face, float gapSq) {
			face.error = std::max(face.error, std::sqrt(gapSq) + spent);
			if (toleranceSq > 0)
				ratio = std::max(ratio, gapSq / toleranceSq);
		};
		if (stamp[rb] == checkId) {
			// Two faces of the fan next to each other: the point of the edge
			// nearest the new edge between them, when within the tolerance of
			// it, is within it of both faces, and each face then holds its
			// part, the distance to it being convex.
			FanFace& faceB = fan[tentative[rb]];
			uint32_t spoke = math::NO_ID;
			for (int c = 0; c < 3; ++c)
				if (faceA.spoke[c] != math::NO_ID && (faceA.spoke[c] == faceB.spoke[0] || faceA.spoke[c] == faceB.spoke[1] || faceA.spoke[c] == faceB.spoke[2]))
					spoke = faceA.spoke[c];
			if (spoke != math::NO_ID) {
				const Vertex& end = part.vertices[neighbors[spoke]];
				Type s, u;
				ClosestOnSegments(xa, xb, survivorAt, end, s, u);
				const float gapSq = ((xa + (xb - xa) * s) - (survivorAt + (end - survivorAt) * u)).squaredNorm();
				if (gapSq <= toleranceSq) {
					Held(faceA, gapSq);
					Held(faceB, gapSq);
					cut.Cross(spoke, u, std::sqrt(gapSq));
					return true;
				}
			}
			// every two faces of the fan meet at the survivor: likewise with
			// the point of the edge nearest to it
			const Vertex along = xb - xa;
			const Type lengthSq = along.squaredNorm();
			const Type at = lengthSq > 0 ? std::clamp((survivorAt - xa).dot(along) / lengthSq, Type(0), Type(1)) : Type(0);
			const float gapSq = (xa + along * at - survivorAt).squaredNorm();
			if (gapSq <= toleranceSq) {
				Held(faceA, gapSq);
				Held(faceB, gapSq);
				cut.atSurvivor = std::sqrt(gapSq);
				return true;
			}
		}
		return EdgeWalk(ra, rb, cut, CoverOfFan(tentative[ra]));
	}
	// a distance measured from the output to a reference face
	void Record(float distance, uint32_t face, float toleranceSq)
	{
		const Face& corners = reference.faces[face];
		sampled = std::max(sampled, distance + (refSpent.empty() ? 0.f : std::max({refSpent[corners[0]], refSpent[corners[1]], refSpent[corners[2]]})));
		leastSeen = std::min(leastSeen, toleranceSq);
		if (toleranceSq > 0)
			ratio = std::max(ratio, distance * distance / toleranceSq);
	}
	// the reference at a point, starting at `face`; false beyond the tolerance
	bool Query(const Vertex& at, uint32_t face, Hit& hit)
	{
		const TriangleBVH::NearestNeighbor nearest = bvh->NearestPoint(at, reach, face);
		if (!nearest.IsValid())
			return false;
		const Face& corners = reference.faces[nearest.idxFace];
		hit.distance = nearest.dist;
		hit.face = nearest.idxFace;
		hit.toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
		if (!(hit.distance * hit.distance <= hit.toleranceSq))
			return false;
		Record(hit.distance, hit.face, hit.toleranceSq);
		return true;
	}
	// what is known about a vertex that stays where it is
	bool VertexHit(VIndex v, Hit& hit)
	{
		if (near[v] < 0) {
			if (!Query(part.vertices[v], hint[v], hit))
				return false;
			hint[v] = hit.face;
			near[v] = hit.distance;
			return true;
		}
		const Face& corners = reference.faces[hint[v]];
		hit.distance = near[v];
		hit.face = hint[v];
		hit.toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
		// measured before, and still what the faces around it stand at
		Record(hit.distance, hit.face, hit.toleranceSq);
		return true;
	}
	float ToFaceSq(uint32_t face, const Vertex& at) const
	{
		const Face& corners = reference.faces[face];
		return math::DistanceBetweenTriangleAndPointSquared<Type>(reference.vertices[corners[0]], reference.vertices[corners[1]], reference.vertices[corners[2]], at, nullptr);
	}
	struct Segment
	{
		Vertex x0, x1;
		Hit hit0, hit1;
	};
	// whether the segment, with the reference known at its two ends by a face
	// and a distance no smaller than the one to that face, lies within the
	// tolerance of the reference
	bool SegmentWithin(const Vertex& from, const Hit& hitFrom, const Vertex& to, const Hit& hitTo)
	{
		segments.clear();
		segments.push_back({from, to, hitFrom, hitTo});
		unsigned cuts = 0;
		while (!segments.empty()) {
			const Segment segment = segments.back();
			segments.pop_back();
			const Hit& hit0 = segment.hit0;
			const Hit& hit1 = segment.hit1;
			if (hit0.face == hit1.face) {
				continue;
			}
			const float length = (segment.x1 - segment.x0).norm();
			const float toleranceSq = std::min(hit0.toleranceSq, hit1.toleranceSq);
			const float reachable = (hit0.distance + hit1.distance + length) / 2;
			if (reachable * reachable <= toleranceSq) {
				Record(reachable, hit0.face, toleranceSq);
				Record(reachable, hit1.face, toleranceSq);
				continue;
			}
			// Along the piece the distance to each end's face is convex, so it
			// lies under the line between its two end values; the reference is
			// no further than the nearer face, and the lower of the two lines
			// is highest where they cross.
			const float across0 = std::sqrt(ToFaceSq(hit0.face, segment.x1)), across1 = std::sqrt(ToFaceSq(hit1.face, segment.x0));
			float at;
			const float highest = HighestOfLower(hit0.distance, across0 - hit0.distance, hit1.distance, across1 - hit1.distance, &at);
			if (highest * highest <= toleranceSq) {
				Record(highest, hit0.face, toleranceSq);
				Record(highest, hit1.face, toleranceSq);
				continue;
			}
			// cut where the bound is weakest, away from the ends
			const Vertex middle = segment.x0 + (segment.x1 - segment.x0) * std::clamp(at, 0.25f, 0.75f);
			// Up to the cut the piece is as near the first end's face as its two
			// ends are, and beyond it as near the other's: with the cut within
			// the tolerance of both there is nothing left to ask.
			const float to0 = std::max(hit0.distance, std::sqrt(ToFaceSq(hit0.face, middle))), to1 = std::max(hit1.distance, std::sqrt(ToFaceSq(hit1.face, middle)));
			if (to0 * to0 <= toleranceSq && to1 * to1 <= toleranceSq) {
				Record(to0, hit0.face, toleranceSq);
				Record(to1, hit1.face, toleranceSq);
				continue;
			}
			// a tolerance below the shortest piece is worth cutting down to; no
			// cut proves anything about a tolerance of zero
			if (!(length > (toleranceSq > 0 ? std::min(shortest, std::sqrt(toleranceSq)) : shortest)) || ++cuts > kMostCuts)
				return false;
			Hit hitMiddle;
			if (!Query(middle, hit0.face, hitMiddle))
				return false;
			segments.push_back({segment.x0, middle, hit0, hitMiddle});
			segments.push_back({middle, segment.x1, hitMiddle, hit1});
		}
		return true;
	}
	// whether a reference vertex is on an open edge of the reference: one of
	// its neighbours shares a single face with it
	bool OnOpenEdge(uint32_t r)
	{
		around.clear();
		for (uint32_t at = refStart[r]; at < refStart[r + 1]; ++at)
			for (int c = 0; c < 3; ++c)
				if (reference.faces[refAt[at]][c] != r)
					around.push_back(reference.faces[refAt[at]][c]);
		std::sort(around.begin(), around.end());
		for (size_t i = 0; i < around.size(); ++i)
			if ((i == 0 || around[i - 1] != around[i]) && (i + 1 == around.size() || around[i + 1] != around[i]))
				return true;
		return false;
	}
	// whether the reference goes on under a point that is nearest to this face
	// of it: the point lies over the face, or beyond a side of it neither end
	// of which is on an open edge
	bool GoesOnUnder(const Vertex& q, uint32_t face)
	{
		const Face& corners = reference.faces[face];
		const Vertex normal = (reference.vertices[corners[1]] - reference.vertices[corners[0]]).cross(reference.vertices[corners[2]] - reference.vertices[corners[0]]);
		for (int c = 0; c < 3; ++c) {
			const uint32_t from = corners[c], to = corners[(c + 1) % 3];
			if (!((reference.vertices[to] - reference.vertices[from]).cross(q - reference.vertices[from]).dot(normal) > 0) && (OnOpenEdge(from) || OnOpenEdge(to)))
				return false;
		}
		return true;
	}
	// whether a point lies over a face, along its normal
	static bool Over(const Vertex corner[3], const Vertex& normal, const Vertex& q)
	{
		for (int c = 0; c < 3; ++c)
			if ((corner[(c + 1) % 3] - corner[c]).cross(q - corner[c]).dot(normal) < 0)
				return false;
		return true;
	}
	struct Piece
	{
		Vertex x[3];
		Hit hit[3];
	};
	// whether every piece in `pieces`, a triangle with the reference known at
	// its corners, lies within the tolerance of the reference
	bool PiecesWithin()
	{
		unsigned cuts = 0;
		while (!pieces.empty()) {
			const Piece piece = pieces.back();
			pieces.pop_back();
			const Hit* hit = piece.hit;
			if (hit[0].face == hit[1].face && hit[1].face == hit[2].face)
				continue;
			const float toleranceSq = std::min({hit[0].toleranceSq, hit[1].toleranceSq, hit[2].toleranceSq});
			// the side opposite each corner; no point of a triangle is further
			// from its nearest corner than the radius of the circle through
			// the three, or than half its longest side when that one faces an
			// obtuse corner
			const float sideSq[3] = {(piece.x[2] - piece.x[1]).squaredNorm(), (piece.x[0] - piece.x[2]).squaredNorm(), (piece.x[1] - piece.x[0]).squaredNorm()};
			const int longest = sideSq[0] >= sideSq[1] ? (sideSq[0] >= sideSq[2] ? 0 : 2) : (sideSq[1] >= sideSq[2] ? 1 : 2);
			const float half = std::sqrt(sideSq[longest]) / 2;
			float away = half;
			if (sideSq[longest] < sideSq[(longest + 1) % 3] + sideSq[(longest + 2) % 3]) {
				// in doubles: the product of the three sides leaves the range of a
				// float for a small or a large triangle; never below half the side
				const double areaSq = (piece.x[1] - piece.x[0]).cast<double>().cross((piece.x[2] - piece.x[0]).cast<double>()).squaredNorm() / 4;
				if (areaSq > 0)
					away = std::max(half, static_cast<float>(std::sqrt(double(sideSq[0]) * sideSq[1] * sideSq[2] / (16 * areaSq))));
			}
			const float reachable = std::max({hit[0].distance, hit[1].distance, hit[2].distance}) + away;
			if (reachable * reachable <= toleranceSq) {
				for (int c = 0; c < 3; ++c)
					Record(reachable, hit[c].face, toleranceSq);
				continue;
			}
			float across[3][3];
			for (int c = 0; c < 3; ++c)
				for (int at = 0; at < 3; ++at)
					across[c][at] = at == c ? hit[c].distance : std::sqrt(ToFaceSq(hit[c].face, piece.x[at]));
			const float highest = HighestOfLowest(across);
			if (highest * highest <= toleranceSq) {
				for (int c = 0; c < 3; ++c)
					Record(highest, hit[c].face, toleranceSq);
				continue;
			}
			if (!(sideSq[longest] > kSmallestPiece * kSmallestPiece * toleranceSq) || ++cuts > kMostCuts)
				return false;
			const int from = (longest + 1) % 3, to = (longest + 2) % 3;
			const Vertex middle = (piece.x[from] + piece.x[to]) / Type(2);
			Hit hitMiddle;
			if (!Query(middle, hit[from].face, hitMiddle))
				return false;
			pieces.push_back({{piece.x[longest], piece.x[from], middle}, {hit[longest], hit[from], hitMiddle}});
			pieces.push_back({{piece.x[longest], middle, piece.x[to]}, {hit[longest], hitMiddle, hit[to]}});
		}
		return true;
	}
	// DecimatorPart::wholeFaces. A point of the reference as it lies over a
	// face: how far inside each of the three sides, how far along the first,
	// and how high over the plane.
	struct Laid
	{
		float in[3];
		float along, height;
	};
	struct Frame
	{
		Vertex corner[3], inward[3], along, normal;
		// the face less a strip this wide along its sides is what is looked under
		float margin;
		Laid Lay(const Vertex& q) const
		{
			const Vertex offset = q - corner[0];
			return {{inward[0].dot(offset), inward[1].dot(q - corner[1]), inward[2].dot(offset)}, along.dot(offset), normal.dot(offset)};
		}
		bool Inside(const Laid& q) const { return q.in[0] > margin && q.in[1] > margin && q.in[2] > margin; }
	};
	// The largest height of a reference triangle where it lies over the face,
	// below zero when it does nowhere. The triangle is cut along one side of
	// the face after the other, and what is left after each still holds all
	// that lies over the face: a height no larger than `enough`, squared no
	// larger than `enoughSq`, is returned as soon as one is.
	static float HeightOver(const Frame& frame, const Laid laid[3], float enough, float enoughSq)
	{
		// (each of the three sides cuts off a corner at most)
		Laid from[6], to[6];
		unsigned count = 3;
		std::copy(laid, laid + 3, from);
		float highest = std::max({std::abs(laid[0].height), std::abs(laid[1].height), std::abs(laid[2].height)});
		for (int side = 0; side < 3; ++side) {
			if (laid[0].in[side] >= frame.margin && laid[1].in[side] >= frame.margin && laid[2].in[side] >= frame.margin)
				continue;
			unsigned kept = 0;
			for (unsigned i = 0; i < count; ++i) {
				const Laid& a = from[i];
				const Laid& b = from[(i + 1) % count];
				const float da = a.in[side] - frame.margin, db = b.in[side] - frame.margin;
				if (da >= 0)
					to[kept++] = a;
				if ((da >= 0) != (db >= 0)) {
					const float t = da / (da - db);
					Laid& cut = to[kept++];
					for (int c = 0; c < 3; ++c)
						cut.in[c] = a.in[c] + (b.in[c] - a.in[c]) * t;
					cut.along = 0;
					cut.height = a.height + (b.height - a.height) * t;
				}
			}
			if (kept == 0)
				return -1;
			count = kept;
			highest = 0;
			for (unsigned i = 0; i < count; ++i) {
				from[i] = to[i];
				highest = std::max(highest, std::abs(to[i].height));
			}
			if (highest <= enough && highest * highest <= enoughSq)
				return highest;
		}
		return highest;
	}
	// what of a reference triangle lies over the face: its corners, at most six
	static unsigned CutToFace(const Frame& frame, const Laid laid[3], Laid piece[6])
	{
		Laid to[6];
		unsigned count = 3;
		std::copy(laid, laid + 3, piece);
		for (int side = 0; side < 3 && count > 0; ++side) {
			unsigned kept = 0;
			for (unsigned i = 0; i < count; ++i) {
				const Laid& a = piece[i];
				const Laid& b = piece[(i + 1) % count];
				const float da = a.in[side] - frame.margin, db = b.in[side] - frame.margin;
				if (da >= 0)
					to[kept++] = a;
				if ((da >= 0) != (db >= 0)) {
					const float t = da / (da - db);
					Laid& cut = to[kept++];
					for (int c = 0; c < 3; ++c)
						cut.in[c] = a.in[c] + (b.in[c] - a.in[c]) * t;
					cut.along = a.along + (b.along - a.along) * t;
					cut.height = a.height + (b.height - a.height) * t;
				}
			}
			count = kept;
			std::copy(to, to + count, piece);
		}
		return count;
	}
	// whether a reference edge passes over the face: then from where to where
	// along it
	static bool Crosses(const Frame& frame, const Laid& a, const Laid& b, float& from, float& to)
	{
		from = 0;
		to = 1;
		for (int side = 0; side < 3; ++side) {
			const float da = a.in[side] - frame.margin, db = b.in[side] - frame.margin;
			if (da <= 0 && db <= 0)
				return false;
			if (da < 0)
				from = std::max(from, da / (da - db));
			else if (db < 0)
				to = std::min(to, da / (da - db));
		}
		return from <= to;
	}
	// How far from each side such an edge comes where that side is the nearest
	// one, or as near as another to within `tie`. The three distances are
	// lines along the edge: each is the lowest over one stretch of it.
	static void Deepest(const Laid& a, const Laid& b, float from, float to, float tie, float need[3])
	{
		for (int side = 0; side < 3; ++side) {
			const float rise = b.in[side] - a.in[side];
			float lo = from, hi = to;
			for (int other = 0; other < 3; ++other) {
				if (other == side)
					continue;
				const float gap = a.in[other] - a.in[side] + tie, closing = (b.in[other] - a.in[other]) - rise;
				if (closing > 0)
					lo = std::max(lo, -gap / closing);
				else if (closing < 0)
					hi = std::min(hi, -gap / closing);
				else if (gap < 0)
					hi = -1;
			}
			if (lo <= hi)
				need[side] = std::max({need[side], a.in[side] + rise * lo, a.in[side] + rise * hi});
		}
	}
	// Whether a reference triangle is within its tolerance of the plane of the
	// face wherever it lies over the face. `highest` is raised by what does
	// lie over it; below `floor` that is not looked at closer.
	bool InSlab(const Frame& frame, const Laid laid[3], const Face& corners, float floor, float& highest)
	{
		const float toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
		const float spent = refSpent.empty() ? 0.f : std::max({refSpent[corners[0]], refSpent[corners[1]], refSpent[corners[2]]});
		float height = std::max({std::abs(laid[0].height), std::abs(laid[1].height), std::abs(laid[2].height)});
		if (!(height * height <= toleranceSq) || height + spent > std::max(floor, highest)) {
			height = HeightOver(frame, laid, std::max(floor, highest) - spent, toleranceSq);
			if (height < 0)
				return true;
			if (!(height * height <= toleranceSq))
				return false;
		}
		highest = std::max(highest, height + spent);
		leastSeen = std::min(leastSeen, toleranceSq);
		if (toleranceSq > 0)
			ratio = std::max(ratio, height * height / toleranceSq);
		return true;
	}
	// The reference under the face of `frame`, from triangle to triangle
	// across every edge that passes over the face. A triangle is taken when
	// what of the face lies under it is within the tolerance: of the triangle
	// straight over it, InSlab(), or of one triangle all of it. `need` is how
	// far from each side an edge comes that the walk did not cross, to a
	// triangle not taken or with none across, where that side is the nearest.
	// Further in than that no border of what was taken lies over the face,
	// and what is left of the face is seen whole from its middle, so the
	// number of taken triangles over a point, those turned away counted as
	// minus one, is the same all over it: where it is not zero at the
	// middle, every point has one over it. False when nothing shows that.
	bool FollowUnder(const Frame& frame, const Vertex& middle, float floor, float need[3], float& highest)
	{
		walkId += 2;
		if (walkId < 2) {
			std::fill(walkStamp.begin(), walkStamp.end(), 0u);
			walkId = 2;
		}
		walkStack.clear();
		walkAnchor.clear();
		walkLaid.clear();
		need[0] = need[1] = need[2] = 0;
		Laid laid[3];
		const auto LayFace = [&](uint32_t f) {
			for (int c = 0; c < 3; ++c)
				laid[c] = frame.Lay(reference.vertices[reference.faces[f][c]]);
		};
		// (the id: taken; the id plus one: not within the tolerance over the face)
		// A triangle that leaves the slab: the piece of the face under it may
		// still be within the tolerance of one triangle, this one, the one
		// the walk came by, or the one that one was taken for: a wall under
		// the face, or the bottom of a narrow pit. The distance to one
		// triangle is convex over the piece: its corners tell.
		const auto TakeLaid = [&](uint32_t f, uint32_t by, uint32_t byAnchor) {
			uint32_t anchor = math::NO_ID;
			if (!InSlab(frame, laid, reference.faces[f], floor, highest)) {
				Laid piece[6];
				const unsigned count = CutToFace(frame, laid, piece);
				Vertex at[6];
				for (unsigned i = 0; i < count; ++i)
					at[i] = frame.corner[0] + frame.along * piece[i].along + frame.inward[0] * piece[i].in[0];
				for (const uint32_t candidate : {f, by, byAnchor}) {
					if (candidate == math::NO_ID || (candidate == by && by == f) || (candidate == byAnchor && (byAnchor == f || byAnchor == by)))
						continue;
					const Face& corners = reference.faces[candidate];
					const float toleranceSq = std::min({refTolerance[corners[0]], refTolerance[corners[1]], refTolerance[corners[2]]});
					float most = 0;
					bool within = toleranceSq > 0;
					for (unsigned i = 0; i < count && within; ++i) {
						const float distanceSq = ToFaceSq(candidate, at[i]);
						within = distanceSq <= toleranceSq;
						most = std::max(most, distanceSq);
					}
					if (!within)
						continue;
					const float spent = refSpent.empty() ? 0.f : std::max({refSpent[corners[0]], refSpent[corners[1]], refSpent[corners[2]]});
					highest = std::max(highest, std::sqrt(most) + spent);
					leastSeen = std::min(leastSeen, toleranceSq);
					ratio = std::max(ratio, most / toleranceSq);
					anchor = candidate;
					break;
				}
				if (anchor == math::NO_ID) {
					walkStamp[f] = walkId + 1;
					return false;
				}
			}
			walkStamp[f] = walkId;
			walkStack.push_back(f);
			walkAnchor.push_back(anchor);
			walkLaid.insert(walkLaid.end(), laid, laid + 3);
			return true;
		};
		const auto Take = [&](uint32_t f) {
			if (walkStamp[f] == walkId || walkStamp[f] == walkId + 1)
				return walkStamp[f] == walkId;
			LayFace(f);
			return TakeLaid(f, math::NO_ID, math::NO_ID);
		};
		// The start: a triangle at a reference vertex the face holds, else one
		// next to a corner, else the one nearest the middle, that lies over
		// the face.
		for (size_t i = 0; i < seeds.size() && walkStack.empty(); ++i)
			if (frame.Inside(frame.Lay(reference.vertices[seeds[i]])))
				for (uint32_t at = refStart[seeds[i]]; at < refStart[seeds[i] + 1] && walkStack.empty(); ++at)
					Take(refAt[at]);
		const auto Start = [&](uint32_t f) {
			LayFace(f);
			return HeightOver(frame, laid, -1.f, 0.f) >= 0 && Take(f);
		};
		for (int c = 0; c < 3 && walkStack.empty(); ++c) {
			const uint32_t f = pieces[0].hit[c].face;
			if (Start(f))
				break;
			for (int k = 0; k < 3 && walkStack.empty(); ++k)
				for (uint32_t at = refStart[reference.faces[f][k]]; at < refStart[reference.faces[f][k] + 1] && walkStack.empty(); ++at)
					Start(refAt[at]);
		}
		if (walkStack.empty()) {
			const TriangleBVH::NearestNeighbor nearest = bvh->NearestPoint(middle, reach, pieces[0].hit[0].face);
			if (!nearest.IsValid() || !Start(nearest.idxFace))
				return false;
		}
		const Laid centre = frame.Lay(middle);
		int turns = 0;
		for (size_t next = 0; next < walkStack.size(); ++next) {
			const uint32_t f = walkStack[next];
			const Face corners = reference.faces[f];
			const Laid own[3] = {walkLaid[3 * next], walkLaid[3 * next + 1], walkLaid[3 * next + 2]};
			for (int c = 0; c < 3; ++c) {
				const int d = (c + 1) % 3;
				// Turns around the middle, by the sides that cross a ray from
				// it: taken from the lower of the two vertices, for one
				// answer from both triangles of an edge.
				const bool rising = corners[c] < corners[d];
				const Laid& low = own[rising ? c : d];
				const Laid& high = own[rising ? d : c];
				const float ya = low.in[0] - centre.in[0], yb = high.in[0] - centre.in[0];
				if ((ya > 0) != (yb > 0)) {
					const float xa = low.along - centre.along, xb = high.along - centre.along;
					if (xa + (xb - xa) * (ya / (ya - yb)) > 0)
						turns += ((yb > 0) == rising) ? 1 : -1;
				}
				// (an edge to a triangle that is taken is no border)
				const uint32_t other = refAcross[3 * size_t(f) + c];
				if (other != math::NO_ID && walkStamp[other] == walkId)
					continue;
				float from, to;
				if (!Crosses(frame, own[c], own[d], from, to))
					continue;
				bool taken = false;
				if (other != math::NO_ID && walkStamp[other] != walkId + 1) {
					// two of its corners are laid: the ends of the edge
					const Face& opposite = reference.faces[other];
					int k = 0;
					while (k < 2 && !(opposite[k] == corners[d] && opposite[(k + 1) % 3] == corners[c]))
						++k;
					laid[k] = own[d];
					laid[(k + 1) % 3] = own[c];
					laid[(k + 2) % 3] = frame.Lay(reference.vertices[opposite[(k + 2) % 3]]);
					taken = TakeLaid(other, f, walkAnchor[next]);
				}
				if (!taken)
					Deepest(own[c], own[d], from, to, frame.margin, need);
			}
		}
		for (int side = 0; side < 3; ++side)
			need[side] *= kGapMargin;
		return turns != 0;
	}
	// Whether the face in `pieces[0]`, with the reference known at its corners
	// and the reference vertices it holds in `seeds`, lies within the
	// tolerance of the reference all over. `known`: what its sides are within,
	// against tolerances, squared, no smaller than `smallest`; `floor`: what
	// the face stands at. `whole`: what it is within.
	// A point of the face is no further from the reference than the nearest
	// side is, and it from that side: a band along the sides goes with them,
	// as wide as they leave of the tolerance. What lies further in has the
	// reference straight under it, FollowUnder(); a wider band is cut in
	// pieces, and so is a face that does not show.
	bool WholeWithin(float known, float smallest, float floor, float& whole)
	{
		const Vertex* corner = pieces[0].x;
		const Hit* hit = pieces[0].hit;
		whole = 0;
		const Vertex cross = (corner[1] - corner[0]).cross(corner[2] - corner[0]);
		const float twice = cross.norm();
		// no inside: its sides are all of it
		if (!(twice > 0))
			return true;
		Frame frame;
		frame.normal = cross / twice;
		float length[3], around = 0;
		for (int c = 0; c < 3; ++c) {
			frame.corner[c] = corner[c];
			const Vertex side = corner[(c + 1) % 3] - corner[c];
			length[c] = side.norm();
			frame.inward[c] = frame.normal.cross(side) / length[c];
			around += length[c];
		}
		frame.along = (corner[1] - corner[0]) / length[0];
		// the middle of the circle inside the face, and its radius
		const Vertex middle = corner[0] + ((corner[1] - corner[0]) * length[2] + (corner[2] - corner[0]) * length[0]) / around;
		const float inner = twice / around;
		const float toleranceSq = std::min({smallest, hit[0].toleranceSq, hit[1].toleranceSq, hit[2].toleranceSq});
		const float tolerance = toleranceSq > 0 ? std::sqrt(toleranceSq) : 0.f;
		frame.margin = tolerance * kSideStrip;
		if (inner <= frame.margin)
			return true;
		const float slack = part.faceErrorBothWays ? std::max(tolerance * (1 - kSideStrip) - known, 0.f) : 0.f;
		if (inner <= kNearSides * slack) {
			whole = known + inner;
			return true;
		}
		const float leastBefore = leastSeen, ratioBefore = ratio;
		const float most = std::min(slack, kMostBand * inner);
		float need[3], highest = 0;
		const bool followed = FollowUnder(frame, middle, floor, need, highest);
		if (followed && std::max({need[0], need[1], need[2]}) <= most) {
#ifdef HALFMESH_TEST_HOOKS
			++part.numFacesFollowed;
#endif
			const float deepest = std::max({need[0], need[1], need[2]});
			whole = deepest > 0 ? std::max(known + deepest, highest) : highest;
			return true;
		}
		if (inner <= slack) {
			leastSeen = leastBefore;
			ratio = ratioBefore;
			whole = known + inner;
			return true;
		}
#ifdef HALFMESH_TEST_HOOKS
		++part.numFacesCut;
#endif
		bool narrow = followed;
		for (int side = 0; side < 3; ++side)
			narrow = narrow && (need[side] <= most || need[side] <= kNarrowBand * inner);
		// (what the pieces measure is the face's, not its sides')
		const float before = sampled;
		sampled = 0;
		const Piece face = pieces[0];
		bool within = true;
		if (narrow) {
			// the band of each side that needs more than the sides leave:
			// between the side and where the lines from its ends to the
			// middle are that deep
			pieces.clear();
			whole = highest;
			for (int side = 0; side < 3 && within; ++side) {
				if (need[side] <= most) {
					if (need[side] > 0)
						whole = std::max(whole, known + need[side]);
					continue;
				}
				const int end = (side + 1) % 3;
				const float share = need[side] / inner;
				const Vertex in0 = face.x[side] + (middle - face.x[side]) * share, in1 = face.x[end] + (middle - face.x[end]) * share;
				Hit hit0, hit1;
				within = Query(in0, face.hit[side].face, hit0) && Query(in1, face.hit[end].face, hit1);
				if (within) {
					pieces.push_back({{face.x[side], face.x[end], in1}, {face.hit[side], face.hit[end], hit1}});
					pieces.push_back({{face.x[side], in1, in0}, {face.hit[side], hit1, hit0}});
				}
			}
		} else {
			leastSeen = leastBefore;
			ratio = ratioBefore;
		}
		within = within && PiecesWithin();
		whole = std::max(whole, sampled);
		sampled = before;
		return within;
	}
	DecimatorPart& part;
	const HalfMesh& halfMesh;
	std::vector<uint32_t>& faceSlot;
	const std::vector<float>& refTolerance;
	const std::vector<float>& refSpent;
	std::vector<uint32_t>& refIndex;
	std::vector<uint32_t>& ownedHead;
	std::vector<uint32_t>& ownedNext;
	std::vector<float>& faceError;
	// A reference edge that a face holds a piece of without holding an end of
	// it: the edge was followed over the face, between the faces that hold its
	// ends. By slot, a list; a collapse that changes the face tests the edge
	// again, as it does the edges at the reference vertices the face holds.
	std::vector<uint32_t>& throughHead;
	std::vector<DecimatorPart::Through>& throughPool;
	// the reference: the part's own, or the one it shares
	Mesh ownReference;
	const Mesh& reference;
	uint32_t numRef{0};
	// per reference vertex: the slot of the face that holds it, or kPresent and
	// the vertex that sits on it, or kOutside
	std::vector<uint32_t> holder;
	// the face of each slot
	std::vector<uint32_t> slotFace;
	// the reference faces at each reference vertex
	std::vector<uint32_t> ownStart, ownAt;
	const std::vector<uint32_t>& refStart;
	const std::vector<uint32_t>& refAt;
	// With DecimatorPart::wholeFaces: the reference face across each side of
	// each, and the triangles the last FollowUnder() took, as it laid them,
	// by its stamp.
	std::vector<uint32_t> ownAcross;
	const std::vector<uint32_t>& refAcross;
	uint32_t walkId{0};
	std::vector<uint32_t> walkStamp, walkStack, walkAnchor, seeds;
	std::vector<Laid> walkLaid;
	std::optional<TriangleBVH> ownTree;
	const TriangleBVH* bvh{nullptr};
	// per vertex: the reference face nearest to it and its distance there, below
	// zero while not asked for yet
	std::vector<uint32_t> hint;
	std::vector<float> near;
	// a piece of an edge this short is not cut further; the reach of a query
	float shortest{0}, reach{0};
	// Adopt(): where EdgeWalk() took a reference edge over an edge of the part,
	// by the half-edge of the face it left, the share of the way along it, and
	// how close the two pass
	struct Crossed
	{
		HIndex edge;
		Type along;
		float gap;
	};
	std::vector<Crossed>* crossed{nullptr};
	// The candidate of the last Check(). A reference vertex with its stamp, or
	// a slot with its, is one the candidate gave a face of the fan: `tentative`
	// and `slotFan` say which.
	uint32_t checkId{0};
	std::vector<uint32_t> stamp, tentative, slotStamp, slotFan;
	// by slot: the reference vertex the face held that last refused a candidate
	std::vector<uint32_t> witness;
	VIndex survivorId{math::NO_ID};
	VIndex ends[2]{math::NO_ID, math::NO_ID};
	Vertex survivorAt;
	std::vector<Hit> seen;
	std::vector<FanFace> fan;
	std::vector<Point> points;
	std::vector<VIndex> wings, neighbors;
	std::vector<Crossing> crossings;
	std::vector<uint32_t> spokeHead, covered;
	std::vector<Cut> cuts{size_t(1) << kCutBits};
	Cut spare;
	std::vector<Segment> segments;
	std::vector<Piece> pieces;
	float ratio{0};
	float sampled{0}; // the largest distance the last Check() measured from the output
	// per slot: the smallest tolerance, squared, among what the face stands for
	std::vector<float> least;
	// the smallest tolerance the last Check() measured anything against
	float leastSeen{0};
	// whether `faceError` bounds both directions, and a collapse may be passed on it
	bool shortcut{false};
	uint32_t throughFree{math::NO_ID};
	// with DecimatorPart::handsOver: who held each reference vertex when the
	// pass began, and the edges of the outline by their two vertices
	const std::vector<uint32_t>* startHolder{nullptr};
	std::unordered_map<uint64_t, uint32_t> outlineAt;
	// the edges on record at the faces inside the outline as the pass began,
	// each with the edge of the outline its face is at, in their order
	std::vector<std::pair<uint64_t, uint32_t>> outlineThrough;
	// the slots of the faces the last EdgeWalk() passed between the two ends
	std::vector<uint32_t> between;
	// the neighbours of a reference vertex, OnOpenEdge()
	std::vector<uint32_t> around;
	// with DecimatorPart::unrecorded: the edge of the outline each reference
	// edge left by in RecordEdges(), by the ids of its two vertices; `exited`
	// is the one the last walk left by while those are being recorded
	std::unordered_map<uint64_t, uint64_t> exits;
	uint64_t exited{kNoExit};
	bool recording{false};
	// what the candidate of the last Check() leaves on record, once committed
	struct Passed
	{
		uint32_t slot;
		uint32_t ra, rb;
	};
	std::vector<Passed> passes;
	// what the last Check() measured against a face that it does not change
	struct Beyond
	{
		uint32_t slot;
		float error;
		float toleranceSq;
	};
	std::vector<Beyond> beyond;
#ifdef HALFMESH_TEST_HOOKS
	bool passed{false}; // the last Check() took the shortcut
#endif
	uint32_t survivorRef{math::NO_ID}, survivorHint{math::NO_ID};
	float survivorNear{0};
};

} // namespace

#ifdef HALFMESH_TEST_HOOKS
bool TriangleWithinForTest(const std::vector<Vertex>& vertices, const std::vector<Face>& faces, float tolerance, const Vertex corners[3])
{
	DecimatorPart part;
	part.vertices = vertices;
	part.faces = faces;
	part.vertexId.resize(vertices.size());
	std::iota(part.vertexId.begin(), part.vertexId.end(), 0u);
	part.refTolerance.assign(vertices.size(), tolerance * tolerance);
	HalfMesh halfMesh;
	if (!halfMesh.Build(static_cast<VIndex>(vertices.size()), part.faces))
		return false;
	std::vector<uint32_t> faceSlot;
	return DistanceBound(part, halfMesh, faceSlot).TriangleWithinForTest(corners);
}
#endif

DecimatorPart::Quadric LineQuadric(const Vertex& position, const Eigen::Matrix<real, 3, 1>& n, real weight)
{
	// weight * (I - n n^T), as the 3x3 block of the quadric; the rest follows
	// from the line passing through the position
	typedef Eigen::Matrix<real, 3, 1> Vector;
	const Vector p = position.cast<real>();
	Eigen::Matrix<real, 3, 3> a = (Eigen::Matrix<real, 3, 3>::Identity() - n * n.transpose()) * weight;
	const Vector b = -(a * p);
	return Quadric(a(0, 0), a(0, 1), a(0, 2), b.x(), a(1, 1), a(1, 2), b.y(), a(2, 2), b.z(), p.dot(a * p));
}

void PrepareSharedReference(SharedReference& shared)
{
	shared.tree.emplace(shared.mesh, 4u, TriangleBVH::Split::Morton);
	ReferenceScale(shared.mesh, *shared.tolerance, shared.shortest, shared.reach);
	if (shared.wholeFaces)
		FacesAcross(shared.mesh, *shared.start, *shared.at, shared.across);
	shared.smallest = std::numeric_limits<float>::max();
	for (const float tolerance : *shared.tolerance)
		if (tolerance > 0)
			shared.smallest = std::min(shared.smallest, tolerance);
}

bool Decimate(DecimatorPart& part)
{
	std::vector<Vertex>& vertices = part.vertices;
	const size_t numVertices = vertices.size();
	ASSERT(part.bound.size() == numVertices && part.vertexId.size() == numVertices);
	ASSERT(part.moved.empty() || part.moved.size() == numVertices);
	ASSERT(part.seed.empty() || part.seed.size() == numVertices);
	ASSERT(part.quadrics.empty() || part.quadrics.size() == numVertices);
	ASSERT(part.frozen.empty() || part.frozen.size() == numVertices);
	ASSERT(part.chainHead.empty() || part.chainHead.size() == numVertices);
	ASSERT(part.faceId.size() == part.faces.size());
	if (part.moved.empty())
		part.moved.assign(numVertices, 0);
	if (part.faces.empty())
		return true;
	HalfMesh halfMesh;
	if (!halfMesh.Build(static_cast<VIndex>(numVertices), part.faces))
		return false;
	// (no early way out for a part already at its target: a run that continues
	// from this one needs its quadrics and its error rows all the same)
	std::vector<uint32_t> faceSlot;
	std::optional<DistanceBound> distanceBound;
	if (part.distance) {
		distanceBound.emplace(part, halfMesh, faceSlot);
		halfMesh.faceMirror.values = &faceSlot;
		if (part.unmeasured && !distanceBound->Adopt(part.offending))
			return false;
		if (part.unrecorded)
			distanceBound->RecordEdges();
	} else {
		halfMesh.faceMirror.values = &part.faceId;
	}
	std::vector<Quadric>& quadrics = part.quadrics;
	std::vector<Quadric>& lines = part.lines;
	if (quadrics.empty() || distanceBound)
		BuildQuadrics(halfMesh, vertices, quadrics, lines, part.regularize);
	// distance bound: the plane and the normal of each face as it is now, by slot
	std::vector<Quadric> facePlanes;
	std::vector<Eigen::Matrix<real, 3, 1>> faceNormals;
	if (distanceBound) {
		facePlanes.resize(halfMesh.FSize());
		faceNormals.resize(halfMesh.FSize());
		for (FIndex iF = 0; iF < halfMesh.FSize(); ++iF) {
			const Face face = halfMesh.F(iF);
			facePlanes[iF] = PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], faceNormals[iF]);
		}
	}
	const bool regularized = !lines.empty();
	ASSERT(!regularized || lines.size() == numVertices);
	std::vector<float>& bounds = part.bound;
	ASSERT(part.tolerance.empty() || part.tolerance.size() == numVertices);
	ASSERT(part.spent.empty() || part.spent.size() == numVertices);
	// what a collapse is tested against; the bound itself unless the caller
	// gave what is left of it
	const bool ownTolerance = !part.tolerance.empty();
	std::vector<float>& tolerances = ownTolerance ? part.tolerance : bounds;
	std::vector<float>& spent = part.spent;
	std::vector<uint8_t>& frozen = part.frozen;
	std::vector<uint32_t>& chainHead = part.chainHead;
	std::vector<DecimatorPart::ChainPoint>& chainPool = part.chainPool;
	const double cosNormalChange = part.maxNormalChange > 0 ? std::cos(double(part.maxNormalChange) * std::numbers::pi / 180) : -2;
	const double cosMinAngle = part.minAngle > 0 ? std::cos(double(part.minAngle) * std::numbers::pi / 180) : 2;
	const bool guarded = cosNormalChange > -2 || cosMinAngle < 2;
	const bool stepLimited = !part.distance && part.maxStep > 0;
	const bool leaveLimited = !part.distance && part.leaveWithin > 0;

	typedef real EdgeCost;
	// The bound is compared with the mean squared distance to the planes the
	// merged quadric accumulated (its error over its plane weight), so a vertex
	// that absorbed many collapses is held to the same distance as a fresh one.
	// The queue orders by the raw error.
	const auto WithinBound = [](const Quadric& quadric, EdgeCost cost, float bound) {
		const real weight = quadric.Weight();
		return cost <= bound * (weight > 0 ? weight : real(1));
	};
	const auto SameBits = [](const Vertex& a, const Vertex& b) { return std::memcmp(a.data(), b.data(), sizeof(Vertex)) == 0; };
	// which of two vertices stays where it is: a locked one before one on an
	// open edge before an interior one
	enum : uint8_t { INTERIOR = 0,
		             BOUNDARY = 1,
		             LOCKED = 2 };
	const auto Rank = [&](VIndex v) -> uint8_t {
		return !(bounds[v] > 0) ? LOCKED : halfMesh.VIsBoundary(v) ? BOUNDARY
		                                                           : INTERIOR;
	};
	struct Candidate
	{
		bool valid{false};
		VIndex keep{math::NO_ID}; // the endpoint that stays in place, or NO_ID: both merge at `point`
		VIndex removed{math::NO_ID}; // the other endpoint when one stays
		Quadric::Point3 point;
		EdgeCost cost{0};
	};
	// `quadric` is the two vertices' planes; the regularizer joins it for the
	// order and the place, and stays out of the bound
	const auto Evaluate = [&](EIndex iE, VIndex v0, VIndex v1, const Quadric& planes) {
		Candidate candidate;
		const Quadric quadric = regularized ? planes + lines[v0] + lines[v1] : planes;
		if (!frozen.empty() && (frozen[v0] || frozen[v1]))
			return candidate;
		const uint8_t rank0 = Rank(v0), rank1 = Rank(v1);
		if (rank0 == LOCKED && rank1 == LOCKED)
			return candidate;
		const float bound = rank0 == LOCKED ? tolerances[v1] : rank1 == LOCKED ? tolerances[v0]
		                                                                       : std::min(tolerances[v0], tolerances[v1]);
		const Quadric::Point3 p0 = vertices[v0].cast<real>(), p1 = vertices[v1].cast<real>();
		if (rank0 != rank1) {
			candidate.keep = rank0 > rank1 ? v0 : v1;
			candidate.removed = rank0 > rank1 ? v1 : v0;
			candidate.point = rank0 > rank1 ? p0 : p1;
			candidate.cost = static_cast<EdgeCost>(quadric * candidate.point);
		} else if (rank0 == BOUNDARY) {
			const EdgeCost cost0 = static_cast<EdgeCost>(quadric * p0), cost1 = static_cast<EdgeCost>(quadric * p1);
			candidate.keep = cost0 <= cost1 ? v0 : v1;
			candidate.removed = cost0 <= cost1 ? v1 : v0;
			candidate.point = cost0 <= cost1 ? p0 : p1;
			candidate.cost = std::min(cost0, cost1);
		} else {
			candidate.point = quadric.ComputeOptimalPoint(p0, p1);
			candidate.cost = static_cast<EdgeCost>(quadric * candidate.point);
		}
		// a vertex on an open edge leaves only along that edge
		if (candidate.removed != math::NO_ID && halfMesh.VIsBoundary(candidate.removed) && !halfMesh.EIsBoundary(iE))
			return candidate;
		// The distance bound is tested when the edge is popped. Its quadrics are
		// those of the faces as they are: a point a tolerance off them in the
		// mean is one that test hardly ever takes, and it is not asked.
		candidate.valid = WithinBound(planes, regularized ? static_cast<EdgeCost>(planes * candidate.point) : candidate.cost, bound);
		return candidate;
	};
	// the largest cosine of a triangle's corners: its smallest angle
	typedef Eigen::Matrix<double, 3, 1> Vector;
	const auto MaxCornerCos = [](const Vector& a, const Vector& b, const Vector& c) {
		const Vector ab = b - a, bc = c - b, ca = a - c;
		const double lab = ab.norm(), lbc = bc.norm(), lca = ca.norm();
		if (!(lab > 0) || !(lbc > 0) || !(lca > 0))
			return 1.0;
		return std::max({-ab.dot(ca) / (lab * lca), -bc.dot(ab) / (lbc * lab), -ca.dot(bc) / (lca * lbc)});
	};
	// The faces around the vertices a collapse moves, before and after: none may
	// turn too far, and the worst corner must not get worse once it is bad.
	const auto GuardsPass = [&](const Candidate& candidate, VIndex v0, VIndex v1, const Vertex& p) {
		const Vector to = p.cast<double>();
		double worstNew = -1;
		const VIndex movers[2] = {candidate.keep == math::NO_ID ? v0 : candidate.removed, candidate.keep == math::NO_ID ? v1 : math::NO_ID};
		for (const VIndex mover : movers) {
			if (mover == math::NO_ID)
				continue;
			for (const FIndex iF : halfMesh.VAdjacentFaces(mover)) {
				const Face face = halfMesh.F(iF);
				const bool has0 = face[0] == v0 || face[1] == v0 || face[2] == v0;
				const bool has1 = face[0] == v1 || face[1] == v1 || face[2] == v1;
				if (has0 && has1)
					continue; // the collapse removes it
				const Vector a = vertices[face[0]].cast<double>(), b = vertices[face[1]].cast<double>(), c = vertices[face[2]].cast<double>();
				const Vector na = face[0] == mover ? to : a, nb = face[1] == mover ? to : b, nc = face[2] == mover ? to : c;
				const Vector normalOld = (b - a).cross(c - a), normalNew = (nb - na).cross(nc - na);
				const double lenOld = normalOld.norm(), lenNew = normalNew.norm();
				if (!(lenNew > 0))
					return false; // a face without area
				if (lenOld > 0 && normalOld.dot(normalNew) < cosNormalChange * lenOld * lenNew)
					return false;
				worstNew = std::max(worstNew, MaxCornerCos(na, nb, nc));
			}
		}
		if (!(worstNew > cosMinAngle))
			return true;
		// a bad corner: no worse than the worst there was
		double worstOld = -1;
		for (const VIndex mover : movers) {
			if (mover == math::NO_ID)
				continue;
			for (const FIndex iF : halfMesh.VAdjacentFaces(mover)) {
				const Face face = halfMesh.F(iF);
				const bool has0 = face[0] == v0 || face[1] == v0 || face[2] == v0;
				const bool has1 = face[0] == v1 || face[1] == v1 || face[2] == v1;
				if (has0 && has1 && mover != v0 && candidate.keep == math::NO_ID)
					continue; // the faces of the edge are counted once
				worstOld = std::max(worstOld, MaxCornerCos(vertices[face[0]].cast<double>(), vertices[face[1]].cast<double>(), vertices[face[2]].cast<double>()));
			}
		}
		return !(worstNew > worstOld);
	};
	// The open edge next to a vertex, on either side: the vertex it comes from
	// and the vertex it goes to, in the winding of its face.
	const auto BoundaryNeighbor = [&](VIndex v, bool next) {
		for (const EIndex iE : halfMesh.VAdjacentEdges(v)) {
			if (!halfMesh.EIsBoundary(iE))
				continue;
			const HIndex inFace = halfMesh.EHalfedge(iE);
			const VIndex tail = halfMesh.HeTailVertex(inFace), head = halfMesh.HeHeadVertex(inFace);
			if (next ? tail == v : head == v)
				return next ? head : tail;
		}
		return VIndex(math::NO_ID);
	};
	const auto SegmentDistanceSq = [](const Vector& point, const Vector& a, const Vector& b) {
		const Vector ab = b - a;
		const double lenSq = ab.squaredNorm();
		const double t = lenSq > 0 ? std::clamp((point - a).dot(ab) / lenSq, 0.0, 1.0) : 0.0;
		return (point - (a + ab * t)).squaredNorm();
	};

	// A closed tetrahedron collapses into two faces back to back, and those into
	// nothing: the link condition allows both, and neither leaves a surface.
	const auto KeepsSurface = [&](EIndex iE) {
		if (halfMesh.EIsBoundary(iE))
			return true;
		const HIndex inFace = halfMesh.EHalfedge(iE);
		const VIndex wings[2] = {halfMesh.HeTailVertex(halfMesh.HePrev(inFace)), halfMesh.HeTailVertex(halfMesh.HePrev(halfMesh.HeTwin(inFace)))};
		if (wings[0] == wings[1])
			return false;
		for (const VIndex wing : wings) {
			if (halfMesh.VIsBoundary(wing))
				continue;
			unsigned degree = 0;
			for ([[maybe_unused]] const EIndex iEWing : halfMesh.VAdjacentEdges(wing))
				++degree;
			if (degree <= 3)
				return false;
		}
		return true;
	};

	// Two copies of one vertex are one where the piece goes back, which the
	// link condition here does not see.
	std::vector<uint32_t>& copyOf = part.copyOf;
	ASSERT(copyOf.empty() || copyOf.size() == numVertices);
	const auto JoinsCopies = [&](VIndex v0, VIndex v1) {
		for (const VIndex a : halfMesh.VAdjacentVertices(v0)) {
			if (copyOf[a] == math::NO_ID)
				continue;
			for (const VIndex b : halfMesh.VAdjacentVertices(v1))
				if (b != a && copyOf[b] == copyOf[a])
					return true;
		}
		return false;
	};

	TPriorityQueue<EIndex, EdgeCost> queue;
	{
		const EIndex numEdges = halfMesh.ESize();
		queue.reserve(numEdges);
		// the relabeling addresses the whole initial key range, queued or not
		queue.ReserveKeys(numEdges);
		const bool seeded = !part.seed.empty();
		for (EIndex iE = 0; iE < numEdges; ++iE) {
			const auto [iV0, iV1] = halfMesh.EVertices(iE);
			if (seeded && !part.seed[iV0] && !part.seed[iV1])
				continue;
			const Candidate candidate = Evaluate(iE, iV0, iV1, quadrics[iV0] + quadrics[iV1]);
			if (candidate.valid)
				queue.emplace(iE, candidate.cost);
		}
		part.seed = std::vector<uint8_t>();
	}
	while (halfMesh.FSize() > part.targetFaces && !queue.empty()) {
		const EIndex iE = queue.peek().key;
		if (!halfMesh.EIsCollapseValidTopologically(iE) || !KeepsSurface(iE)) {
			queue.pop();
			continue;
		}
		const auto [iV0, iV1] = halfMesh.EVertices(iE);
		if (!copyOf.empty() && JoinsCopies(iV0, iV1)) {
			queue.pop();
			continue;
		}
		const Quadric quadric = quadrics[iV0] + quadrics[iV1];
		// the solve of when the edge was costed, unless the distance bound has
		// built the quadrics of its vertices again since
		Candidate candidate = Evaluate(iE, iV0, iV1, quadric);
		Vertex p = candidate.keep != math::NO_ID ? vertices[candidate.keep] : Vertex(candidate.point.cast<Type>());
		// The normal-change guard is the fold test; without it the structure's own
		// test stands in, which also refuses very unequal neighbors and with them
		// the collapse that would remove a needle.
		const bool foldGuarded = cosNormalChange > -2;
		const auto ShapeFits = [&](const Candidate& tried, const Vertex& at) {
			return (foldGuarded || halfMesh.EIsCollapseValidGeometrically(iE, at, vertices)) && (!guarded || GuardsPass(tried, iV0, iV1, at));
		};
		// under the distance bound two vertices merge at one of them or at their
		// optimal point, whichever the bound takes
		const bool endsToTry = distanceBound && candidate.valid && candidate.keep == math::NO_ID;
		const bool fits = candidate.valid && ShapeFits(candidate, p);
		if (!fits && !endsToTry) {
			queue.pop();
			continue;
		}
		// The quadric bound holds the mean over the planes a vertex merged, and
		// one collapse may still move the surface far: the faces after it are
		// held to this many tolerances of the faces before. Faces that fold
		// over each other cannot be compared.
		if (stepLimited) {
			const float tolerance = !(bounds[iV0] > 0) ? tolerances[iV1] : !(bounds[iV1] > 0) ? tolerances[iV0]
			                                                                                  : std::min(tolerances[iV0], tolerances[iV1]);
			// (the far steps are those of the collapses near the bound)
			if (!(part.stepAbove > 0) || !WithinBound(quadric, static_cast<EdgeCost>(quadric * candidate.point), part.stepAbove * tolerance)) {
				const float gap = HeightGap(halfMesh, vertices, iV0, iV1, candidate.keep, candidate.removed, candidate.keep != math::NO_ID ? candidate.keep : kNewVertex, p);
				if (gap >= 0 ? gap * gap > part.maxStep * part.maxStep * tolerance : gap != kGapOpen) {
					queue.pop();
					continue;
				}
			}
		}
		if (leaveLimited) {
			bool within = true;
			for (const VIndex mover : {candidate.keep == math::NO_ID ? iV0 : candidate.removed, candidate.keep == math::NO_ID ? iV1 : VIndex(math::NO_ID)}) {
				if (mover == math::NO_ID || part.moved[mover] || !within)
					continue;
				const Vertex place = vertices[mover];
				const float limit = part.leaveWithin * tolerances[mover];
				// (the survivor is a corner of every new face)
				float nearest = (place - p).squaredNorm();
				for (const VIndex end : {iV0, iV1}) {
					if (nearest <= limit)
						break;
					for (const FIndex iF : halfMesh.VAdjacentFaces(end)) {
						const Face face = halfMesh.F(iF);
						const bool has0 = face[0] == iV0 || face[1] == iV0 || face[2] == iV0;
						const bool has1 = face[0] == iV1 || face[1] == iV1 || face[2] == iV1;
						if (has0 && has1)
							continue;
						Vertex corner[3];
						for (int c = 0; c < 3; ++c)
							corner[c] = face[c] == iV0 || face[c] == iV1 ? p : vertices[face[c]];
						nearest = std::min(nearest, math::DistanceBetweenTriangleAndPointSquared<Type>(corner[0], corner[1], corner[2], place, nullptr));
						if (nearest <= limit)
							break;
					}
				}
				within = nearest <= limit;
			}
			if (!within) {
				queue.pop();
				continue;
			}
		}
		if (candidate.keep != math::NO_ID && !(bounds[candidate.keep] > 0)) {
			// onto a locked vertex: no new edge may join it to another vertex that
			// stays, whose faces elsewhere this piece may not see
			bool joins = false;
			for (const VIndex neighbor : halfMesh.VAdjacentVertices(candidate.removed)) {
				if (neighbor == candidate.keep || (bounds[neighbor] > 0 && (frozen.empty() || !frozen[neighbor])))
					continue;
				bool adjacent = false;
				for (const VIndex other : halfMesh.VAdjacentVertices(candidate.keep))
					adjacent = adjacent || other == neighbor;
				joins = joins || !adjacent;
			}
			if (joins) {
				queue.pop();
				continue;
			}
		}
		// along an open edge: every input vertex the new open edge stands for
		// must stay within its own tolerance of it
		const auto ToleranceOf = [&](VIndex v) { return distanceBound ? distanceBound->Tolerance(v) : tolerances[v]; };
		VIndex chainOwner = math::NO_ID;
		uint32_t chainLists[2] = {math::NO_ID, math::NO_ID}, chainLast = math::NO_ID;
		if (candidate.keep != math::NO_ID && halfMesh.EIsBoundary(iE)) {
			const HIndex inFace = halfMesh.EHalfedge(iE);
			const VIndex tail = halfMesh.HeTailVertex(inFace);
			// tail -> head is the edge; the removed vertex's other open edge joins it
			const bool removeTail = candidate.removed == tail;
			const VIndex far = BoundaryNeighbor(candidate.removed, !removeTail);
			if (far == math::NO_ID || far == candidate.keep) {
				queue.pop();
				continue;
			}
			if (chainHead.empty())
				chainHead.assign(vertices.size(), math::NO_ID);
			// the two lists that merge, and who owns the result
			chainOwner = removeTail ? far : candidate.keep;
			chainLists[0] = chainHead[chainOwner];
			chainLists[1] = chainHead[candidate.removed];
			const Vector from = vertices[removeTail ? far : candidate.keep].cast<double>(), to = vertices[removeTail ? candidate.keep : far].cast<double>();
			bool within = SegmentDistanceSq(vertices[candidate.removed].cast<double>(), from, to) <= ToleranceOf(candidate.removed);
			for (int l = 0; l < 2 && within; ++l)
				for (uint32_t node = chainLists[l]; node != math::NO_ID; node = chainPool[node].next) {
					if (!(SegmentDistanceSq(chainPool[node].position.cast<double>(), from, to) <= chainPool[node].bound)) {
						within = false;
						break;
					}
					if (l == 0)
						chainLast = node;
				}
			if (!within) {
				queue.pop();
				continue;
			}
		}
		VIndex source = candidate.keep != math::NO_ID ? candidate.keep : SameBits(p, vertices[iV0]) ? iV0
		                                                             : SameBits(p, vertices[iV1])   ? iV1
		                                                                                            : math::NO_ID;
		if (distanceBound) {
			// At an end first, the one with the lower error before the other:
			// half as many faces change as at the optimal point, and with them
			// what there is to measure.
			bool found = false;
			if (endsToTry) {
				const bool first0 = quadric * Quadric::Point3(vertices[iV0].cast<real>()) <= quadric * Quadric::Point3(vertices[iV1].cast<real>());
				for (int end = 0; end < 2 && !found; ++end) {
					Candidate tried{};
					tried.valid = true;
					tried.keep = (end == 0) == first0 ? iV0 : iV1;
					tried.removed = tried.keep == iV0 ? iV1 : iV0;
					const Vertex at = vertices[tried.keep];
					if (!ShapeFits(tried, at) || !distanceBound->Check(iV0, iV1, tried.keep, tried.removed, tried.keep, at))
						continue;
					candidate = tried;
					p = at;
					source = tried.keep;
					found = true;
				}
			}
			if (!found && !(fits && distanceBound->Check(iV0, iV1, candidate.keep, candidate.removed, source, p))) {
				queue.pop();
				continue;
			}
		}
		// nothing refuses the collapse from here on
		uint32_t chainKept = math::NO_ID;
		if (chainOwner != math::NO_ID) {
			// removed vertex -> first list -> second list
			const uint32_t chainMerged = static_cast<uint32_t>(chainPool.size());
			chainPool.push_back({vertices[candidate.removed], ToleranceOf(candidate.removed), chainLists[0] != math::NO_ID ? chainLists[0] : chainLists[1]});
			if (chainLast != math::NO_ID)
				chainPool[chainLast].next = chainLists[1];
			chainHead[chainOwner] = chainMerged;
			chainHead[candidate.removed] = math::NO_ID;
		}
		// the survivor's own open edge, when it has one
		if (!chainHead.empty())
			chainKept = candidate.keep != math::NO_ID ? chainHead[candidate.keep] : uint32_t(math::NO_ID);
		if (distanceBound)
			distanceBound->Commit();
		// A survivor holds the tighter of the two bounds, also when it stays in
		// place, since it stands for both from here on. A locked one stays
		// locked, and holds it below zero when it holds one.
		const bool keptLocked = candidate.keep != math::NO_ID && !(bounds[candidate.keep] > 0);
		const float boundMerged = !keptLocked                  ? std::min(bounds[iV0], bounds[iV1])
		                          : bounds[candidate.keep] < 0 ? std::max(bounds[candidate.keep], -bounds[candidate.removed])
		                                                       : bounds[candidate.keep];
		const float toleranceMerged = keptLocked ? tolerances[candidate.keep] : std::min(tolerances[iV0], tolerances[iV1]);
		const float spentMerged = spent.empty() ? 0.f : std::max(spent[iV0], spent[iV1]);
		const uint32_t id = part.vertexId[source != math::NO_ID ? source : iV0];
		const uint8_t moved = source != math::NO_ID ? part.moved[source] : uint8_t(1);
		const Quadric line = regularized ? lines[iV0] + lines[iV1] : Quadric();
		// ERemove renumbers by moving the last vertex, edges and faces into the
		// freed slots; every parallel array mirrors it in the same order
		HalfMesh::RemovedData removedData;
		const VIndex vertexMoved = halfMesh.ERemove(iE, removedData);
		ASSERT(removedData.numVerts == 1);
		const VIndex removed = removedData.verts[0];
		SwapPop(vertices, removed);
		SwapPop(quadrics, removed);
		if (regularized)
			SwapPop(lines, removed);
		SwapPop(bounds, removed);
		if (ownTolerance)
			SwapPop(tolerances, removed);
		if (!spent.empty())
			SwapPop(spent, removed);
		if (distanceBound)
			distanceBound->Renumber(removed, vertexMoved, removedData);
		SwapPop(part.vertexId, removed);
		SwapPop(part.moved, removed);
		if (!frozen.empty())
			SwapPop(frozen, removed);
		if (!copyOf.empty())
			SwapPop(copyOf, removed);
		if (!chainHead.empty()) {
			SwapPop(chainHead, removed);
			chainHead[vertexMoved] = chainKept;
		}
		vertices[vertexMoved] = p;
		quadrics[vertexMoved] = quadric;
		if (regularized)
			lines[vertexMoved] = line;
		bounds[vertexMoved] = boundMerged;
		if (ownTolerance)
			tolerances[vertexMoved] = toleranceMerged;
		if (!spent.empty())
			spent[vertexMoved] = spentMerged;
		part.vertexId[vertexMoved] = id;
		part.moved[vertexMoved] = moved;
		if (!frozen.empty())
			frozen[vertexMoved] = 0;
		for (uint8_t i = 0; i < removedData.numEdges; ++i) {
			queue.pop(removedData.edges[i]);
			queue.move(halfMesh.ESize() + (removedData.numEdges - 1 - i), removedData.edges[i]);
		}
		// Under the distance bound the quadrics only order and place, and they
		// do both best when they describe the faces as they are now, not all
		// the faces that ever merged: the faces at the survivor changed, so its
		// quadrics and its neighbors' are built again. A frozen vertex is no
		// end of a candidate, and the piece may not have all its faces.
		if (distanceBound) {
			for (const FIndex iF : halfMesh.VAdjacentFaces(vertexMoved)) {
				const Face face = halfMesh.F(iF);
				facePlanes[faceSlot[iF]] = PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], faceNormals[faceSlot[iF]]);
			}
			const auto Refresh = [&](VIndex v) {
				Quadric planes(0, 0, 0, 0), line(0, 0, 0, 0);
				Eigen::Matrix<real, 3, 1> sum = Eigen::Matrix<real, 3, 1>::Zero();
				uint32_t degree = 0;
				const bool open = halfMesh.VIsBoundary(v);
				for (const FIndex iF : halfMesh.VAdjacentFaces(v)) {
					const Eigen::Matrix<real, 3, 1>& normal = faceNormals[faceSlot[iF]];
					planes += facePlanes[faceSlot[iF]];
					sum += normal;
					++degree;
					if (!open)
						continue;
					for (HIndex iHe : halfMesh.FAdjacentHalfedges(iF)) {
						if (!halfMesh.EHeIsBoundary(iHe))
							continue;
						const VIndex tail = halfMesh.HeTailVertex(iHe), head = halfMesh.HeHeadVertex(iHe);
						if (tail == v || head == v)
							line += OpenEdgeQuadric(vertices[tail], vertices[head], normal);
					}
				}
				quadrics[v] = planes;
				if (!regularized)
					return;
				const real length = sum.norm();
				if (part.regularize > 0 && length > 0)
					line += LineQuadric(vertices[v], sum / length, real(part.regularize) * degree);
				lines[v] = line;
			};
			Refresh(vertexMoved);
			for (const VIndex neighbor : halfMesh.VAdjacentVertices(vertexMoved))
				if (frozen.empty() || !frozen[neighbor])
					Refresh(neighbor);
		}
		// only the edges at the surviving vertex changed
		for (EIndex iEAdj : halfMesh.VAdjacentEdges(vertexMoved)) {
			const VIndex jV0 = halfMesh.EFirstVertex(iEAdj), jV1 = halfMesh.ESecondVertex(iEAdj);
			const Candidate adjacent = Evaluate(iEAdj, jV0, jV1, quadrics[jV0] + quadrics[jV1]);
			if (!adjacent.valid) {
				// nothing checks the bound at pop time: it leaves the queue now
				queue.pop(iEAdj);
				continue;
			}
			if (queue.contains(iEAdj))
				queue.update(iEAdj, adjacent.cost);
			else
				queue.emplace(iEAdj, adjacent.cost);
		}
		if (!distanceBound)
			continue;
		// The faces at the neighbors changed too, and with them what the distance
		// test of their other edges sees: one that was refused gets another try.
		// One that waits keeps its place in the queue.
		for (const VIndex neighbor : halfMesh.VAdjacentVertices(vertexMoved))
			for (const EIndex iEAdj : halfMesh.VAdjacentEdges(neighbor)) {
				if (queue.contains(iEAdj))
					continue;
				const VIndex jV0 = halfMesh.EFirstVertex(iEAdj), jV1 = halfMesh.ESecondVertex(iEAdj);
				if (jV0 == vertexMoved || jV1 == vertexMoved)
					continue;
				const Candidate adjacent = Evaluate(iEAdj, jV0, jV1, quadrics[jV0] + quadrics[jV1]);
				if (adjacent.valid)
					queue.emplace(iEAdj, adjacent.cost);
			}
	}
	part.faces.resize(halfMesh.FSize());
	for (FIndex iF = 0; iF < halfMesh.FSize(); ++iF)
		part.faces[iF] = halfMesh.F(iF);
	if (distanceBound) {
		distanceBound->Finish();
	} else {
		part.error.resize(vertices.size());
		for (size_t v = 0; v < vertices.size(); ++v) {
			const real weight = quadrics[v].Weight();
			const real meanSq = weight > 0 ? (quadrics[v] * Quadric::Point3(vertices[v].cast<real>())) / weight : real(0);
			part.error[v] = (spent.empty() ? 0.f : spent[v]) + static_cast<float>(std::sqrt(std::max(meanSq, real(0))));
		}
	}
	return true;
}

} // namespace detail
} // namespace halfmesh
