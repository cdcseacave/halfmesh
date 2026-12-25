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
// a piece of a new face is not cut below this share of the tolerance
constexpr float kSmallestPiece = 0.25f;
// a new face at an open edge is tested whole once it is turned further than
// this against the reference face nearest one of its corners (the cosine)
constexpr float kCosTurned = 0.9659258f;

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

// The distance bound of one run: the reference surface, the reference vertices
// each face stands for, and the two-sided test of a collapse against both.
// Faces are named by their slot, the index they had on entry, which the
// half-edge structure keeps in `faceSlot` through its renumbering.
class DistanceBound
{
	public:
	DistanceBound(DecimatorPart& part, const HalfMesh& halfMesh, std::vector<uint32_t>& faceSlot) :
	    part(part), halfMesh(halfMesh), faceSlot(faceSlot), refTolerance(part.refTolerance), refSpent(part.refSpent), refIndex(part.refIndex), ownedHead(part.ownedHead), ownedNext(part.ownedNext), ownedEdges(part.ownedEdges), faceError(part.faceError)
	{
		const size_t numVertices = part.vertices.size(), numFaces = part.faces.size();
		if (part.refVertices.empty()) {
			part.refVertices = part.vertices;
			part.refFaces = part.faces;
			part.refId = part.vertexId;
			refIndex.resize(numVertices);
			std::iota(refIndex.begin(), refIndex.end(), 0u);
		}
		reference.vertices = std::move(part.refVertices);
		reference.faces = std::move(part.refFaces);
		numRef = static_cast<uint32_t>(reference.vertices.size());
		ASSERT(refIndex.size() == numVertices && refTolerance.size() == numRef);
		ASSERT(refSpent.empty() || refSpent.size() == numRef);
		ASSERT(ownedHead.empty() || ownedHead.size() == numFaces);
		ASSERT(ownedNext.empty() ? ownedEdges.empty() : ownedNext.size() == numRef + ownedEdges.size());
		ASSERT(faceError.empty() || faceError.size() == numFaces);
		if (ownedHead.empty())
			ownedHead.assign(numFaces, math::NO_ID);
		if (ownedNext.empty())
			ownedNext.assign(numRef, math::NO_ID);
		if (faceError.empty())
			faceError.assign(numFaces, 0.f);
		faceSlot.resize(numFaces);
		std::iota(faceSlot.begin(), faceSlot.end(), 0u);
		bvh.emplace(reference);
		// the shortest piece of an edge that is still cut, the reach of a query
		// and a face to start the queries of each vertex from
		double edges = 0;
		std::vector<uint32_t> faceOf(numRef, math::NO_ID);
		for (size_t f = 0; f < reference.faces.size(); ++f) {
			const Face& face = reference.faces[f];
			for (int c = 0; c < 3; ++c) {
				edges += (reference.vertices[face[c]] - reference.vertices[face[(c + 1) % 3]]).norm();
				faceOf[face[c]] = static_cast<uint32_t>(f);
			}
		}
		shortest = reference.faces.empty() ? 0.f : static_cast<float>(edges / (3 * reference.faces.size())) * kShortestShare;
		float largest = 0;
		for (const float tolerance : refTolerance)
			largest = std::max(largest, tolerance);
		reach = std::sqrt(largest) * 1.001f + std::numeric_limits<float>::min();
		// the neighbors of each reference vertex, once each
		refStart.assign(numRef + 1, 0);
		for (const Face& face : reference.faces)
			for (int c = 0; c < 3; ++c)
				refStart[face[c] + 1] += 2;
		for (size_t r = 0; r < numRef; ++r)
			refStart[r + 1] += refStart[r];
		refNeighbors.resize(refStart[numRef]);
		{
			std::vector<uint32_t> next(refStart.begin(), refStart.end() - 1);
			for (const Face& face : reference.faces)
				for (int c = 0; c < 3; ++c) {
					refNeighbors[next[face[c]]++] = face[(c + 1) % 3];
					refNeighbors[next[face[c]]++] = face[(c + 2) % 3];
				}
			uint32_t kept = 0;
			for (size_t r = 0; r < numRef; ++r) {
				const auto first = refNeighbors.begin() + refStart[r], last = refNeighbors.begin() + next[r];
				std::sort(first, last);
				const uint32_t count = static_cast<uint32_t>(std::unique(first, last) - first);
				std::copy(first, first + count, refNeighbors.begin() + kept);
				refStart[r] = kept;
				kept += count;
			}
			refStart[numRef] = kept;
			refNeighbors.resize(kept);
		}
		hint.resize(numVertices);
		near.resize(numVertices);
		present.assign(numRef, 0);
		for (size_t v = 0; v < numVertices; ++v) {
			if (refIndex[v] != math::NO_ID)
				present[refIndex[v]] = 1;
			const bool known = refIndex[v] != math::NO_ID && faceOf[refIndex[v]] != math::NO_ID;
			hint[v] = known ? faceOf[refIndex[v]] : uint32_t(math::NO_ID);
			near[v] = known ? 0.f : -1.f;
		}
	}

	// tolerance of a vertex that has not moved
	float Tolerance(VIndex v) const { return refIndex[v] != math::NO_ID ? refTolerance[refIndex[v]] : 0.f; }

	// The collapse of v0-v1 into `p`: `keep` stays in place and takes `removed`,
	// or with keep == NO_ID both move. `source` is the endpoint the survivor
	// stands exactly on, if any. True when every reference vertex the changed
	// faces stand for stays within its tolerance of the new faces, and the new
	// faces within the tolerance of the reference; Commit() then records it.
	bool Check(VIndex v0, VIndex v1, VIndex keep, VIndex removed, VIndex source, const Vertex& p)
	{
		const std::vector<Vertex>& vertices = part.vertices;
		fan.clear();
		points.clear();
		fresh.clear();
		wings.clear();
		ratio = 0;
		leaving[0] = leaving[1] = math::NO_ID;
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
				entry.kept = !(has0 && has1);
				entry.error = 0;
				if (!entry.kept && mover != movers[0])
					continue; // the faces of the edge are listed once
				for (int c = 0; c < 3; ++c) {
					entry.ids[c] = face[c] == mover ? VIndex(math::NO_ID) : face[c];
					entry.corner[c] = face[c] == mover ? p : vertices[face[c]];
					if (!entry.kept && face[c] != v0 && face[c] != v1)
						wings.push_back(face[c]);
				}
				fan.push_back(entry);
			}
		}
		// input to output: what the changed faces stood for, and the endpoints
		// that leave their reference vertex
		for (uint32_t i = 0; i < fan.size(); ++i)
			for (uint32_t r = ownedHead[fan[i].slot]; r != math::NO_ID; r = ownedNext[r])
				points.push_back({r, i});
		for (const VIndex mover : movers)
			if (mover != math::NO_ID && mover != source && refIndex[mover] != math::NO_ID)
				points.push_back({refIndex[mover], math::NO_ID});
		const auto DistanceSq = [](const FanFace& face, const Vertex& q) {
			return math::DistanceBetweenTriangleAndPointSquared<Type>(face.corner[0], face.corner[1], face.corner[2], q, nullptr);
		};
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
		}
		const auto NoNearerSq = [](const FanFace& face, const Vertex& q) {
			const Vertex offset = q - face.center;
			const Type least = std::max(std::abs(offset.dot(face.normal)), offset.norm() - face.radius);
			return least > 0 ? least * least * Type(0.999) : Type(0);
		};
		for (Point& point : points) {
			const Vertex q = Position(point.ref);
			const float tolerance = SampleTolerance(point.ref);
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
			if (owner == math::NO_ID || !(best <= tolerance))
				return false;
			point.owner = owner;
			fan[owner].error = std::max(fan[owner].error, std::sqrt(best) + SampleSpent(point.ref));
			if (tolerance > 0)
				ratio = std::max(ratio, best / tolerance);
		}
		// Two ends within the tolerance say little about a reference edge that
		// is long against it, so its quarter points are samples too. An edge
		// between two vertices that are still in place is still an edge of the
		// output: the samples start when the first of its ends leaves, here, and
		// are held by a face from then on like a reference vertex.
		for (int m = 0; m < 2; ++m) {
			const VIndex mover = movers[m];
			if (mover == math::NO_ID || mover == source || refIndex[mover] == math::NO_ID)
				continue;
			const uint32_t r = refIndex[mover];
			leaving[m] = r;
			for (uint32_t n = refStart[r]; n < refStart[r + 1]; ++n) {
				const uint32_t other = refNeighbors[n];
				if (!present[other] || other == leaving[0])
					continue; // started when `other` left, or a moment ago
				const float tolerance = std::min(refTolerance[r], refTolerance[other]);
				for (uint32_t quarter = 1; quarter < 4; ++quarter) {
					const Vertex at = reference.vertices[r] + (reference.vertices[other] - reference.vertices[r]) * (static_cast<Type>(quarter) / Type(4));
					float best = std::numeric_limits<float>::max();
					uint32_t owner = math::NO_ID;
					for (uint32_t i = 0; i < fan.size() && (owner == math::NO_ID || !(best <= kOwnerShare * tolerance)); ++i) {
						if (!fan[i].kept || NoNearerSq(fan[i], at) >= best)
							continue;
						const float distanceSq = DistanceSq(fan[i], at);
						if (distanceSq < best) {
							best = distanceSq;
							owner = i;
						}
					}
					if (owner == math::NO_ID || !(best <= tolerance))
						return false;
					fan[owner].error = std::max(fan[owner].error, std::sqrt(best) + (refSpent.empty() ? 0.f : std::max(refSpent[r], refSpent[other])));
					if (tolerance > 0)
						ratio = std::max(ratio, best / tolerance);
					fresh.push_back({r, other, quarter, owner});
				}
			}
		}
		// Output to input. The distance to one triangle is convex along a
		// segment, and no distance changes faster than the point moves. So a
		// piece of a new edge is within the tolerance once both its ends are
		// nearest the same reference face, or within the tolerance of one face,
		// or close enough for their distances and its length to say so; any
		// other piece is cut in two, down to a length at which the collapse is
		// refused. Inside a new face the gap to a reference that continues under
		// it peaks at a vertex of one of the two surfaces or where their edges
		// cross, which the edges and the test above cover; where the reference
		// ends, a face may be tested itself, below.
		sampled = 0;
		// what is known about a vertex that stays where it is
		const auto VertexHit = [&](VIndex v, Hit& hit) {
			if (near[v] < 0) {
				if (!Query(vertices[v], hint[v], hit))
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
		};
		const auto SegmentWithin = [&](const Vertex& from, const Hit& hitFrom, const Vertex& to, const Hit& hitTo) {
			segments.clear();
			segments.push_back({from, to, hitFrom, hitTo});
			unsigned cuts = 0;
			while (!segments.empty()) {
				const Segment segment = segments.back();
				segments.pop_back();
				const Hit& hit0 = segment.hit0;
				const Hit& hit1 = segment.hit1;
				if (hit0.face == hit1.face)
					continue;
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
		};
		Hit hitSurvivor;
		if (source != math::NO_ID ? !VertexHit(source, hitSurvivor) : !Query(p, hint[v0] != math::NO_ID ? hint[v0] : hint[v1], hitSurvivor))
			return false;
		survivorHint = hitSurvivor.face;
		survivorNear = hitSurvivor.distance;
		neighbors.clear();
		for (const FanFace& entry : fan) {
			if (!entry.kept)
				continue;
			for (int c = 0; c < 3; ++c) {
				const VIndex neighbor = entry.ids[c];
				if (neighbor == math::NO_ID || std::find(neighbors.begin(), neighbors.end(), neighbor) != neighbors.end())
					continue;
				neighbors.push_back(neighbor);
				// with one endpoint in place, its edge to a wing is where it was
				if (keep != math::NO_ID && std::find(wings.begin(), wings.end(), neighbor) != wings.end())
					continue;
				Hit hitNeighbor;
				if (!VertexHit(neighbor, hitNeighbor) || !SegmentWithin(p, hitSurvivor, vertices[neighbor], hitNeighbor))
					return false;
			}
		}
		// Along an open edge the reference ends, and a new face there that is
		// turned against it may reach over the gap beyond, where nothing of the
		// reference is close and no sample of it speaks: such a face is tested
		// whole. The distance to one triangle is convex over a piece of the
		// face, so it lies under the plane through its values at the corners,
		// and the reference is no further than the lowest of the three planes
		// the corners' faces give. A piece is within the tolerance once that
		// says so, or once it is small enough for the distances at its corners
		// to; any other piece is cut in two.
		const bool survivorOpen = halfMesh.VIsBoundary(v0) || halfMesh.VIsBoundary(v1);
		const auto FaceWithin = [&](const FanFace& entry) {
			bool open = survivorOpen, turned = false;
			for (int c = 0; c < 3; ++c)
				open = open || (entry.ids[c] != math::NO_ID && halfMesh.VIsBoundary(entry.ids[c]));
			if (!open)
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
			if (!turned)
				return true;
			return PiecesWithin();
		};
		for (const FanFace& entry : fan)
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
		}
		for (const Fresh& sample : fresh) {
			const uint32_t slot = fan[sample.owner].slot;
			ownedNext.push_back(ownedHead[slot]);
			ownedHead[slot] = numRef + static_cast<uint32_t>(ownedEdges.size());
			ownedEdges.push_back({sample.ref, sample.other, sample.quarter});
		}
		for (const uint32_t r : leaving)
			if (r != math::NO_ID)
				present[r] = 0;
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
		part.maxRatio = std::max(part.maxRatio, ratio);
	}

	// the per-vertex rows follow the structure: `removed` left, the survivor is `vertexMoved`
	void Renumber(VIndex removed, VIndex vertexMoved)
	{
		SwapPop(refIndex, removed);
		SwapPop(hint, removed);
		SwapPop(near, removed);
		refIndex[vertexMoved] = survivorRef;
		hint[vertexMoved] = survivorHint;
		near[vertexMoved] = survivorNear;
	}

	// the per-face rows in the order of the faces that are left
	void Finish()
	{
		const size_t numFaces = faceSlot.size();
		std::vector<uint32_t> heads(numFaces), ids(numFaces);
		std::vector<float> errors(numFaces);
		for (size_t f = 0; f < numFaces; ++f) {
			heads[f] = ownedHead[faceSlot[f]];
			errors[f] = faceError[faceSlot[f]];
			ids[f] = part.faceId[faceSlot[f]];
		}
		ownedHead = std::move(heads);
		faceError = std::move(errors);
		part.faceId = std::move(ids);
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
	struct FanFace
	{
		uint32_t slot;
		bool kept; // false: a face of the edge, which the collapse removes
		VIndex ids[3]; // NO_ID at the corner that moves
		Vertex corner[3]; // after the collapse
		float error;
		// its plane and a sphere around it, after the collapse
		Vertex normal, center;
		Type radius;
	};
	struct Point
	{
		uint32_t ref; // a sample: a reference vertex or the middle of an edge
		uint32_t owner; // index into the fan
	};
	// a quarter point of a reference edge whose first end leaves with the candidate
	struct Fresh
	{
		uint32_t ref, other, quarter;
		uint32_t owner;
	};
	Vertex Position(uint32_t sample) const
	{
		if (sample < numRef)
			return reference.vertices[sample];
		const std::array<uint32_t, 3>& ends = ownedEdges[sample - numRef];
		return reference.vertices[ends[0]] + (reference.vertices[ends[1]] - reference.vertices[ends[0]]) * (static_cast<Type>(ends[2]) / Type(4));
	}
	float SampleTolerance(uint32_t sample) const
	{
		if (sample < numRef)
			return refTolerance[sample];
		const std::array<uint32_t, 3>& ends = ownedEdges[sample - numRef];
		return std::min(refTolerance[ends[0]], refTolerance[ends[1]]);
	}
	float SampleSpent(uint32_t sample) const
	{
		if (refSpent.empty())
			return 0.f;
		if (sample < numRef)
			return refSpent[sample];
		const std::array<uint32_t, 3>& ends = ownedEdges[sample - numRef];
		return std::max(refSpent[ends[0]], refSpent[ends[1]]);
	}
	// the nearest point of the reference to a sample
	struct Hit
	{
		float distance;
		uint32_t face;
		float toleranceSq; // the smallest of the face's vertices
	};
	// a distance measured from the output to a reference face
	void Record(float distance, uint32_t face, float toleranceSq)
	{
		const Face& corners = reference.faces[face];
		sampled = std::max(sampled, distance + (refSpent.empty() ? 0.f : std::max({refSpent[corners[0]], refSpent[corners[1]], refSpent[corners[2]]})));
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
	DecimatorPart& part;
	const HalfMesh& halfMesh;
	std::vector<uint32_t>& faceSlot;
	std::vector<float>& refTolerance;
	std::vector<float>& refSpent;
	std::vector<uint32_t>& refIndex;
	std::vector<uint32_t>& ownedHead;
	std::vector<uint32_t>& ownedNext;
	std::vector<std::array<uint32_t, 3>>& ownedEdges;
	std::vector<float>& faceError;
	Mesh reference;
	uint32_t numRef{0};
	// per reference vertex: a vertex of the part still sits on it
	std::vector<uint8_t> present;
	std::optional<TriangleBVH> bvh;
	// per vertex: the reference face nearest to it and its distance there, below
	// zero while not asked for yet
	std::vector<uint32_t> hint;
	std::vector<float> near;
	// a piece of an edge this short is not cut further; the reach of a query
	float shortest{0}, reach{0};
	// the candidate of the last Check()
	std::vector<FanFace> fan;
	std::vector<Point> points;
	std::vector<Fresh> fresh;
	uint32_t leaving[2]{math::NO_ID, math::NO_ID};
	std::vector<VIndex> wings, neighbors;
	std::vector<Segment> segments;
	std::vector<Piece> pieces;
	std::vector<uint32_t> refStart, refNeighbors; // the neighbors of each reference vertex
	float ratio{0};
	float sampled{0}; // the largest distance the last Check() measured from the output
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
	} else {
		halfMesh.faceMirror.values = &part.faceId;
	}
	std::vector<Quadric>& quadrics = part.quadrics;
	std::vector<Quadric>& lines = part.lines;
	if (quadrics.empty())
		BuildQuadrics(halfMesh, vertices, quadrics, lines, part.regularize);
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
		// the distance bound is tested when the edge is popped
		candidate.valid = distanceBound || WithinBound(planes, regularized ? static_cast<EdgeCost>(planes * candidate.point) : candidate.cost, bound);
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
		double worstOld = -1, worstNew = -1;
		const VIndex movers[2] = {candidate.keep == math::NO_ID ? v0 : candidate.removed, candidate.keep == math::NO_ID ? v1 : math::NO_ID};
		for (const VIndex mover : movers) {
			if (mover == math::NO_ID)
				continue;
			for (const FIndex iF : halfMesh.VAdjacentFaces(mover)) {
				const Face face = halfMesh.F(iF);
				const bool has0 = face[0] == v0 || face[1] == v0 || face[2] == v0;
				const bool has1 = face[0] == v1 || face[1] == v1 || face[2] == v1;
				const Vector a = vertices[face[0]].cast<double>(), b = vertices[face[1]].cast<double>(), c = vertices[face[2]].cast<double>();
				if (has0 && has1) {
					if (mover == v0 || candidate.keep != math::NO_ID)
						worstOld = std::max(worstOld, MaxCornerCos(a, b, c));
					continue; // the collapse removes it
				}
				worstOld = std::max(worstOld, MaxCornerCos(a, b, c));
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
		return !(worstNew > cosMinAngle && worstNew > worstOld);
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
		const Quadric quadric = quadrics[iV0] + quadrics[iV1];
		// the same solve as when the edge was costed: nothing it reads has changed
		Candidate candidate = Evaluate(iE, iV0, iV1, quadric);
		Vertex p = candidate.keep != math::NO_ID ? vertices[candidate.keep] : Vertex(candidate.point.cast<Type>());
		// The normal-change guard is the fold test; without it the structure's own
		// test stands in, which also refuses very unequal neighbors and with them
		// the collapse that would remove a needle.
		const bool foldGuarded = cosNormalChange > -2;
		const auto ShapeFits = [&](const Candidate& tried, const Vertex& at) {
			return (foldGuarded || halfMesh.EIsCollapseValidGeometrically(iE, at, vertices)) && (!guarded || GuardsPass(tried, iV0, iV1, at));
		};
		// under the distance bound two vertices that cannot merge at their optimal
		// point may still merge at one of them
		const bool endsToTry = distanceBound && candidate.valid && candidate.keep == math::NO_ID;
		const bool fits = candidate.valid && ShapeFits(candidate, p);
		if (!fits && !endsToTry) {
			queue.pop();
			continue;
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
		if (distanceBound && !(fits && distanceBound->Check(iV0, iV1, candidate.keep, candidate.removed, source, p))) {
			bool found = false;
			if (endsToTry) {
				// the end with the lower error first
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
			if (!found) {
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
			distanceBound->Renumber(removed, vertexMoved);
		SwapPop(part.vertexId, removed);
		SwapPop(part.moved, removed);
		if (!frozen.empty())
			SwapPop(frozen, removed);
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
