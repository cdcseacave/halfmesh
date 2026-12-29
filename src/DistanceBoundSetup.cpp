/*
* DistanceBoundSetup.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The record of a part that comes without one, or without all of it, found
// before the first collapse: with no fan, every face is one a collapse leaves as
// it is.

#include "DistanceBound.h"

#include <cmath>
#include <limits>

namespace halfmesh {
namespace detail {

// faces a reference vertex is taken downhill over before the tree is asked
static constexpr unsigned kMostDownhill = 16;
// Adopt(), in `holder`: a reference vertex that found no face
static constexpr uint32_t kUnheld = math::NO_ID - 1;
// a piece of an edge no longer than this share of the tolerance is not cut
// further to find where the part ends under it
static constexpr float kSmallestSpan = 1.f / 16;
// and neither is one no longer than this share of the edge
static constexpr float kSmallestShare = 1.f / 4096;
// of the squared tolerance, what is as good as nothing
static constexpr float kLeastShare = 1e-4f;

// the part as a surface to search, set up once something asks for it
struct DistanceBound::PartSurface
{
	Mesh mesh;
	std::optional<TriangleBVH> tree;

	const TriangleBVH& Tree(const DecimatorPart& part)
	{
		if (!tree) {
			mesh.vertices = part.vertices;
			mesh.faces = part.faces;
			tree.emplace(mesh, 4u, TriangleBVH::Split::Morton);
		}
		return *tree;
	}
	// how far a face is looked for, for a squared tolerance: a little over it,
	// the distance itself being compared after
	static float Within(float toleranceSq) { return std::min(std::sqrt(toleranceSq) * 1.001f + std::numeric_limits<float>::min(), std::numeric_limits<float>::max()); }
};

struct DistanceBound::Adoption
{
	std::vector<uint32_t>& offending;
	std::vector<uint8_t> blamed; // per reference vertex: is in `offending`
	PartSurface surface;
	// per vertex: the reference there, how far, and whether that is too far
	std::vector<Hit> hits;
	std::vector<float> vertexError;
	std::vector<uint8_t> vertexOut;
	// Where a walk took a reference edge over an edge of the part, the point of
	// that edge there is as close to the two triangles of the reference edge.
	struct Passing
	{
		uint32_t edge; // of the part: its even half-edge, which `along` runs with
		Type along;
		float gap;
		uint32_t face[2]; // of the reference; NO_ID: none on that side
	};
	std::vector<Passing> passings; // in the order of the edges and along them

	void Blame(uint32_t r)
	{
		if (!blamed[r]) {
			blamed[r] = 1;
			offending.push_back(r);
		}
	}
};

void DistanceBound::ForgetCandidate()
{
	++checkId;
	fan.clear();
	beyond.clear();
	measured = Measure{};
}

bool DistanceBound::Adopt(std::vector<uint32_t>& offending)
{
	ASSERT(!part.shared);
	through.Reset(part.faces.size());
	ForgetCandidate();
	Adoption run{offending, std::vector<uint8_t>(holder.size(), 0), {}, {}, {}, {}, {}};
	AdoptVertices(run);
	MeasureVertices(run);
	AdoptEdges(run);
	MeasureEdges(run);
	MeasureFaces(run);
	RaiseTo(part.maxRatio, measured.ratio);
	// and the reference vertices next to those named: what is wrong at a place
	// is wrong with the faces around it
	for (size_t i = 0, count = offending.size(); i < count; ++i)
		for (const uint32_t face : reference.facesAt[offending[i]])
			for (int c = 0; c < 3; ++c)
				run.Blame(reference.mesh.faces[face][c]);
	return offending.empty();
}

// Reference to part, the vertices: outward from those a vertex of the part sits
// on, each starting at the face of a neighbor that has one.
void DistanceBound::AdoptVertices(Adoption& run)
{
	const uint32_t numRef = static_cast<uint32_t>(holder.size());
	const auto FaceAt = [&](uint32_t r) {
		if (holder[r] == kUnheld)
			return FIndex(math::NO_ID);
		if (!(holder[r] & kOnVertex))
			return FIndex(slotFace[holder[r]]);
		for (const FIndex iF : halfMesh.VAdjacentFaces(holder[r] & ~kOnVertex))
			return iF;
		return FIndex(math::NO_ID);
	};
	std::vector<uint32_t> queue;
	queue.reserve(numRef);
	for (uint32_t r = 0; r < numRef; ++r)
		if (holder[r] != kOutside)
			queue.push_back(r);
	for (size_t next = 0; next < queue.size(); ++next) {
		const uint32_t r = queue[next];
		const FIndex from = FaceAt(r);
		for (const uint32_t face : reference.facesAt[r])
			for (int c = 0; c < 3; ++c) {
				const uint32_t other = reference.mesh.faces[face][c];
				if (holder[other] == kOutside) {
					AdoptVertex(run, other, from);
					queue.push_back(other);
				}
			}
	}
	// what no vertex of the part leads to
	for (uint32_t r = 0; r < numRef; ++r)
		if (holder[r] == kOutside && !reference.facesAt[r].empty())
			AdoptVertex(run, r, math::NO_ID);
	std::replace(holder.begin(), holder.end(), uint32_t(kUnheld), uint32_t(kOutside));
}

// Gives a reference vertex to a face within its tolerance: from the face `from`
// downhill over the faces next to it, and where that does not end within the
// tolerance, the nearest face of all.
void DistanceBound::AdoptVertex(Adoption& run, uint32_t r, FIndex from)
{
	const Vertex& q = reference.mesh.vertices[r];
	const float tolerance = reference.tolerance[r];
	const auto ToFaceSq = [&](FIndex iF) { return PartDistanceSq(iF, q); };
	FIndex at = from;
	float best = std::numeric_limits<float>::max();
	if (at != math::NO_ID) {
		best = ToFaceSq(at);
		for (unsigned step = 0; step < kMostDownhill; ++step) {
			FIndex better = math::NO_ID;
			for (int c = 0; c < 3; ++c) {
				const HIndex twin = halfMesh.HeTwin(halfMesh.FHalfEdgeNth(at, c));
				if (halfMesh.HeIsBoundary(twin))
					continue;
				const float distanceSq = ToFaceSq(halfMesh.HeFace(twin));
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
		const TriangleBVH::NearestNeighbor nearest = run.surface.Tree(part).NearestPoint(q, PartSurface::Within(tolerance));
		if (nearest.IsValid()) {
			at = nearest.idxFace;
			best = ToFaceSq(at);
		}
	}
	if (at == math::NO_ID || !(best <= tolerance)) {
		run.Blame(r);
		holder[r] = kUnheld;
		return;
	}
	Hold(faceSlot[at], r);
	Stand(faceSlot[at], std::sqrt(best), tolerance);
	measured.RaiseRatio(best, tolerance);
}

// Part to reference, the vertices.
void DistanceBound::MeasureVertices(Adoption& run)
{
	const VIndex numVertices = static_cast<VIndex>(part.vertices.size());
	run.hits.resize(numVertices);
	run.vertexError.assign(numVertices, 0.f);
	run.vertexOut.assign(numVertices, 0);
	for (VIndex v = 0; v < numVertices; ++v) {
		Measure vertex;
		if (VertexHit(v, run.hits[v], vertex)) {
			run.vertexError[v] = vertex.most;
			measured.Join(vertex);
		} else {
			run.vertexOut[v] = 1;
			BlameAround(run, v);
		}
	}
}

// Reference to part, the edges, each once.
void DistanceBound::AdoptEdges(Adoption& run)
{
	WalkNotes notes;
	for (uint32_t face = 0; face < reference.mesh.faces.size(); ++face)
		for (int c = 0; c < 3; ++c) {
			uint32_t ra = reference.mesh.faces[face][c], rb = reference.mesh.faces[face][(c + 1) % 3];
			if (holder[ra] == kOutside || holder[rb] == kOutside || !reference.IsFirstSide(face, c))
				continue;
			// from a face that holds an end
			if (holder[ra] & kOnVertex)
				std::swap(ra, rb);
			const bool followed = FollowOnce(ra, rb, notes);
			if (!notes.steps.empty()) {
				const uint32_t opposite = reference.Opposite(face, c);
				for (const Crossed& step : notes.steps)
					run.passings.push_back({step.edge >> 1, step.edge & 1 ? Type(1) - step.along : step.along, step.gap, {face, opposite}});
			}
			if (!followed && !HoldInPieces(run.surface, ra, rb, true)) {
				run.Blame(ra);
				run.Blame(rb);
			}
		}
	std::sort(run.passings.begin(), run.passings.end(), [](const Adoption::Passing& a, const Adoption::Passing& b) { return a.edge != b.edge ? a.edge < b.edge : a.along < b.along; });
}

// A reference edge before any collapse, from `ra`, which the part holds: by a
// face, or by a vertex when that is all there is. Puts it on record at the faces
// between its ends; false when it is not followed to its end.
bool DistanceBound::FollowOnce(uint32_t ra, uint32_t rb, WalkNotes& notes)
{
	const bool followed = Follow(ra, rb, notes);
	StandBeyond();
	if (followed)
		for (const uint32_t slot : between)
			AddThrough(slot, ra, rb);
	return followed;
}

bool DistanceBound::Follow(uint32_t ra, uint32_t rb, WalkNotes& notes)
{
	between.clear();
	notes.steps.clear();
	notes.exit = kNoExit;
	const uint32_t from = holder[ra], to = holder[rb];
	bool followed = false;
	if (from & kOnVertex) {
		// an edge of the part passes over no face, and one that leaves at the
		// frozen outline lies in faces that are not the part's
		const VIndex va = from & ~kOnVertex;
		if (to == kOutside) {
			followed = Frozen(va);
		} else {
			for (const VIndex neighbor : halfMesh.VAdjacentVertices(va))
				followed = followed || neighbor == (to & ~kOnVertex);
		}
		if (followed)
			return true;
	} else if (from == to) {
		return true;
	}
	Cut none{};
	return WalkFromHolder(ra, rb, none, &notes) || (!((from | to) & kOnVertex) && WalkFromHolder(rb, ra, none, &notes));
}

// whether the middle of a segment is one: between neighboring floats there is none
static bool Between(const HalfMesh::Vertex& middle, const HalfMesh::Vertex& x0, const HalfMesh::Vertex& x1)
{
	return middle != x0 && middle != x1;
}

// How far a segment is at most from a mesh, or `known` when that is more: a point of
// it is no further than the nearer end is, and the way there, so it is cut until
// that tells. The distance is no more than `most`.
static float DistanceToMesh(const TriangleBVH& mesh, const HalfMesh::Vertex& x0, const HalfMesh::Vertex& x1, float known, float most)
{
	struct Piece
	{
		HalfMesh::Vertex x0, x1;
		float distance0, distance1;
	};
	const auto Distance = [&](const HalfMesh::Vertex& x) { return std::min(most, mesh.NearestPoint(x, most).dist); };
	const float smallest = kSmallestSpan / 4 * most;
	std::vector<Piece> pieces{{x0, x1, Distance(x0), Distance(x1)}};
	while (!pieces.empty()) {
		const Piece piece = pieces.back();
		pieces.pop_back();
		const float length = (piece.x1 - piece.x0).norm(), reached = std::max(piece.distance0, piece.distance1) + length / 2;
		const HalfMesh::Vertex middle = (piece.x0 + piece.x1) / HalfMesh::Type(2);
		if (reached <= known || length <= smallest || !Between(middle, piece.x0, piece.x1)) {
			known = std::max(known, reached);
			continue;
		}
		const float distance = Distance(middle);
		pieces.push_back({piece.x0, middle, piece.distance0, distance});
		pieces.push_back({middle, piece.x1, distance, piece.distance1});
	}
	return std::min(known, most);
}

// An edge the walk does not follow to its end, against the faces themselves: a
// piece of it lies within the tolerance of a face that both its ends are within
// the tolerance of, and any other piece is cut in two. The edge goes on record at
// each face that holds a piece.
// `all`: every point has to be within the tolerance of some face, and the search
// ends at the first that is not. Else what is beyond it is passed over.
bool DistanceBound::HoldInPieces(PartSurface& surface, uint32_t ra, uint32_t rb, bool all, const TriangleBVH* mesh)
{
	constexpr float kNowhere = std::numeric_limits<float>::infinity();
	struct Span
	{
		Vertex x0, x1;
		FIndex face0, face1; // the nearest to its ends, NO_ID: none in reach
		float distance0, distance1;
	};
	const float toleranceSq = std::min(reference.tolerance[ra], reference.tolerance[rb]);
	if (!(toleranceSq > 0))
		return false;
	const float tolerance = std::sqrt(toleranceSq), within = PartSurface::Within(toleranceSq), known = tolerance * std::sqrt(measured.ratio);
	const TriangleBVH& tree = surface.Tree(part);
	const auto ToFace = [&](FIndex iF, const Vertex& x) { return iF == math::NO_ID ? kNowhere : std::sqrt(PartDistanceSq(iF, x)); };
	const auto Holds = [&](const Span& span, FIndex iF, float distance) {
		AddThrough(faceSlot[iF], ra, rb);
		Stand(faceSlot[iF], distance, toleranceSq);
		// what would raise the ratio may have a nearer face beyond the part
		if (mesh && distance * distance > measured.ratio * toleranceSq)
			distance = DistanceToMesh(*mesh, span.x0, span.x1, std::sqrt(measured.ratio * toleranceSq), distance);
		measured.RaiseRatio(distance * distance, toleranceSq);
	};
	const Vertex& xa = reference.mesh.vertices[ra];
	const Vertex& xb = reference.mesh.vertices[rb];
	const auto Nearest = [&](const Vertex& x, float reach, FIndex hint) {
		const TriangleBVH::NearestNeighbor nearest = tree.NearestPoint(x, reach, hint);
		return nearest.IsValid() ? nearest.idxFace : FIndex(math::NO_ID);
	};
	const FIndex at0 = Nearest(xa, within, math::NO_ID), at1 = Nearest(xb, within, math::NO_ID);
	const float smallest = std::max(kSmallestSpan * tolerance, kSmallestShare * (xb - xa).norm());
	std::vector<Span> spans{{xa, xb, at0, at1, ToFace(at0, xa), ToFace(at1, xb)}};
	unsigned cuts = 0;
	bool whole = true;
	while (!spans.empty()) {
		const Span span = spans.back();
		spans.pop_back();
		const bool held0 = span.distance0 <= tolerance, held1 = span.distance1 <= tolerance;
		const float length = (span.x1 - span.x0).norm();
		// (what is only passed over is also reported: as near as is known of it)
		const float near = all ? tolerance : std::max({std::min(known, tolerance), span.distance0, span.distance1});
		if (held0 && held1) {
			if (span.face0 == span.face1) {
				Holds(span, span.face0, std::max(span.distance0, span.distance1));
				continue;
			}
			const float across0 = ToFace(span.face0, span.x1);
			if (across0 <= near) {
				Holds(span, span.face0, std::max(span.distance0, across0));
				continue;
			}
			const float across1 = ToFace(span.face1, span.x0);
			if (across1 <= near) {
				Holds(span, span.face1, std::max(span.distance1, across1));
				continue;
			}
			const float reachable = (span.distance0 + span.distance1 + length) / 2;
			if (reachable <= near) {
				Holds(span, span.face0, reachable);
				Holds(span, span.face1, reachable);
				continue;
			}
		} else {
			whole = false;
		}
		if (all && (!whole || ++cuts > kMostCuts))
			return false;
		const Vertex middle = (span.x0 + span.x1) / Type(2);
		if (!all && (!(length > smallest) || !Between(middle, span.x0, span.x1))) {
			whole = false;
			if (held0)
				Holds(span, span.face0, span.distance0);
			if (held1)
				Holds(span, span.face1, span.distance1);
			continue;
		}
		// (no face this near the middle: none is within the tolerance of the span)
		const FIndex at = Nearest(middle, all ? within : within + length / 2, span.face0);
		if (at == math::NO_ID) {
			whole = false;
			continue;
		}
		const float distance = ToFace(at, middle);
		spans.push_back({span.x0, middle, span.face0, at, span.distance0, distance});
		spans.push_back({middle, span.x1, at, span.face1, distance, span.distance1});
	}
	return whole;
}

// Part to reference, the edges, each once.
void DistanceBound::MeasureEdges(Adoption& run)
{
	for (FIndex iF = 0; iF < static_cast<FIndex>(part.faces.size()); ++iF)
		for (int c = 0; c < 3; ++c) {
			const HIndex side = halfMesh.FHalfEdgeNth(iF, c), twin = halfMesh.HeTwin(side);
			const bool open = halfMesh.HeIsBoundary(twin);
			if (!open && (side & 1))
				continue;
			const HIndex edge = side & ~HIndex(1);
			const VIndex a = halfMesh.HeVertex(edge), b = halfMesh.HeVertex(edge ^ 1);
			if (run.vertexOut[a] || run.vertexOut[b])
				continue;
			Measure along;
			if (!MeasureEdge(run, edge, along)) {
				BlameAround(run, a);
				BlameAround(run, b);
				continue;
			}
			Stand(faceSlot[iF], along.most, along.least);
			if (!open)
				Stand(faceSlot[halfMesh.HeFace(twin)], along.most, along.least);
			measured.Join(along);
		}
}

// One edge of the part. One that runs along a reference edge lies on the
// reference; any other from one end to the other through the points where
// reference edges were taken over it, as CertifySpoke() does it.
bool DistanceBound::MeasureEdge(const Adoption& run, HIndex edge, Measure& measure)
{
	const VIndex a = halfMesh.HeVertex(edge), b = halfMesh.HeVertex(edge ^ 1);
	const uint32_t ra = refIndex[a], rb = refIndex[b];
	if (ra != math::NO_ID && rb != math::NO_ID)
		for (const uint32_t face : reference.facesAt[ra])
			if (reference.HasCorner(face, rb)) {
				measure.least = reference.ToleranceSq(face);
				return true;
			}
	const Vertex& xa = part.vertices[a];
	const Vertex& xb = part.vertices[b];
	Stop last(0, run.hits[a]);
	bool atStart = true;
	const auto Reach = [&](const Stop& stop, bool atEnd) {
		return OnSameFace(last, stop, measure) || (atStart && ra != math::NO_ID && OnCorner(stop, ra, measure)) || (atEnd && rb != math::NO_ID && OnCorner(last, rb, measure)) || SegmentWithin(xa + (xb - xa) * last.along, last.hit[0], xa + (xb - xa) * stop.along, stop.hit[0], measure);
	};
	const uint32_t key = edge >> 1;
	auto at = std::lower_bound(run.passings.begin(), run.passings.end(), key, [](const Adoption::Passing& one, uint32_t edge) { return one.edge < edge; });
	while (at != run.passings.end() && at->edge == key) {
		Stop stop(at->along);
		for (; at != run.passings.end() && at->edge == key && at->along == stop.along; ++at)
			for (const uint32_t face : at->face) {
				if (face == math::NO_ID)
					continue;
				const float toleranceSq = reference.ToleranceSq(face);
				if (at->gap * at->gap <= toleranceSq)
					stop.Add({at->gap, face, toleranceSq});
			}
		if (stop.count == 0)
			continue;
		if (!Reach(stop, false))
			return false;
		last = stop;
		atStart = false;
	}
	return Reach(Stop(1, run.hits[b]), true);
}

// Part to reference, the inside of the faces.
void DistanceBound::MeasureFaces(Adoption& run)
{
	for (FIndex iF = 0; iF < static_cast<FIndex>(part.faces.size()); ++iF) {
		const Face face = halfMesh.F(iF);
		const uint32_t slot = faceSlot[iF];
		if (run.vertexOut[face[0]] || run.vertexOut[face[1]] || run.vertexOut[face[2]])
			continue;
		for (int c = 0; c < 3; ++c)
			Stand(slot, run.vertexError[face[c]], run.hits[face[c]].toleranceSq);
		Measure inside;
		if (MeasureFace(run, iF, inside)) {
			Stand(slot, inside.most, inside.least);
			measured.Join(inside);
			continue;
		}
		BlameFace(run, iF);
		for (int c = 0; c < 3; ++c)
			BlameAround(run, face[c]);
	}
}

// One face, as CertifyFace() tests it, with the faces across its edges for those
// around it.
bool DistanceBound::MeasureFace(const Adoption& run, FIndex iF, Measure& measure)
{
	const std::vector<Vertex>& vertices = part.vertices;
	const Face face = halfMesh.F(iF);
	const uint32_t slot = faceSlot[iF];
	if (!part.options.wholeFaces && !Open(face[0]) && !Open(face[1]) && !Open(face[2]))
		return true;
	pieces.resize(1);
	for (int c = 0; c < 3; ++c) {
		pieces[0].x[c] = vertices[face[c]];
		pieces[0].hit[c] = run.hits[face[c]];
	}
	if (part.options.wholeFaces) {
		seeds.clear();
		for (uint32_t r = ownedHead[slot]; r != math::NO_ID; r = ownedNext[r])
			seeds.push_back(r);
		return WholeWithin(faceError[slot], least[slot], faceError[slot], measure);
	}
	const Vertex normal = (vertices[face[1]] - vertices[face[0]]).cross(vertices[face[2]] - vertices[face[0]]);
	const Type length = normal.norm();
	const Vertex unit = length > 0 ? Vertex(normal / length) : Vertex(Vertex::Zero());
	if (!Turned(unit))
		return true;
	bool ends = false;
	for (uint32_t r = ownedHead[slot]; r != math::NO_ID && !ends; r = ownedNext[r])
		ends = reference.OnOpenEdge(r);
	for (const EdgeLists::Edge& edge : through[slot])
		ends = ends || (reference.OnOpenEdge(edge.ra) && reference.OnOpenEdge(edge.rb));
	for (int c = 0; c < 3 && !ends; ++c) {
		Side beside;
		if (Across(halfMesh.FHalfEdgeNth(iF, c), beside))
			for (uint32_t r = ownedHead[beside.slot]; r != math::NO_ID && !ends; r = ownedNext[r])
				ends = Over(pieces[0].x, unit, reference.mesh.vertices[r]) && reference.OnOpenEdge(r);
	}
	return TurnedWithin(ends, measure);
}

// the reference vertices at a face, and those at a vertex
void DistanceBound::BlameFace(Adoption& run, FIndex iF) const
{
	const Face face = halfMesh.F(iF);
	for (int c = 0; c < 3; ++c)
		if (refIndex[face[c]] != math::NO_ID)
			run.Blame(refIndex[face[c]]);
	for (uint32_t r = ownedHead[faceSlot[iF]]; r != math::NO_ID; r = ownedNext[r])
		run.Blame(r);
}

void DistanceBound::BlameAround(Adoption& run, VIndex v) const
{
	for (const FIndex iF : halfMesh.VAdjacentFaces(v))
		BlameFace(run, iF);
	const TriangleBVH::NearestNeighbor nearest = reference.Nearest(part.vertices[v]);
	if (nearest.IsValid())
		for (int c = 0; c < 3; ++c)
			run.Blame(reference.mesh.faces[nearest.idxFace][c]);
}

void DistanceBound::RecordEdges(const TriangleBVH* mesh)
{
	ForgetCandidate();
	measured.ratio = part.maxRatio;
	PartSurface surface;
	WalkNotes notes;
	for (uint32_t face = 0; face < reference.mesh.faces.size(); ++face)
		for (int c = 0; c < 3; ++c) {
			uint32_t ra = reference.mesh.faces[face][c], rb = reference.mesh.faces[face][(c + 1) % 3];
			if (!reference.IsFirstSide(face, c))
				continue;
			// from an end the part holds, a face before a vertex
			if (holder[ra] == kOutside || ((holder[ra] & kOnVertex) && !(holder[rb] & kOnVertex)))
				std::swap(ra, rb);
			// Any walk within the tolerance shows that an edge is, but not how
			// near it is, which is reported: it is asked to be as near as
			// something is known to be far already. One that is not is held in
			// pieces, each by the face nearest to it, and only asked where it
			// leaves.
			notes.share = std::clamp(measured.ratio, kLeastShare, 1.f);
			if (holder[ra] == kOutside || !FollowOnce(ra, rb, notes)) {
				HoldInPieces(surface, ra, rb, false, mesh);
				if (holder[ra] == kOutside || holder[rb] != kOutside)
					continue;
				const Measure before = measured;
				notes.share = 1;
				if (!Follow(ra, rb, notes))
					notes.exit = kNoExit;
				measured = before;
				beyond.clear();
			}
			if (notes.exit != kNoExit)
				exits.emplace(EdgeKey(part.RefName(ra), part.RefName(rb)), notes.exit);
		}
	RaiseTo(part.maxRatio, measured.ratio);
#ifdef HALFMESH_TEST_HOOKS
	part.counters.numOutlineExits = exits.size();
#endif
}

} // namespace detail
} // namespace halfmesh
