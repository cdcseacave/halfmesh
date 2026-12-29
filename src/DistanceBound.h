/*
* DistanceBound.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The distance bound of the collapse loop: whether a collapse keeps the part
// and its reference surface within the tolerance of each other, and the record
// that lets each collapse be measured at the faces it changes alone.
// Library-internal header. The class is large and has a file per concern:
//   DistanceBound.cpp      - the test of one collapse, and keeping the record
//   DistanceBoundEdges.cpp - reference edges followed over the faces
//   DistanceBoundFaces.cpp - faces shown within the tolerance all over
//   DistanceBoundSetup.cpp - the record of a part that comes without one
#pragma once

#include "Collapse.h"
#include "Decimator.h"
#include "DistanceReference.h"

#include <unordered_map>
#include <utility>

namespace halfmesh {
namespace detail {

template <typename T>
void RaiseTo(T& value, T least) { value = std::max(value, least); }
template <typename T>
void LowerTo(T& value, T most) { value = std::min(value, most); }

template <typename T>
void SwapPop(std::vector<T>& values, size_t index)
{
	values[index] = values.back();
	values.pop_back();
}

// The record. At any time between two collapses,
// - each reference vertex is held once: by the vertex of the part that sits on
//   it, or by a face within its tolerance of it (`holder`; the lists of the
//   faces are `ownedHead` and `ownedNext`);
// - each reference edge is held from end to end: the distance to one face is
//   convex, so a face within the tolerance of two points of the edge holds what
//   lies between them. The faces at its ends hold a piece each, and a face it
//   passes over between those has it on record (`through`);
// - `faceError` is the largest distance measured at each face, and `least` the
//   smallest squared tolerance among what the face stands for.
// So a collapse is measured by the reference vertices the changed faces hold,
// the reference edges at those and on record at those faces, and by its new
// edges against the reference. What Check() finds is written by Commit().
//
// One exception: an end held by nobody in the part is beyond the outline of a
// piece, where the edge is handed over (Handover). An edge that was not followed
// to its end before the first collapse is on record at every face that holds a
// piece of it, and a collapse that changes one has to follow it.
//
// Faces are named by their slot, the index they had on entry, which the
// half-edge structure keeps in `faceSlot` through its renumbering.
class DistanceBound
{
	public:
	typedef HalfMesh::Type Type;
	typedef HalfMesh::Vertex Vertex;
	typedef HalfMesh::Face Face;
	typedef HalfMesh::VIndex VIndex;
	typedef HalfMesh::FIndex FIndex;
	typedef HalfMesh::HIndex HIndex;

	DistanceBound(DecimatorPart& part, const HalfMesh& halfMesh, std::vector<uint32_t>& faceSlot);

	// tolerance of a vertex that has not moved, squared
	float Tolerance(VIndex v) const { return refIndex[v] != math::NO_ID ? reference.tolerance[refIndex[v]] : 0.f; }

	// Whether the reference around the faces a collapse changes stays within its
	// tolerance of the new faces, and these within the tolerance of the
	// reference. Commit() then records it, before the structure changes, and
	// Renumber() follows the structure once it has: `removed` left and the last
	// vertex took its index, the survivor is `survivor`, and the last faces took
	// the indices of those that went.
	bool Check(const Collapse& collapse);
	void Commit();
	void Renumber(VIndex removed, VIndex survivor, const HalfMesh::RemovedData& removedData);

	// A part that comes with nothing on record, DecimatorPart::Record::None: gives
	// each reference vertex without a vertex on it to the nearest face, and
	// measures the whole part the way Check() measures a fan. False when
	// something is not shown within its tolerance: `offending` then lists the
	// reference vertices around each such place.
	bool Adopt(std::vector<uint32_t>& offending);
	// A part that comes with its lists alone, DecimatorPart::Record::Vertices: each
	// reference edge is followed once and goes on record. Refuses nothing. `mesh` is what
	// the part is a piece of, where what is nearest to an edge may be a face beyond
	// the part; null for a part that is the whole.
	void RecordEdges(const TriangleBVH* mesh = nullptr);
	OutlineExits TakeExits() { return std::move(exits); }

	// the per-face rows of the part in the order of the faces that are left
	void Finish();

#ifdef HALFMESH_TEST_HOOKS
	bool TriangleWithinForTest(const Vertex corners[3]);
#endif

	private:
	// in `holder`: nobody in this part; has the bit of kOnVertex
	static constexpr uint32_t kOutside = math::NO_ID;
	// one new edge is cut no more often than this, and one new face likewise
	static constexpr unsigned kMostCuts = 512;
	// places for the reference edges of one candidate, as a bit count
	static constexpr unsigned kCutBits = 10;
	// new edges one reference edge is noted to cross
	static constexpr unsigned kMostCrossings = 3;
	// reference faces known at one point of a new edge
	static constexpr unsigned kMostFaces = 6;

	// A face something of the reference is measured against: one of the new fan,
	// as it is after the collapse, or one the collapse leaves as it is.
	struct Cover
	{
		uint32_t fanIndex; // NO_ID: not of the fan
		uint32_t slot;
		FIndex face;
		VIndex name[3]; // the vertex at each corner
		uint32_t spoke[3]; // the new edge that ends at the corner, by its place in `neighbors`
		Vertex corner[3];
	};
	struct FanFace : Cover
	{
		bool kept; // false: a face of the edge, which the collapse removes
		VIndex ids[3]; // NO_ID at the corner that moves
		float error;
		// its plane and a sphere around it
		Vertex normal, center;
		Type radius;
	};
	struct Point
	{
		uint32_t ref; // a reference vertex
		uint32_t owner; // index into the fan
	};
	// What was measured of something: the largest distance, the smallest tolerance
	// it was held against, squared, and the largest squared ratio of the two.
	struct Measure
	{
		float most{0}, least{std::numeric_limits<float>::max()}, ratio{0};

		void Record(float distance, float toleranceSq)
		{
			RaiseTo(most, distance);
			Against(distance * distance, toleranceSq);
		}
		// one whose distance is on record elsewhere
		void Against(float distanceSq, float toleranceSq)
		{
			LowerTo(least, toleranceSq);
			RaiseRatio(distanceSq, toleranceSq);
		}
		void RaiseRatio(float distanceSq, float toleranceSq)
		{
			if (toleranceSq > 0)
				RaiseTo(ratio, distanceSq / toleranceSq);
		}
		void Join(const Measure& other)
		{
			RaiseTo(most, other.most);
			JoinLimits(other);
		}
		void JoinLimits(const Measure& other)
		{
			LowerTo(least, other.least);
			RaiseTo(ratio, other.ratio);
		}
	};
	// the nearest point of the reference to a point of the part
	struct Hit
	{
		float distance;
		uint32_t face;
		float toleranceSq; // DistanceReference::ToleranceSq() of the face
	};
	// A point of a new edge, by its share of the way from the survivor, next to
	// which a side of a reference triangle was cut: the triangle and how close.
	struct Crossing
	{
		uint32_t spoke, next;
		Type along;
		Hit hit;
	};
	// a point of an edge of the part with the reference known there, on a few faces
	struct Stop
	{
		Type along;
		unsigned count{0};
		Hit hit[kMostFaces];
		explicit Stop(Type along) :
		    along(along) {}
		Stop(Type along, const Hit& one) :
		    along(along), count(1) { hit[0] = one; }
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
	// a face next to another, and the half-edge of it along the edge they share
	struct Side
	{
		FIndex face;
		uint32_t slot;
		HIndex twin;
	};
	// Where a reference edge from an end held in the piece to one held beyond it
	// is handed over: at an edge of the outline, no further from it than the face
	// beyond stood for already, or at a point of the reference edge itself, or
	// nowhere; see DecimatorPart::outlineEdges. Where the reference goes on beyond
	// the outline of the caller's mesh, and nobody holds the far end, it is the edge
	// of the outline the reference edge left by before the first collapse, `exit`:
	// the outline stays, so what lies beyond is asked for no more of the edge than
	// then.
	static constexpr uint64_t kNoExit = ~uint64_t(0);
	struct Handover
	{
		uint32_t edge{math::NO_ID}; // into the outline edges
		float most{0};
		bool pointed{false};
		Vertex point;
		uint64_t exit{kNoExit};
	};
	// a reference edge on record at a face, once the candidate is committed
	struct Passed
	{
		uint32_t slot;
		uint32_t ra, rb;
	};
	// what was measured against a face the candidate does not change
	struct Beyond
	{
		uint32_t slot;
		float error;
		float toleranceSq;
	};
	// where EdgeWalk() took a reference edge over an edge of the part: the
	// half-edge of the face it left, the share of the way along it, and how close
	// the two pass
	struct Crossed
	{
		HIndex edge;
		Type along;
		float gap;
	};
	// What a walk before the first collapse is asked to tell: its steps, and the
	// edge of the outline it left by. Such a walk may leave by any. `share` is asked
	// of it: the share of each squared tolerance the edge has to be within.
	struct WalkNotes
	{
		float share{1};
		std::vector<Crossed> steps;
		uint64_t exit{kNoExit};
	};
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
	// A point of the reference as it lies over a face: how far inside each of the
	// three sides, how far along the first, and how high over the plane.
	struct Laid
	{
		float in[3];
		float along, height;
	};
	struct Frame; // of a face the reference is laid over
	struct Under; // one walk over the reference under a face
	struct PartSurface; // the part as a surface to search
	struct Adoption; // what the steps of Adopt() share

	// The steps of Check(). Each leaves what it finds in the members below.
	void GatherFan(const Collapse& collapse);
	void MeasureFan();
	bool HoldVertices(const Collapse& collapse);
	bool HoldEdges();
	void NoteCut(const Cut& cut, uint32_t face, float toleranceSq);
	bool CertifySpokes(const Collapse& collapse);
	bool CertifySurvivor(const Collapse& collapse);
	bool CertifySpoke(uint32_t spoke, const Stop& first);
	bool CertifyFace(FanFace& entry, bool survivorOpen);

	// an edge of the part between two points where the reference is known; what
	// these measure goes to the last argument
	static bool OnSameFace(const Stop& last, const Stop& next, Measure& measure);
	bool OnCorner(const Stop& stop, uint32_t r, Measure& measure) const;
	bool SegmentWithin(const Vertex& from, const Hit& hitFrom, const Vertex& to, const Hit& hitTo, Measure& measure);
	bool Query(const Vertex& at, uint32_t face, Hit& hit, Measure& measure) const;
	bool VertexHit(VIndex v, Hit& hit, Measure& measure);

	// DistanceBoundEdges.cpp
	const Cut* EdgeCovered(uint32_t ra, uint32_t rb);
	bool EdgeWithin(uint32_t ra, uint32_t rb, Cut& cut);
	bool ThroughWithin(uint32_t ra, uint32_t rb, Cut& cut);
	bool WalkFromHolder(uint32_t ra, uint32_t rb, Cut& cut, WalkNotes* notes = nullptr);
	bool EdgeWalk(uint32_t ra, uint32_t rb, Cut& cut, const Cover& start, WalkNotes* notes = nullptr);
	Handover HandoverOf(uint32_t ra, uint32_t rb) const;
	Handover HandoverAtPoint(uint32_t ra, uint32_t rb, uint32_t inside, uint32_t beyond) const;
	bool HandsOverAt(const Handover& handover, uint64_t side, float gap) const;

	// DistanceBoundFaces.cpp
	bool Turned(const Vertex& normal) const;
	bool TurnedWithin(bool ends, Measure& measure);
	static bool Over(const Vertex corner[3], const Vertex& normal, const Vertex& q);
	bool PiecesWithin(Measure& measure);
	bool WholeWithin(float known, float smallest, float floor, Measure& whole);
	bool CutBands(const Under& under, float inner, float most, float known, Measure& whole);
	bool FollowUnder(Under& under);
	void StartUnder(Under& under);
	bool StartAt(Under& under, uint32_t face, bool liesOver);
	bool TakeUnder(Under& under, uint32_t face, const Laid laid[3], uint32_t by, uint32_t byAnchor);
	bool InSlab(Under& under, uint32_t face, const Laid laid[3]);
	uint32_t AnchorOf(Under& under, uint32_t face, const Laid laid[3], uint32_t by, uint32_t byAnchor);

	// DistanceBoundSetup.cpp
	void ForgetCandidate();
	bool FollowOnce(uint32_t ra, uint32_t rb, WalkNotes& notes);
	bool Follow(uint32_t ra, uint32_t rb, WalkNotes& notes);
	bool HoldInPieces(PartSurface& surface, uint32_t ra, uint32_t rb, bool all, const TriangleBVH* mesh = nullptr);
	void AdoptVertices(Adoption& run);
	void AdoptVertex(Adoption& run, uint32_t r, FIndex from);
	void AdoptEdges(Adoption& run);
	void MeasureVertices(Adoption& run);
	void MeasureEdges(Adoption& run);
	bool MeasureEdge(const Adoption& run, HIndex edge, Measure& measure);
	void MeasureFaces(Adoption& run);
	bool MeasureFace(const Adoption& run, FIndex iF, Measure& measure);
	void BlameFace(Adoption& run, FIndex iF) const;
	void BlameAround(Adoption& run, VIndex v) const;

	// the record
	void Stand(uint32_t slot, float error, float toleranceSq)
	{
		RaiseTo(faceError[slot], error);
		LowerTo(least[slot], toleranceSq);
	}
	void Hold(uint32_t slot, uint32_t r)
	{
		ownedNext[r] = ownedHead[slot];
		ownedHead[slot] = r;
		holder[r] = slot;
	}
	void StandBeyond();
	void AddThrough(uint32_t slot, uint32_t ra, uint32_t rb);

	// a distance measured from the reference to a face after the collapse
	void RecordIn(const Cover& cover, float distance, float toleranceSq)
	{
		if (cover.fanIndex != math::NO_ID)
			RaiseTo(fan[cover.fanIndex].error, distance);
		else if (distance > faceError[cover.slot] || toleranceSq < least[cover.slot])
			beyond.push_back({cover.slot, distance, toleranceSq});
		measured.RaiseRatio(distance * distance, toleranceSq);
	}

	bool Frozen(VIndex name) const { return name < part.frozen.size() && part.frozen[name]; }
	// The outline of a piece cut from a larger mesh is an open edge of the piece
	// only: the input goes on beyond a frozen vertex.
	bool Open(VIndex v) const { return halfMesh.VIsBoundary(v) && !Frozen(v); }
	bool InFan(uint32_t slot) const { return slotStamp[slot] == checkId; }
	bool Changed(uint32_t r) const { return stamp[r] == checkId; }

	static float DistanceSq(const Cover& cover, const Vertex& q)
	{
		return math::DistanceBetweenTriangleAndPointSquared<Type>(cover.corner[0], cover.corner[1], cover.corner[2], q, nullptr);
	}
	float PartDistanceSq(FIndex iF, const Vertex& q) const
	{
		const Face face = halfMesh.F(iF);
		return math::DistanceBetweenTriangleAndPointSquared<Type>(part.vertices[face[0]], part.vertices[face[1]], part.vertices[face[2]], q, nullptr);
	}
	// A point is no nearer to a face than to its plane, or to a sphere around it.
	// A little under, to stay a lower bound in floats.
	static Type NoNearerSq(const FanFace& face, const Vertex& q)
	{
		const Vertex offset = q - face.center;
		const Type distance = std::max(std::abs(offset.dot(face.normal)), offset.norm() - face.radius);
		return distance > 0 ? distance * distance * Type(0.999) : Type(0);
	}
	static bool HasCorner(const Cover& cover, VIndex name) { return cover.name[0] == name || cover.name[1] == name || cover.name[2] == name; }
	// the same for the face beyond a side
	bool HasCorner(const Side& side, VIndex name) const
	{
		if (InFan(side.slot))
			return HasCorner(fan[slotFan[side.slot]], name);
		const Face face = halfMesh.F(side.face);
		return face[0] == name || face[1] == name || face[2] == name;
	}
	// a face of the part by its index; false for one the collapse removes
	bool CoverOfFace(FIndex iF, Cover& cover) const
	{
		const uint32_t slot = faceSlot[iF];
		if (InFan(slot)) {
			const FanFace& entry = fan[slotFan[slot]];
			if (!entry.kept)
				return false;
			cover = entry;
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
	// The face on the other side of the edge that leaves corner `c` of a face,
	// after the collapse; false at an open edge.
	bool Beside(const Cover& from, int c, Side& to) const
	{
		if (!Across(halfMesh.FHalfEdgeNth(from.face, c), to))
			return false;
		if (!InFan(to.slot) || fan[slotFan[to.slot]].kept)
			return true;
		// a face of the edge closes: on through its other side
		const HIndex next = halfMesh.HeNext(to.twin);
		const VIndex tail = halfMesh.HeVertex(next), head = halfMesh.HeHeadVertex(next);
		const bool closing = (tail == ends[0] || tail == ends[1]) && (head == ends[0] || head == ends[1]);
		return Across(closing ? halfMesh.HeNext(next) : next, to) && (!InFan(to.slot) || fan[slotFan[to.slot]].kept);
	}
	bool Across(HIndex side, Side& to) const
	{
		to.twin = halfMesh.HeTwin(side);
		if (halfMesh.HeIsBoundary(to.twin))
			return false;
		to.face = halfMesh.HeFace(to.twin);
		to.slot = faceSlot[to.face];
		return true;
	}
	// the corner of a face at which the half-edge leaves
	int CornerOf(const Side& side) const
	{
		const HIndex start = halfMesh.FHalfedge(side.face);
		return start == side.twin ? 0 : halfMesh.HeNext(start) == side.twin ? 1
		                                                                    : 2;
	}

	DecimatorPart& part;
	const HalfMesh& halfMesh;
	const DistanceReference reference;
	std::vector<uint32_t>& faceSlot;
	std::vector<uint32_t> slotFace; // the face of each slot

	// The record, by reference vertex, by slot and by vertex. Named after their
	// fields of the part where they are those.
	std::vector<uint32_t> holder; // the slot of the face, or kOnVertex and the vertex, or kOutside
	std::vector<uint32_t>& refIndex;
	std::vector<uint32_t>& ownedHead;
	std::vector<uint32_t>& ownedNext;
	EdgeLists& through;
	std::vector<float>& faceError;
	std::vector<float> least;
	// per vertex: the reference face nearest to it and its distance there, below
	// zero while not asked for yet
	std::vector<uint32_t> hint;
	std::vector<float> near;

	// The candidate of the last Check(). A reference vertex, or a slot, with its
	// stamp is one the candidate gave a face of the fan: `tentative` and
	// `slotFan` say which.
	uint32_t checkId{0};
	std::vector<uint32_t> stamp, tentative, slotStamp, slotFan;
	VIndex ends[2]{math::NO_ID, math::NO_ID};
	VIndex survivorId{math::NO_ID}; // Collapse::Survivor()
	Vertex survivorAt;
	uint32_t survivorRef{math::NO_ID}; // the reference vertex it sits on
	Hit survivorHit;
	std::vector<FanFace> fan;
	std::vector<Point> points;
	std::vector<VIndex> wings; // the vertices opposite the edge
	std::vector<VIndex> neighbors; // of the survivor, the far ends of the new edges
	std::vector<Hit> seen; // reference faces found next to the survivor
	std::vector<Crossing> crossings;
	std::vector<uint32_t> spokeHead, stops; // the crossings of each new edge as a list, and of one in order
	std::vector<Cut> cuts{size_t(1) << kCutBits}; // a hash table, the entries of this candidate by their stamp
	Cut spare;
	std::vector<Passed> passes;
	std::vector<Beyond> beyond;
	// Of the candidate, or of all the setup measures. The largest distance is of
	// those from the part to the reference: one the other way is its face's.
	Measure measured;

	// scratch of the tests
	std::vector<uint32_t> between; // the slots the last EdgeWalk() passed between the two ends
	std::vector<Segment> segments;
	std::vector<Piece> pieces;

	// With DecimatorPart::Options::wholeFaces: the reference vertices the tested face
	// holds, and the triangles the last FollowUnder() took, by its stamp, with
	// how each lies over the face and the one it was taken for, if not itself.
	std::vector<uint32_t> seeds;
	uint32_t walkId{0};
	std::vector<uint32_t> walkStamp, walkStack, walkAnchor;
	std::vector<Laid> walkLaid;

	// With DecimatorPart::around: the edges of the outline by their two vertices,
	// and the reference edges on record at the faces inside the outline as the
	// pass began, each with the edge of the outline its face is at, in their
	// order.
	std::unordered_map<uint64_t, uint32_t> outlineAt;
	std::vector<std::pair<uint64_t, uint32_t>> outlineThrough;
	// With DecimatorPart::Record::Vertices: Handover::exit of each reference edge
	// that has one. A part with `around` finds them there.
	OutlineExits exits;
};

} // namespace detail
} // namespace halfmesh
