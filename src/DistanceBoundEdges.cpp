/*
* DistanceBoundEdges.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// A reference edge against the part: followed from the face that holds one end
// over the faces after a collapse to the holder of the other, or to the place
// where a piece hands it over to the piece beyond its outline.

#include "DistanceBound.h"

#include "SurfaceGap.h"

#include <cmath>

namespace halfmesh {
namespace detail {

// faces an edge is followed over
static constexpr unsigned kMostSteps = 8;
// one gap measured from either side of an edge of the outline: larger by no more
// than the floats of the two make it
static constexpr float kSameGap = 1.0001f;
// halvings that find how far along an edge a face holds it
static constexpr int kReachSteps = 24;

// Whether a reference edge lies within the tolerance of the faces after the
// collapse: null when not. An end keeps its own tolerance; a point inside the
// edge takes the smaller of the two, which is no more than what lies between
// them. Asked once per candidate and edge.
const DistanceBound::Cut* DistanceBound::EdgeCovered(uint32_t ra, uint32_t rb)
{
	const uint64_t key = EdgeKey(ra, rb);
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
	LowerTo(measured.least, std::min(reference.tolerance[ra], reference.tolerance[rb]));
	between.clear();
	cut->covered = Changed(ra) || Changed(rb) ? EdgeWithin(ra, rb, *cut) : ThroughWithin(ra, rb, *cut);
	if (!cut->covered)
		return nullptr;
	for (const uint32_t slot : between)
		passes.push_back({slot, ra, rb});
	return cut;
}

// an edge with an end that changed hands
bool DistanceBound::EdgeWithin(uint32_t ra, uint32_t rb, Cut& cut)
{
	if (!Changed(ra))
		std::swap(ra, rb);
	FanFace& faceA = fan[tentative[ra]];
	if (!Changed(rb))
		return EdgeWalk(ra, rb, cut, faceA);
	const Vertex& xa = reference.mesh.vertices[ra];
	const Vertex& xb = reference.mesh.vertices[rb];
	const float toleranceSq = std::min(reference.tolerance[ra], reference.tolerance[rb]);
	FanFace& faceB = fan[tentative[rb]];
	// a point of the edge this near both faces: each holds its part
	const auto Meet = [&](float gapSq) {
		if (!(gapSq <= toleranceSq))
			return false;
		RaiseTo(faceA.error, std::sqrt(gapSq));
		RaiseTo(faceB.error, std::sqrt(gapSq));
		measured.RaiseRatio(gapSq, toleranceSq);
		return true;
	};
	// two faces of the fan next to each other: the point nearest the new edge
	// between them
	uint32_t spoke = math::NO_ID;
	for (const uint32_t one : faceA.spoke)
		if (one != math::NO_ID && (one == faceB.spoke[0] || one == faceB.spoke[1] || one == faceB.spoke[2]))
			spoke = one;
	if (spoke != math::NO_ID) {
		const Vertex& end = part.vertices[neighbors[spoke]];
		Type s, u;
		ClosestOnSegments(xa, xb, survivorAt, end, s, u);
		const float gapSq = ((xa + (xb - xa) * s) - (survivorAt + (end - survivorAt) * u)).squaredNorm();
		if (Meet(gapSq)) {
			cut.Cross(spoke, u, std::sqrt(gapSq));
			return true;
		}
	}
	// any two faces of the fan meet at the survivor: the point nearest to it
	const Vertex along = xb - xa;
	const Type lengthSq = along.squaredNorm();
	const Type at = lengthSq > 0 ? std::clamp((survivorAt - xa).dot(along) / lengthSq, Type(0), Type(1)) : Type(0);
	const float gapSq = (xa + along * at - survivorAt).squaredNorm();
	if (Meet(gapSq)) {
		cut.atSurvivor = std::sqrt(gapSq);
		return true;
	}
	return EdgeWalk(ra, rb, cut, faceA);
}

// an edge on record at a face that changes, neither end of which changed hands
bool DistanceBound::ThroughWithin(uint32_t ra, uint32_t rb, Cut& cut)
{
	// from the end the piece holds
	if (holder[ra] == kOutside)
		std::swap(ra, rb);
	if (holder[ra] == kOutside)
		return false;
	if (WalkFromHolder(ra, rb, cut))
		return true;
	if (holder[ra] == (kOnVertex | survivorId))
		for (const FanFace& entry : fan)
			if (entry.kept && EdgeWalk(ra, rb, cut, entry))
				return true;
	return false;
}

// from the face that holds `ra`, or a face at the vertex that sits on it
bool DistanceBound::WalkFromHolder(uint32_t ra, uint32_t rb, Cut& cut, WalkNotes* notes)
{
	Cover start;
	const auto Walk = [&](FIndex iF) {
		const size_t numBeyond = beyond.size();
		const Measure before = measured;
		if (CoverOfFace(iF, start) && EdgeWalk(ra, rb, cut, start, notes))
			return true;
		// (a candidate counts what it measured, to the end of it or not)
		if (notes) {
			beyond.erase(beyond.begin() + numBeyond, beyond.end());
			measured = before;
		}
		return false;
	};
	if (!(holder[ra] & kOnVertex))
		return Walk(slotFace[holder[ra]]);
	for (const FIndex iF : halfMesh.VAdjacentFaces(holder[ra] & ~kOnVertex))
		if (Walk(iF))
			return true;
	return false;
}

// The reference edge from a vertex the face `start` holds, or that sits on a
// corner of it, followed over the faces after the collapse to the face that
// holds its other end, or to the vertex that sits on it. Where it leaves a face,
// the point of what is left of it nearest the edge it leaves by has to be within
// the tolerance of that edge, and so of the faces on both sides: each then holds
// its part. False when the edge is not followed to its end this way, which says
// nothing about it.
// The faces that hold a piece of the edge and no end of it are listed in
// `between`, to go on record.
// Its helpers are small, and each step calls several: all inlined, but not with
// the checks of a sanitizer in each, which takes the compiler very long.
#if defined(__GNUC__) && !defined(__SANITIZE_ADDRESS__)
[[gnu::flatten]]
#endif
bool DistanceBound::EdgeWalk(uint32_t ra, uint32_t rb, Cut& cut, const Cover& start, WalkNotes* notes)
{
	between.clear();
	// a face that holds the vertex under this end, not the end, holds a piece
	if (!Changed(ra) && (holder[ra] & kOnVertex))
		between.push_back(start.slot);
	// what is looked for: a face or a vertex, or neither when the far end is
	// held beyond the outline of the piece
	const bool leaves = !Changed(rb) && holder[rb] == kOutside;
	uint32_t targetSlot = math::NO_ID;
	VIndex targetVertex = math::NO_ID;
	if (Changed(rb))
		targetSlot = fan[tentative[rb]].slot;
	else if (!leaves && (holder[rb] & kOnVertex))
		targetVertex = holder[rb] & ~kOnVertex;
	else if (!leaves)
		targetSlot = holder[rb];
	const Vertex& xb = reference.mesh.vertices[rb];
	const float toleranceSq = std::min(reference.tolerance[ra], reference.tolerance[rb]);
	// how near it has to be
	const float share = notes ? notes->share : 1.f, nearSq = toleranceSq * share;
	Vertex x = reference.mesh.vertices[ra];
	Cover current = start, target;
	if (targetSlot != math::NO_ID && !CoverOfFace(slotFace[targetSlot], target))
		return false;
	const Handover handover = leaves ? HandoverOf(ra, rb) : Handover{};
	int entry = -1; // the side the current face was entered by
	// the current face holds the edge from here on, and no end of it as its own
	const auto HoldsRest = [&](float distance, float mostSq) {
		RecordIn(current, distance, mostSq);
		if (entry >= 0)
			between.push_back(current.slot);
		return true;
	};
	for (unsigned step = 0; step < kMostSteps; ++step) {
		if (leaves) {
			const float distanceSq = DistanceSq(current, xb);
			if (distanceSq <= reference.tolerance[rb] * share)
				return HoldsRest(std::sqrt(distanceSq), reference.tolerance[rb]);
			// at the point where the edge is handed over: the face holds it
			// up to there, or the faces before it did
			if (handover.pointed) {
				const float gapSq = DistanceSq(current, handover.point);
				if (gapSq <= nearSq)
					return HoldsRest(std::sqrt(gapSq), toleranceSq);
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
		// what is beyond each side
		Side beside[3];
		bool closed[3], there[3];
		bool near = false; // one of them is the face looked for
		for (int c = 0; c < 3; ++c) {
			closed[c] = c != entry && Beside(current, c, beside[c]);
			there[c] = closed[c] && !leaves && (targetVertex != math::NO_ID ? HasCorner(beside[c], targetVertex) : beside[c].slot == targetSlot);
			near = near || there[c];
		}
		// towards the face looked for, and only where that is not to be had by
		// another side
		for (int round = near ? 0 : 1; round < 2 && chosen < 0; ++round)
			for (int c = 0; c < 3; ++c) {
				if (c == entry || there[c] != (round == 0) || (!closed[c] && !leaves))
					continue;
				Type s, u;
				const Vertex& e0 = current.corner[c];
				const Vertex& e1 = current.corner[(c + 1) % 3];
				ClosestOnSegments(x, xb, e0, e1, s, u);
				const float distanceSq = ((x + (xb - x) * s) - (e0 + (e1 - e0) * u)).squaredNorm();
				if (!(distanceSq <= nearSq))
					continue;
				if (!closed[c]) {
					// Out through the frozen outline, at an edge where the edge
					// may be handed over: the face beyond holds what is left
					// of it from a point this close to that side on.
					const VIndex va = current.name[c], vb = current.name[(c + 1) % 3];
					if (!Frozen(va) || !Frozen(vb))
						continue;
					const uint64_t side = EdgeKey(part.vertexId[va], part.vertexId[vb]);
					if (notes)
						notes->exit = side;
					else if (!HandsOverAt(handover, side, std::sqrt(distanceSq)))
						continue;
					return HoldsRest(std::sqrt(distanceSq), toleranceSq);
				}
				// where the edge runs over the side and not past an end of it
				const int rank = u > 0 && u < 1 && s > 0 ? 1 : 0;
				if (rank > score || (rank == score && distanceSq < gapSq)) {
					score = rank;
					chosen = c;
					gapSq = distanceSq;
					where = s;
					along = u;
					next = beside[c];
				}
			}
		if (chosen < 0)
			return false;
		// a face entered by one side and left by another holds the piece
		// between the two
		if (entry >= 0)
			between.push_back(current.slot);
		const float gap = std::sqrt(gapSq);
		RecordIn(current, gap, toleranceSq);
		const Cover left = current;
		CoverOfFace(next.face, current);
		RecordIn(current, gap, toleranceSq);
		if (notes)
			notes->steps.push_back({halfMesh.FHalfEdgeNth(left.face, chosen), along, gap});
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
		if (targetVertex != math::NO_ID) {
			const float restSq = (xb - x).squaredNorm();
			if (restSq <= nearSq) {
				// a face at the vertex stands for what is left
				Cover at;
				for (const FIndex iF : halfMesh.VAdjacentFaces(targetVertex))
					if (CoverOfFace(iF, at)) {
						RecordIn(at, std::sqrt(restSq), toleranceSq);
						break;
					}
				return true;
			}
		} else if (!leaves && current.slot != targetSlot) {
			const float distanceSq = DistanceSq(target, x);
			if (distanceSq <= nearSq) {
				RecordIn(target, std::sqrt(distanceSq), toleranceSq);
				return true;
			}
		}
	}
	return false;
}

// whether an edge at a side of the outline, this close to it, is handed over
bool DistanceBound::HandsOverAt(const Handover& handover, uint64_t side, float gap) const
{
	if (handover.exit != kNoExit)
		return handover.exit == side;
	if (part.around) {
		if (handover.edge == math::NO_ID)
			return false;
		const DecimatorPart::OutlineEdge& edge = part.outlineEdges[handover.edge];
		return gap <= handover.most && side == EdgeKey(edge.a, edge.b);
	}
	return part.record != DecimatorPart::Record::Vertices;
}

DistanceBound::Handover DistanceBound::HandoverOf(uint32_t ra, uint32_t rb) const
{
	Handover at;
	const uint64_t key = EdgeKey(part.RefName(ra), part.RefName(rb));
	const uint32_t beyond = part.around ? part.around->holder[part.RefName(rb)] : uint32_t(math::NO_ID);
	if (beyond == math::NO_ID) {
		const OutlineExits& known = part.around ? part.around->exits : exits;
		if (const auto found = known.find(key); found != known.end())
			at.exit = found->second;
		return at;
	}
	const Surroundings& around = *part.around;
	const uint32_t inside = around.holder[part.RefName(ra)];
	if (inside == math::NO_ID || ((inside | beyond) & kOnVertex))
		return at;
	const std::vector<Face>& faces = around.faces;
	const auto OnRecord = [&](uint32_t face) {
		if (face == inside || face == beyond)
			return true;
		for (const EdgeLists::Edge& passing : around.through[face])
			if (EdgeKey(passing.ra, passing.rb) == key)
				return true;
		return false;
	};
	// the edges of the outline with the edge on record on both sides
	unsigned count = 0;
	const auto Take = [&](uint32_t edge) {
		if (count < 2 && !(count == 1 && at.edge == edge) && OnRecord(part.outlineEdges[edge].beyond)) {
			at.edge = edge;
			++count;
		}
	};
	for (auto other = std::lower_bound(outlineThrough.begin(), outlineThrough.end(), std::pair<uint64_t, uint32_t>(key, 0)); other != outlineThrough.end() && other->first == key; ++other)
		Take(other->second);
	for (int c = 0; c < 3; ++c) {
		const auto side = outlineAt.find(EdgeKey(faces[inside][c], faces[inside][(c + 1) % 3]));
		if (side != outlineAt.end() && part.outlineEdges[side->second].inside == inside)
			Take(side->second);
	}
	if (count > 1)
		return Handover{};
	if (count == 0)
		return HandoverAtPoint(ra, rb, inside, beyond);
	// one: the face beyond it holds the edge up to the far end, or up to a
	// point from which the holder of that end does
	const std::vector<float>& errors = around.faceError;
	const uint32_t next = part.outlineEdges[at.edge].beyond;
	at.most = errors[next] * kSameGap;
	if (next == beyond)
		return at;
	const std::vector<Vertex>& positions = around.vertices;
	const float toleranceSq = std::min(reference.tolerance[ra], reference.tolerance[rb]);
	const Vertex& xa = reference.mesh.vertices[ra];
	const Vertex& xb = reference.mesh.vertices[rb];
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
			if (!(gapSq <= toleranceSq) || !(std::sqrt(gapSq) <= mostOne))
				continue;
			if (shared && std::sqrt(gapSq) <= mostOther)
				return true;
			const float distanceSq = math::DistanceBetweenTriangleAndPointSquared<Type>(positions[other[0]], positions[other[1]], positions[other[2]], q, nullptr);
			if (distanceSq <= toleranceSq && std::sqrt(distanceSq) <= mostOther)
				return true;
		}
		return false;
	};
	// Two faces that run in different pieces meet at a side: the piece of the
	// far end then hands the edge over at that side.
	const bool together = around.facePiece[next] == around.facePiece[beyond];
	const float mostFar = errors[beyond] * kSameGap;
	if (Joins(faces[next], at.most, faces[beyond], mostFar, !together) || (together && Joins(faces[beyond], mostFar, faces[next], at.most, false)))
		return at;
	return Handover{};
}

// No edge of the outline has the edge on record. The holders of its ends may
// hold the whole edge between them as they were: each from its end up to some
// point. Then it is handed over at the point half way between the two, which the
// piece beyond finds too, the edge taken from its lower end.
DistanceBound::Handover DistanceBound::HandoverAtPoint(uint32_t ra, uint32_t rb, uint32_t inside, uint32_t beyond) const
{
	if (part.RefName(ra) > part.RefName(rb)) {
		std::swap(ra, rb);
		std::swap(inside, beyond);
	}
	const std::vector<Vertex>& positions = part.around->vertices;
	const float toleranceSq = std::min(reference.tolerance[ra], reference.tolerance[rb]);
	const auto Reach = [&](uint32_t face, const Vertex& from, const Vertex& to) {
		const Face& corners = part.around->faces[face];
		const float most = part.around->faceError[face] * kSameGap;
		const auto Within = [&](Type t) {
			const float distanceSq = math::DistanceBetweenTriangleAndPointSquared<Type>(positions[corners[0]], positions[corners[1]], positions[corners[2]], Vertex(from + (to - from) * t), nullptr);
			return (t <= 0 || distanceSq <= toleranceSq) && std::sqrt(distanceSq) <= most;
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
	const Vertex& x0 = reference.mesh.vertices[ra];
	const Vertex& x1 = reference.mesh.vertices[rb];
	Handover at;
	const Type reach0 = Reach(inside, x0, x1);
	const Type reach1 = reach0 < 0 ? Type(-1) : Reach(beyond, x1, x0);
	if (reach1 < 0 || reach0 + reach1 < 1)
		return at;
	at.pointed = true;
	at.point = x0 + (x1 - x0) * ((reach0 + (1 - reach1)) / 2);
	return at;
}

} // namespace detail
} // namespace halfmesh
