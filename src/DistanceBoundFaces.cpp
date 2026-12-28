/*
* DistanceBoundFaces.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// A face of the part against the reference, all over: cut in pieces that are
// measured, or with DecimatorPart::Options::wholeFaces by the reference that lies
// straight under it, followed from triangle to triangle.
// The face in question is `pieces[0]`, with the reference known at its corners.

#include "DistanceBound.h"

#include "SurfaceGap.h"

#include <cmath>
#include <utility>

namespace halfmesh {
namespace detail {

// a piece of a face is not cut below this share of the tolerance
static constexpr float kSmallestPiece = 0.25f;
// a face at an open edge is tested whole once it is turned further than this
// against the reference face nearest one of its corners (the cosine)
static constexpr float kCosTurned = 0.9659258f;
// a strip this wide along the sides of a face, as a share of the tolerance, goes
// with the sides: narrower than the floats tell apart there
static constexpr float kSideStrip = 1e-4f;
// a face whose inside is nowhere further from its sides than this share of what
// the sides leave of the tolerance is not looked under
static constexpr float kNearSides = 0.25f;
// a border of the reference under a face may come this share of the way from
// the sides to the middle
static constexpr float kMostBand = 0.99f;
// A band wider than its sides leave of the tolerance is cut in pieces by itself
// while it is no deeper than this share of the way to the middle of the face; a
// deeper one costs more than the face cut whole.
static constexpr float kNarrowBand = 0.25f;
// Corners of a triangle clipped along three lines. Six in exact terms; in floats
// a corner on the line can count as in and its neighbours as out, and each cut
// then adds up to half of what was there.
static constexpr unsigned kMostClipped = 9;
// what a measured depth is held to be larger by, for its floats
static constexpr float kGapMargin = 1.001f;

// The face the reference is laid over, less a strip along its sides.
struct DistanceBound::Frame
{
	Vertex corner[3], inward[3], along, normal;
	float margin; // the width of the strip

	Laid Lay(const Vertex& q) const
	{
		const Vertex offset = q - corner[0];
		return {{inward[0].dot(offset), inward[1].dot(q - corner[1]), inward[2].dot(offset)}, along.dot(offset), normal.dot(offset)};
	}
	// the point of the face under a laid one
	Vertex Under(const Laid& q) const { return corner[0] + along * q.along + inward[0] * q.in[0]; }
	bool Inside(const Laid& q) const { return q.in[0] > margin && q.in[1] > margin && q.in[2] > margin; }

	// what of a polygon lies on the inner side of one side of the face
	unsigned Clip(int side, const Laid* polygon, unsigned count, Laid* kept) const
	{
		unsigned numKept = 0;
		for (unsigned i = 0; i < count; ++i) {
			const Laid& a = polygon[i];
			const Laid& b = polygon[(i + 1) % count];
			const float da = a.in[side] - margin, db = b.in[side] - margin;
			if (da >= 0)
				kept[numKept++] = a;
			if ((da >= 0) != (db >= 0)) {
				const float t = da / (da - db);
				Laid& cut = kept[numKept++];
				for (int c = 0; c < 3; ++c)
					cut.in[c] = a.in[c] + (b.in[c] - a.in[c]) * t;
				cut.along = a.along + (b.along - a.along) * t;
				cut.height = a.height + (b.height - a.height) * t;
			}
		}
		return numKept;
	}
	// The largest height of a triangle where it lies over the face, below zero
	// when it does nowhere. What is left after each cut still holds all that
	// lies over the face: a height no larger than `enough`, squared no larger
	// than `enoughSq`, is returned as soon as one is.
	float HeightOver(const Laid laid[3], float enough, float enoughSq) const
	{
		Laid from[kMostClipped], to[kMostClipped];
		unsigned count = 3;
		std::copy(laid, laid + 3, from);
		float highest = std::max({std::abs(laid[0].height), std::abs(laid[1].height), std::abs(laid[2].height)});
		for (int side = 0; side < 3; ++side) {
			if (laid[0].in[side] >= margin && laid[1].in[side] >= margin && laid[2].in[side] >= margin)
				continue;
			count = Clip(side, from, count, to);
			if (count == 0)
				return -1;
			highest = 0;
			for (unsigned i = 0; i < count; ++i) {
				from[i] = to[i];
				RaiseTo(highest, std::abs(to[i].height));
			}
			if (highest <= enough && highest * highest <= enoughSq)
				return highest;
		}
		return highest;
	}
	// the corners of what of a triangle lies over the face
	unsigned CutToFace(const Laid laid[3], Laid piece[kMostClipped]) const
	{
		Laid to[kMostClipped];
		unsigned count = 3;
		std::copy(laid, laid + 3, piece);
		for (int side = 0; side < 3 && count > 0; ++side) {
			count = Clip(side, piece, count, to);
			std::copy(to, to + count, piece);
		}
		return count;
	}
	// whether an edge passes over the face: then from where to where along it
	bool Crosses(const Laid& a, const Laid& b, float& from, float& to) const
	{
		from = 0;
		to = 1;
		for (int side = 0; side < 3; ++side) {
			const float da = a.in[side] - margin, db = b.in[side] - margin;
			if (da <= 0 && db <= 0)
				return false;
			if (da < 0)
				RaiseTo(from, da / (da - db));
			else if (db < 0)
				LowerTo(to, da / (da - db));
		}
		return from <= to;
	}
	// Raises `need` to how far from each side such an edge comes where that side
	// is the nearest one, or as near as another to within the margin. The three
	// distances are lines along the edge: each is the lowest over one stretch.
	void Deepest(const Laid& a, const Laid& b, float from, float to, float need[3]) const
	{
		for (int side = 0; side < 3; ++side) {
			const float rise = b.in[side] - a.in[side];
			float lo = from, hi = to;
			for (int other = 0; other < 3; ++other) {
				if (other == side)
					continue;
				const float gap = a.in[other] - a.in[side] + margin, closing = (b.in[other] - a.in[other]) - rise;
				if (closing > 0)
					RaiseTo(lo, -gap / closing);
				else if (closing < 0)
					LowerTo(hi, -gap / closing);
				else if (gap < 0)
					hi = -1;
			}
			if (lo <= hi)
				need[side] = std::max({need[side], a.in[side] + rise * lo, a.in[side] + rise * hi});
		}
	}
};

// One walk over the reference under a face, FollowUnder().
struct DistanceBound::Under
{
	Frame frame;
	Vertex middle; // of the face
	float floor; // what the face stands at: a height below it is not looked at closer
	// How far from each side an edge comes that the walk did not cross, to a
	// triangle not taken or with none across, where that side is the nearest.
	float need[3]{0, 0, 0};
	float highest{0}; // over the face, of what was taken

	// Turns of a triangle around the middle, by the sides that cross a ray from
	// it: taken from the lower of the two vertices, for one answer from both
	// triangles of an edge.
	int Turns(const Laid& centre, const Face& corners, const Laid laid[3]) const
	{
		int turns = 0;
		for (int c = 0; c < 3; ++c) {
			const int d = (c + 1) % 3;
			const bool rising = corners[c] < corners[d];
			const Laid& low = laid[rising ? c : d];
			const Laid& high = laid[rising ? d : c];
			const float ya = low.in[0] - centre.in[0], yb = high.in[0] - centre.in[0];
			if ((ya > 0) == (yb > 0))
				continue;
			const float xa = low.along - centre.along, xb = high.along - centre.along;
			if (xa + (xb - xa) * (ya / (ya - yb)) > 0)
				turns += ((yb > 0) == rising) ? 1 : -1;
		}
		return turns;
	}
};

// whether the face is turned against the reference at one of its corners
bool DistanceBound::Turned(const Vertex& normal) const
{
	for (const Hit& hit : pieces[0].hit) {
		const Vertex across = reference.Normal(hit.face);
		if (!(std::abs(across.dot(normal)) >= kCosTurned * across.norm()))
			return true;
	}
	return false;
}

// Whether a turned face at an open edge is within the tolerance. `ends`: the
// reference was found to end under it; else its middle tells.
bool DistanceBound::TurnedWithin(bool ends)
{
	if (!ends) {
		const Piece& face = pieces[0];
		const Vertex center = (face.x[0] + face.x[1] + face.x[2]) / Type(3);
		Hit hit;
		if (!Query(center, face.hit[0].face, hit))
			return false;
		ends = !reference.GoesOnUnder(center, hit.face);
	}
#ifdef HALFMESH_TEST_HOOKS
	++part.counters.numTurnedFaces;
	part.counters.numWholeFaces += ends;
#endif
	return !ends || PiecesWithin();
}

// whether a point lies over a face, along its normal
bool DistanceBound::Over(const Vertex corner[3], const Vertex& normal, const Vertex& q)
{
	for (int c = 0; c < 3; ++c)
		if ((corner[(c + 1) % 3] - corner[c]).cross(q - corner[c]).dot(normal) < 0)
			return false;
	return true;
}

// Whether every piece in `pieces` lies within the tolerance of the reference.
// The distance to one triangle is convex over a piece, so it lies under the
// plane through its values at the corners, and the reference is no further than
// the lowest of the three planes the corners' faces give. A piece is within the
// tolerance once that says so, or once it is small enough for the distances at
// its corners to; any other piece is cut in two.
bool DistanceBound::PiecesWithin()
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
		const int from = (longest + 1) % 3, to = (longest + 2) % 3;
		const float half = std::sqrt(sideSq[longest]) / 2;
		float away = half;
		if (sideSq[longest] < sideSq[from] + sideSq[to]) {
			// in doubles: the product of the three sides leaves the range of a
			// float for a small or a large triangle; never below half the side
			const double areaSq = (piece.x[1] - piece.x[0]).cast<double>().cross((piece.x[2] - piece.x[0]).cast<double>()).squaredNorm() / 4;
			if (areaSq > 0)
				away = std::max(half, static_cast<float>(std::sqrt(double(sideSq[0]) * sideSq[1] * sideSq[2] / (16 * areaSq))));
		}
		const float reachable = std::max({hit[0].distance, hit[1].distance, hit[2].distance}) + away;
		if (reachable * reachable <= toleranceSq) {
			Record(reachable, toleranceSq);
			continue;
		}
		float across[3][3];
		for (int c = 0; c < 3; ++c)
			for (int at = 0; at < 3; ++at)
				across[c][at] = at == c ? hit[c].distance : std::sqrt(reference.DistanceSq(hit[c].face, piece.x[at]));
		const float highest = HighestOfLowest(across);
		if (highest * highest <= toleranceSq) {
			Record(highest, toleranceSq);
			continue;
		}
		if (!(sideSq[longest] > kSmallestPiece * kSmallestPiece * toleranceSq) || ++cuts > kMostCuts)
			return false;
		const Vertex middle = (piece.x[from] + piece.x[to]) / Type(2);
		Hit hitMiddle;
		if (!Query(middle, hit[from].face, hitMiddle))
			return false;
		pieces.push_back({{piece.x[longest], piece.x[from], middle}, {hit[longest], hit[from], hitMiddle}});
		pieces.push_back({{piece.x[longest], middle, piece.x[to]}, {hit[longest], hitMiddle, hit[to]}});
	}
	return true;
}

// DecimatorPart::Options::wholeFaces: whether the face, with the reference vertices it
// holds in `seeds`, lies within the tolerance of the reference all over.
// `known`: what its sides are within, against tolerances, squared, no smaller
// than `smallest`; `floor`: what the face stands at. `whole`: what it is within.
// A point of the face is no further from the reference than the nearest side is,
// and it from that side: a band along the sides goes with them, as wide as they
// leave of the tolerance. What lies further in has the reference straight under
// it, FollowUnder(); a wider band is cut in pieces, and so is a face that does
// not show.
bool DistanceBound::WholeWithin(float known, float smallest, float floor, float& whole)
{
	const Vertex* corner = pieces[0].x;
	const Hit* hit = pieces[0].hit;
	whole = 0;
	const Vertex cross = (corner[1] - corner[0]).cross(corner[2] - corner[0]);
	const float twice = cross.norm();
	// no inside: its sides are all of it
	if (!(twice > 0))
		return true;
	Under under;
	Frame& frame = under.frame;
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
	under.middle = corner[0] + ((corner[1] - corner[0]) * length[2] + (corner[2] - corner[0]) * length[0]) / around;
	const float inner = twice / around;
	const float toleranceSq = std::min({smallest, hit[0].toleranceSq, hit[1].toleranceSq, hit[2].toleranceSq});
	const float tolerance = toleranceSq > 0 ? std::sqrt(toleranceSq) : 0.f;
	frame.margin = tolerance * kSideStrip;
	if (inner <= frame.margin)
		return true;
	// what the sides leave of the tolerance
	const float slack = part.record != DecimatorPart::Record::Vertices ? std::max(tolerance * (1 - kSideStrip) - known, 0.f) : 0.f;
	if (inner <= kNearSides * slack) {
		whole = known + inner;
		return true;
	}
	under.floor = floor;
	const float leastBefore = leastSeen, ratioBefore = ratio;
	const auto ForgetWalk = [&]() {
		leastSeen = leastBefore;
		ratio = ratioBefore;
	};
	const float most = std::min(slack, kMostBand * inner);
	const bool followed = FollowUnder(under);
	const float deepest = std::max({under.need[0], under.need[1], under.need[2]});
	if (followed && deepest <= most) {
#ifdef HALFMESH_TEST_HOOKS
		++part.counters.numFollowedFaces;
#endif
		whole = deepest > 0 ? std::max(known + deepest, under.highest) : under.highest;
		return true;
	}
	if (inner <= slack) {
		ForgetWalk();
		whole = known + inner;
		return true;
	}
#ifdef HALFMESH_TEST_HOOKS
	++part.counters.numCutFaces;
#endif
	bool narrow = followed;
	for (const float need : under.need)
		narrow = narrow && (need <= most || need <= kNarrowBand * inner);
	// (what the pieces measure is the face's, not its sides')
	const float before = std::exchange(sampled, 0.f);
	if (!narrow)
		ForgetWalk();
	const bool within = (!narrow || CutBands(under, inner, most, known, whole)) && PiecesWithin();
	RaiseTo(whole, sampled);
	sampled = before;
	return within;
}

// Replaces the face in `pieces` by the band of each side that needs more than the
// sides leave: between the side and where the lines from its ends to the middle
// are that deep. `whole`: what the rest of the face is within.
bool DistanceBound::CutBands(const Under& under, float inner, float most, float known, float& whole)
{
	const Piece face = pieces[0];
	pieces.clear();
	whole = under.highest;
	for (int side = 0; side < 3; ++side) {
		if (under.need[side] <= most) {
			if (under.need[side] > 0)
				RaiseTo(whole, known + under.need[side]);
			continue;
		}
		const int end = (side + 1) % 3;
		const float share = under.need[side] / inner;
		const Vertex in0 = face.x[side] + (under.middle - face.x[side]) * share, in1 = face.x[end] + (under.middle - face.x[end]) * share;
		Hit hit0, hit1;
		if (!Query(in0, face.hit[side].face, hit0) || !Query(in1, face.hit[end].face, hit1))
			return false;
		pieces.push_back({{face.x[side], face.x[end], in1}, {face.hit[side], face.hit[end], hit1}});
		pieces.push_back({{face.x[side], in1, in0}, {face.hit[side], hit1, hit0}});
	}
	return true;
}

// The reference under a face, from triangle to triangle across every edge that
// passes over the face. Further in than Under::need no border of what was taken
// lies over the face, and what is left of the face is seen whole from its
// middle, so the number of taken triangles over a point, those turned away
// counted as minus one, is the same all over it: where it is not zero at the
// middle, every point has one over it. False when nothing shows that.
bool DistanceBound::FollowUnder(Under& under)
{
	// (the id: taken; the id plus one: not within the tolerance over the face)
	walkId += 2;
	if (walkId < 2) {
		std::fill(walkStamp.begin(), walkStamp.end(), 0u);
		walkId = 2;
	}
	walkStack.clear();
	walkAnchor.clear();
	walkLaid.clear();
	StartUnder(under);
	const Frame& frame = under.frame;
	const Laid centre = frame.Lay(under.middle);
	int turns = 0;
	// The first triangle may do no more than touch the face, and the walk then
	// ends with nothing over the middle: it goes on from the one nearest to that.
	const auto StartAtMiddle = [&]() {
		const TriangleBVH::NearestNeighbor nearest = reference.Nearest(under.middle, pieces[0].hit[0].face);
		return nearest.IsValid() && StartAt(under, nearest.idxFace, false);
	};
	for (size_t next = 0; next < walkStack.size() || (turns == 0 && StartAtMiddle()); ++next) {
		const uint32_t face = walkStack[next];
		const Face& corners = reference.mesh.faces[face];
		const Laid own[3] = {walkLaid[3 * next], walkLaid[3 * next + 1], walkLaid[3 * next + 2]};
		turns += under.Turns(centre, corners, own);
		for (int c = 0; c < 3; ++c) {
			const int d = (c + 1) % 3;
			// (an edge to a triangle that is taken is no border)
			const uint32_t other = reference.across[3 * size_t(face) + c];
			if (other != math::NO_ID && walkStamp[other] == walkId)
				continue;
			float from, to;
			if (!frame.Crosses(own[c], own[d], from, to))
				continue;
			if (other != math::NO_ID && walkStamp[other] != walkId + 1) {
				// two of its corners are laid: the ends of the edge
				const Face& opposite = reference.mesh.faces[other];
				int k = 0;
				while (k < 2 && !(opposite[k] == corners[d] && opposite[(k + 1) % 3] == corners[c]))
					++k;
				Laid laid[3];
				laid[k] = own[d];
				laid[(k + 1) % 3] = own[c];
				laid[(k + 2) % 3] = frame.Lay(reference.mesh.vertices[opposite[(k + 2) % 3]]);
				if (TakeUnder(under, other, laid, face, walkAnchor[next]))
					continue;
			}
			frame.Deepest(own[c], own[d], from, to, under.need);
		}
	}
	for (float& need : under.need)
		need *= kGapMargin;
	return turns != 0;
}

// The first triangle: one at a reference vertex the face holds, else one next to
// a corner, that lies over the face.
void DistanceBound::StartUnder(Under& under)
{
	const auto StartAround = [&](uint32_t r, bool liesOver) {
		for (const uint32_t face : reference.facesAt[r])
			if (StartAt(under, face, liesOver))
				return true;
		return false;
	};
	for (const uint32_t seed : seeds)
		if (under.frame.Inside(under.frame.Lay(reference.mesh.vertices[seed])) && StartAround(seed, true))
			return;
	for (const Hit& hit : pieces[0].hit) {
		if (StartAt(under, hit.face, false))
			return;
		for (int c = 0; c < 3; ++c)
			if (StartAround(reference.mesh.faces[hit.face][c], false))
				return;
	}
}

// Takes a triangle the walk did not come to, if it lies over the face.
bool DistanceBound::StartAt(Under& under, uint32_t face, bool liesOver)
{
	if (walkStamp[face] >= walkId) // taken or refused before
		return false;
	Laid laid[3];
	for (int c = 0; c < 3; ++c)
		laid[c] = under.frame.Lay(reference.mesh.vertices[reference.mesh.faces[face][c]]);
	return (liesOver || under.frame.HeightOver(laid, -1.f, 0.f) >= 0) && TakeUnder(under, face, laid, math::NO_ID, math::NO_ID);
}

// Takes a triangle when what of the face lies under it is within the tolerance:
// of the triangle straight over it, InSlab(), or all of it of one triangle,
// AnchorOf(). The walk came `by` one that was itself taken for `byAnchor`.
bool DistanceBound::TakeUnder(Under& under, uint32_t face, const Laid laid[3], uint32_t by, uint32_t byAnchor)
{
	uint32_t anchor = math::NO_ID;
	if (!InSlab(under, face, laid)) {
		anchor = AnchorOf(under, face, laid, by, byAnchor);
		if (anchor == math::NO_ID) {
			walkStamp[face] = walkId + 1;
			return false;
		}
	}
	walkStamp[face] = walkId;
	walkStack.push_back(face);
	walkAnchor.push_back(anchor);
	walkLaid.insert(walkLaid.end(), laid, laid + 3);
	return true;
}

// Whether a triangle is within its tolerance of the plane of the face wherever
// it lies over the face.
bool DistanceBound::InSlab(Under& under, uint32_t face, const Laid laid[3])
{
	const float toleranceSq = reference.ToleranceSq(face), enough = std::max(under.floor, under.highest);
	float height = std::max({std::abs(laid[0].height), std::abs(laid[1].height), std::abs(laid[2].height)});
	if (!(height * height <= toleranceSq) || height > enough) {
		height = under.frame.HeightOver(laid, enough, toleranceSq);
		if (height < 0)
			return true;
		if (!(height * height <= toleranceSq))
			return false;
	}
	RaiseTo(under.highest, height);
	LowerTo(leastSeen, toleranceSq);
	RaiseRatio(height * height, toleranceSq);
	return true;
}

// A triangle that leaves the slab: the piece of the face under it may still be
// within the tolerance of one triangle, this one, the one the walk came by, or
// the one that one was taken for: a wall under the face, or the bottom of a
// narrow pit. The distance to one triangle is convex over the piece: its corners
// tell. Returns that triangle, NO_ID: none.
uint32_t DistanceBound::AnchorOf(Under& under, uint32_t face, const Laid laid[3], uint32_t by, uint32_t byAnchor)
{
	Laid piece[kMostClipped];
	const unsigned count = under.frame.CutToFace(laid, piece);
	Vertex at[kMostClipped];
	for (unsigned i = 0; i < count; ++i)
		at[i] = under.frame.Under(piece[i]);
	// (the walk may have come by one that was taken for itself)
	for (const uint32_t candidate : {face, by, byAnchor != by ? byAnchor : uint32_t(math::NO_ID)}) {
		if (candidate == math::NO_ID)
			continue;
		const float toleranceSq = reference.ToleranceSq(candidate);
		float most = 0;
		bool within = toleranceSq > 0;
		for (unsigned i = 0; i < count && within; ++i) {
			const float distanceSq = reference.DistanceSq(candidate, at[i]);
			within = distanceSq <= toleranceSq;
			RaiseTo(most, distanceSq);
		}
		if (!within)
			continue;
		RaiseTo(under.highest, std::sqrt(most));
		LowerTo(leastSeen, toleranceSq);
		RaiseRatio(most, toleranceSq);
		return candidate;
	}
	return math::NO_ID;
}

} // namespace detail
} // namespace halfmesh
