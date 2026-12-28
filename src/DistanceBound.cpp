/*
* DistanceBound.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The test of one collapse against the reference, and keeping the record that
// DistanceBound.h describes.

#include "DistanceBound.h"

#include "SurfaceGap.h"

#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>

namespace halfmesh {
namespace detail {

// a reference vertex this close to the face that owned it, as a share of its
// squared tolerance, looks no further for a closer face
static constexpr float kOwnerShare = 0.25f;

DistanceBound::DistanceBound(DecimatorPart& part, const HalfMesh& halfMesh, std::vector<uint32_t>& faceSlot) :
    part(part), halfMesh(halfMesh), reference(part), faceSlot(faceSlot), refIndex(part.refIndex), ownedHead(part.ownedHead), ownedNext(part.shared ? *part.shared->ownedNext : part.ownedNext), throughHead(part.throughHead), throughPool(part.throughPool), faceError(part.faceError)
{
	const size_t numVertices = part.vertices.size(), numFaces = part.faces.size(), numRef = reference.mesh.vertices.size();
	ASSERT(refIndex.size() == numVertices && reference.tolerance.size() == numRef);
	ASSERT(ownedHead.empty() || ownedHead.size() == numFaces);
	ASSERT(ownedNext.empty() || ownedNext.size() == numRef);
	ASSERT(faceError.empty() || faceError.size() == numFaces);
	ASSERT(throughHead.empty() || throughHead.size() == numFaces);
	if (ownedHead.empty())
		ownedHead.assign(numFaces, math::NO_ID);
	if (ownedNext.empty())
		ownedNext.assign(numRef, math::NO_ID);
	if (faceError.empty())
		faceError.assign(numFaces, 0.f);
	if (throughHead.empty())
		throughHead.assign(numFaces, math::NO_ID);
	faceSlot.resize(numFaces);
	std::iota(faceSlot.begin(), faceSlot.end(), 0u);
	slotFace = faceSlot;
	if (part.options.wholeFaces) {
		ASSERT(reference.across.size() == reference.mesh.faces.size() * 3);
		walkStamp.assign(reference.mesh.faces.size(), 0);
	}
	holder.assign(numRef, kOutside);
	for (size_t f = 0; f < numFaces; ++f)
		for (uint32_t r = ownedHead[f]; r != math::NO_ID; r = ownedNext[r])
			holder[r] = static_cast<uint32_t>(f);
	hint.assign(numVertices, math::NO_ID);
	near.assign(numVertices, -1.f);
	for (size_t v = 0; v < numVertices; ++v) {
		const uint32_t r = refIndex[v];
		if (r == math::NO_ID)
			continue;
		holder[r] = kOnVertex | static_cast<uint32_t>(v);
		// (the last of its faces: the queries of a vertex start from one)
		if (!reference.facesAt[r].empty()) {
			hint[v] = reference.facesAt[r].back();
			near[v] = 0;
		}
	}
	stamp.assign(numRef, 0);
	tentative.resize(numRef);
	slotStamp.assign(numFaces, 0);
	slotFan.resize(numFaces);
	// A face of the reference stands for itself; one that comes from an earlier
	// run may stand for anything in the part.
	least.assign(numFaces, reference.isInput || part.unmeasured ? std::numeric_limits<float>::max() : reference.smallest);
	for (size_t f = 0; f < numFaces; ++f) {
		const auto Take = [&](uint32_t r) { least[f] = reference.tolerance[r] > 0 ? std::min(least[f], reference.tolerance[r]) : 0.f; };
		for (int c = 0; c < 3; ++c)
			if (refIndex[part.faces[f][c]] != math::NO_ID)
				Take(refIndex[part.faces[f][c]]);
		for (uint32_t r = ownedHead[f]; r != math::NO_ID; r = ownedNext[r])
			Take(r);
	}
	if (!part.handsOver)
		return;
	startHolder = part.shared ? part.shared->holder : &part.refHolder;
	ASSERT(startHolder && startHolder->size() == numRef);
	outlineAt.reserve(part.outlineEdges.size());
	for (uint32_t i = 0; i < part.outlineEdges.size(); ++i) {
		const DecimatorPart::OutlineEdge& edge = part.outlineEdges[i];
		outlineAt.emplace(EdgeKey(edge.a, edge.b), i);
		for (uint32_t t = (*part.callerThroughHead)[edge.inside]; t != math::NO_ID; t = (*part.callerThroughPool)[t].next)
			outlineThrough.emplace_back(EdgeKey((*part.callerThroughPool)[t].ra, (*part.callerThroughPool)[t].rb), i);
	}
	std::sort(outlineThrough.begin(), outlineThrough.end());
}

bool DistanceBound::Check(const Collapse& collapse)
{
	GatherFan(collapse);
	MeasureFan();
	if (!HoldVertices(collapse) || !HoldEdges() || !CertifySpokes(collapse))
		return false;
	const bool survivorOpen = Open(collapse.v0) || Open(collapse.v1);
	for (FanFace& entry : fan)
		if (entry.kept && !CertifyFace(entry, survivorOpen))
			return false;
	for (FanFace& entry : fan)
		RaiseTo(entry.error, sampled);
	survivorRef = collapse.source != math::NO_ID ? refIndex[collapse.source] : uint32_t(math::NO_ID);
	return true;
}

// The faces the collapse changes, as they will be.
void DistanceBound::GatherFan(const Collapse& collapse)
{
	++checkId;
	fan.clear();
	wings.clear();
	beyond.clear();
	passes.clear();
	ratio = 0;
	ForgetSamples();
	ends[0] = collapse.v0;
	ends[1] = collapse.v1;
	survivorAt = collapse.at;
	survivorId = collapse.Survivor();
	EachChangedFace(halfMesh, collapse, [&](FIndex iF, const Face& face, VIndex mover, bool removed) {
		const uint32_t index = static_cast<uint32_t>(fan.size());
		FanFace& entry = fan.emplace_back();
		entry.fanIndex = index;
		entry.slot = faceSlot[iF];
		entry.face = iF;
		entry.kept = !removed;
		entry.error = 0;
		for (int c = 0; c < 3; ++c) {
			const bool moves = face[c] == mover;
			entry.ids[c] = moves ? VIndex(math::NO_ID) : face[c];
			entry.name[c] = moves ? survivorId : face[c];
			entry.corner[c] = moves ? collapse.at : part.vertices[face[c]];
			entry.spoke[c] = math::NO_ID;
			if (removed && face[c] != collapse.v0 && face[c] != collapse.v1)
				wings.push_back(face[c]);
		}
		slotStamp[entry.slot] = checkId;
		slotFan[entry.slot] = index;
		return true;
	});
}

// The planes and spheres that spare a distance, and the new edges: from the
// survivor to each vertex around it.
void DistanceBound::MeasureFan()
{
	neighbors.clear();
	for (FanFace& face : fan) {
		if (!face.kept)
			continue;
		face.center = (face.corner[0] + face.corner[1] + face.corner[2]) / Type(3);
		face.radius = std::sqrt(std::max({(face.corner[0] - face.center).squaredNorm(), (face.corner[1] - face.center).squaredNorm(), (face.corner[2] - face.center).squaredNorm()}));
		const Vertex normal = (face.corner[1] - face.corner[0]).cross(face.corner[2] - face.corner[0]);
		const Type length = normal.norm();
		face.normal = length > 0 ? Vertex(normal / length) : Vertex(Vertex::Zero());
		for (int c = 0; c < 3; ++c) {
			if (face.ids[c] == math::NO_ID)
				continue;
			const auto found = std::find(neighbors.begin(), neighbors.end(), face.ids[c]);
			face.spoke[c] = static_cast<uint32_t>(found - neighbors.begin());
			if (found == neighbors.end())
				neighbors.push_back(face.ids[c]);
		}
	}
}

// Reference to part, the vertices: those the changed faces held, and those the
// ends leave, each look for a face of the new fan.
bool DistanceBound::HoldVertices(const Collapse& collapse)
{
	points.clear();
	for (const VIndex mover : collapse.Movers())
		if (mover != math::NO_ID && mover != collapse.source && refIndex[mover] != math::NO_ID)
			points.push_back({refIndex[mover], math::NO_ID});
	for (uint32_t i = 0; i < fan.size(); ++i)
		for (uint32_t r = ownedHead[fan[i].slot]; r != math::NO_ID; r = ownedNext[r])
			points.push_back({r, i});
	for (Point& point : points) {
		const Vertex& q = reference.mesh.vertices[point.ref];
		const float tolerance = reference.tolerance[point.ref];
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
		stamp[point.ref] = checkId;
		tentative[point.ref] = owner;
		RaiseTo(fan[owner].error, std::sqrt(best));
		LowerTo(leastSeen, tolerance);
		RaiseRatio(best, tolerance);
	}
	return true;
}

// Reference to part, the edges: those at a vertex that changed hands, unless one
// face holds both ends, and those on record at a face that changes. Where an
// edge was found this close to a new edge, the point of the new edge there is as
// close to the triangles of the edge: noted for the other direction.
bool DistanceBound::HoldEdges()
{
	seen.clear();
	crossings.clear();
	for (const Point& point : points)
		for (const uint32_t face : reference.facesAt[point.ref]) {
			const Face& corners = reference.mesh.faces[face];
			const bool held[3] = {Changed(corners[0]), Changed(corners[1]), Changed(corners[2])};
			// each triangle once, at its first such corner
			if (corners[held[0] ? 0 : held[1] ? 1
			                                  : 2]
			    != point.ref)
				continue;
			if (held[0] && held[1] && held[2] && tentative[corners[0]] == tentative[corners[1]] && tentative[corners[1]] == tentative[corners[2]])
				continue;
			const float toleranceSq = reference.ToleranceSq(face);
			LowerTo(leastSeen, toleranceSq);
			for (int c = 0; c < 3; ++c) {
				const int next = (c + 1) % 3;
				if (!held[c] && !held[next])
					continue;
				if (held[c] && held[next] && tentative[corners[c]] == tentative[corners[next]])
					continue;
				const Cut* cut = EdgeCovered(corners[c], corners[next]);
				if (!cut)
					return false;
				NoteCut(*cut, face, toleranceSq);
			}
		}
	for (const FanFace& entry : fan)
		for (uint32_t t = throughHead[entry.slot]; t != math::NO_ID; t = throughPool[t].next) {
			const uint32_t ra = throughPool[t].ra, rb = throughPool[t].rb;
			// (one with an end that changed hands was taken above)
			if (!Changed(ra) && !Changed(rb) && !EdgeCovered(ra, rb))
				return false;
		}
	return true;
}

// What the cuts of a side of a reference triangle say of the new edges, where
// it holds for the tolerance of the triangle, the smallest of its three.
void DistanceBound::NoteCut(const Cut& cut, uint32_t face, float toleranceSq)
{
	for (unsigned i = 0; i < cut.count; ++i)
		if (cut.gap[i] * cut.gap[i] <= toleranceSq) {
			if (cut.along[i] <= 0)
				seen.push_back({cut.gap[i], face, toleranceSq});
			else
				crossings.push_back({cut.spoke[i], math::NO_ID, cut.along[i], {cut.gap[i], face, toleranceSq}});
		}
	if (cut.atSurvivor >= 0 && cut.atSurvivor * cut.atSurvivor <= toleranceSq)
		seen.push_back({cut.atSurvivor, face, toleranceSq});
}

// Part to reference, the new edges. The distance to one triangle is convex along
// a segment: between two points of a new edge that are within the tolerance of
// the same reference triangle, the edge is too. The points known are the
// survivor, those where reference edges were found next to the edge, and the
// vertex at its far end; a piece between two of them with no triangle in common
// is measured against the reference itself, SegmentWithin(). Inside a new face
// the gap to a reference that continues under it peaks at a vertex of one of the
// two surfaces or where their edges cross, which the edges cover; where the
// reference ends a face may have to be tested itself, CertifyFace().
bool DistanceBound::CertifySpokes(const Collapse& collapse)
{
	if (!CertifySurvivor(collapse))
		return false;
	Stop first(0, survivorHit);
	for (const Hit& hit : seen)
		first.Add(hit);
	spokeHead.assign(neighbors.size(), math::NO_ID);
	for (uint32_t i = 0; i < crossings.size(); ++i) {
		crossings[i].next = spokeHead[crossings[i].spoke];
		spokeHead[crossings[i].spoke] = i;
	}
	for (uint32_t spoke = 0; spoke < neighbors.size(); ++spoke) {
		// with one end in place, its edge to a wing is where it was
		if (!collapse.BothMove() && std::find(wings.begin(), wings.end(), neighbors[spoke]) != wings.end())
			continue;
		if (!CertifySpoke(spoke, first))
			return false;
	}
	return true;
}

// The survivor: where it was measured before, else the nearest of the triangles
// a cut found next to it, else of the faces its ends were nearest to, and only
// then a query.
bool DistanceBound::CertifySurvivor(const Collapse& collapse)
{
	if (collapse.source != math::NO_ID)
		return VertexHit(collapse.source, survivorHit);
	Hit nearest{std::numeric_limits<float>::max(), math::NO_ID, 0};
	for (const Hit& hit : seen)
		if (hit.distance < nearest.distance)
			nearest = hit;
	const uint32_t hints[2] = {hint[collapse.v0], hint[collapse.v1]};
	if (nearest.face == math::NO_ID)
		for (const uint32_t face : hints) {
			if (face == math::NO_ID || face == nearest.face)
				continue;
			const float toleranceSq = reference.ToleranceSq(face), distanceSq = reference.DistanceSq(face, collapse.at);
			if (distanceSq <= toleranceSq && distanceSq < nearest.distance * nearest.distance)
				nearest = {std::sqrt(distanceSq), face, toleranceSq};
		}
	if (nearest.face == math::NO_ID)
		return Query(collapse.at, hints[0] != math::NO_ID ? hints[0] : hints[1], survivorHit);
	survivorHit = nearest;
	Record(nearest.distance, nearest.toleranceSq);
	return true;
}

// One new edge, from the survivor outward through the points where reference
// edges were cut along it. An edge is cut once for each triangle it is a side
// of: two stops with a triangle in common lie along it.
bool DistanceBound::CertifySpoke(uint32_t spoke, const Stop& first)
{
	const VIndex neighbor = neighbors[spoke];
	Hit hitNeighbor;
	if (!VertexHit(neighbor, hitNeighbor))
		return false;
	stops.clear();
	for (uint32_t i = spokeHead[spoke]; i != math::NO_ID; i = crossings[i].next)
		stops.push_back(i);
	std::sort(stops.begin(), stops.end(), [this](uint32_t a, uint32_t b) { return crossings[a].along < crossings[b].along; });
	const Vertex& p = survivorAt;
	const Vertex& end = part.vertices[neighbor];
	Stop last = first;
	const auto Reach = [&](const Stop& stop) {
		return OnSameFace(last, stop) || SegmentWithin(p + (end - p) * last.along, last.hit[0], p + (end - p) * stop.along, stop.hit[0]);
	};
	for (size_t i = 0; i < stops.size();) {
		Stop stop(crossings[stops[i]].along);
		for (; i < stops.size() && crossings[stops[i]].along == stop.along; ++i)
			stop.Add(crossings[stops[i]].hit);
		if (!Reach(stop))
			return false;
		last = stop;
	}
	return (refIndex[neighbor] != math::NO_ID && OnCorner(last, refIndex[neighbor])) || Reach(Stop(1, hitNeighbor));
}

// The inside of a new face. Along an open edge the reference ends, and a new
// face there that is turned against it may reach over the gap beyond, where no
// vertex or edge of the reference speaks: such a face is tested whole. The
// reference ends under a face that a vertex of one of its open edges lies over,
// or that holds one, or that such an edge passes over. With no open edge across
// it a face lies over the reference all of it or none of it, which its middle
// tells, TurnedWithin(). With DecimatorPart::Options::wholeFaces every face is shown
// whole.
bool DistanceBound::CertifyFace(FanFace& entry, bool survivorOpen)
{
	bool open = survivorOpen;
	for (const VIndex v : entry.ids)
		open = open || (v != math::NO_ID && Open(v));
	if (!open && !part.options.wholeFaces)
		return true;
	pieces.resize(1);
	for (int c = 0; c < 3; ++c) {
		pieces[0].x[c] = entry.corner[c];
		if (entry.ids[c] == math::NO_ID)
			pieces[0].hit[c] = survivorHit;
		else if (!VertexHit(entry.ids[c], pieces[0].hit[c]))
			return false;
	}
	if (part.options.wholeFaces) {
		seeds.clear();
		for (const Point& point : points)
			if (point.owner == entry.fanIndex)
				seeds.push_back(point.ref);
		// Its sides: the new ones were measured by CertifySpoke(), and one that
		// is where it was is a side of this face or of one that goes.
		float known = sampled, smallest = leastSeen, whole;
		for (const FanFace& before : fan)
			if (!before.kept || before.slot == entry.slot) {
				RaiseTo(known, faceError[before.slot]);
				LowerTo(smallest, least[before.slot]);
			}
		if (!WholeWithin(known, smallest, std::max(entry.error, known), whole))
			return false;
		RaiseTo(entry.error, whole);
		return true;
	}
	if (!Turned(entry.normal))
		return true;
	bool ends = false;
	for (size_t i = 0; i < points.size() && !ends; ++i)
		ends = (points[i].owner == entry.fanIndex || Over(entry.corner, entry.normal, reference.mesh.vertices[points[i].ref])) && reference.OnOpenEdge(points[i].ref);
	for (size_t i = 0; i < passes.size() && !ends; ++i)
		ends = passes[i].slot == entry.slot && reference.OnOpenEdge(passes[i].ra) && reference.OnOpenEdge(passes[i].rb);
	return TurnedWithin(ends);
}

void DistanceBound::Commit()
{
	for (const FanFace& entry : fan)
		ownedHead[entry.slot] = math::NO_ID;
	for (const Point& point : points)
		Hold(fan[point.owner].slot, point.ref);
	// A face keeps what it stood at: its third edge is where it was and is not
	// measured again. The faces that go leave theirs to those that stay, which
	// take over their edges. And what all of them stood for, these do now.
	float left = 0, tolerance = leastSeen;
	for (const FanFace& entry : fan) {
		LowerTo(tolerance, least[entry.slot]);
		if (!entry.kept)
			RaiseTo(left, faceError[entry.slot]);
	}
	for (const FanFace& entry : fan)
		if (entry.kept)
			Stand(entry.slot, std::max(entry.error, left), tolerance);
	StandBeyond();
	// the edges on record at the faces before were followed again
	for (const FanFace& entry : fan)
		DropThrough(entry.slot);
	for (const Passed& one : passes)
		AddThrough(one.slot, one.ra, one.rb);
	RaiseTo(part.maxRatio, ratio);
}

void DistanceBound::Renumber(VIndex removed, VIndex survivor, const HalfMesh::RemovedData& removedData)
{
	SwapPop(refIndex, removed);
	SwapPop(hint, removed);
	SwapPop(near, removed);
	refIndex[survivor] = survivorRef;
	hint[survivor] = survivorHit.face;
	near[survivor] = survivorHit.distance;
	if (removed < refIndex.size() && refIndex[removed] != math::NO_ID)
		holder[refIndex[removed]] = kOnVertex | removed;
	if (survivorRef != math::NO_ID)
		holder[survivorRef] = kOnVertex | survivor;
	for (uint8_t i = 0; i < removedData.numFaces; ++i)
		if (removedData.faces[i] < faceSlot.size())
			slotFace[faceSlot[removedData.faces[i]]] = removedData.faces[i];
}

void DistanceBound::Finish()
{
	const auto InFaceOrder = [this](auto& row) {
		std::remove_reference_t<decltype(row)> ordered(faceSlot.size());
		for (size_t f = 0; f < faceSlot.size(); ++f)
			ordered[f] = row[faceSlot[f]];
		row = std::move(ordered);
	};
	InFaceOrder(ownedHead);
	InFaceOrder(faceError);
	InFaceOrder(throughHead);
	InFaceOrder(part.faceId);
}

// A face further out stands for the piece of a reference edge that was followed
// over it.
void DistanceBound::StandBeyond()
{
	for (const Beyond& one : beyond)
		Stand(one.slot, one.error, one.toleranceSq);
	beyond.clear();
}

void DistanceBound::DropThrough(uint32_t slot)
{
	for (uint32_t t = throughHead[slot]; t != math::NO_ID;) {
		const uint32_t next = throughPool[t].next;
		throughPool[t].next = throughFree;
		throughFree = t;
		t = next;
	}
	throughHead[slot] = math::NO_ID;
}

void DistanceBound::AddThrough(uint32_t slot, uint32_t ra, uint32_t rb)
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
	++part.counters.numThroughEdges;
#endif
}

// the reference at a point, starting at `face`; false beyond the tolerance
bool DistanceBound::Query(const Vertex& at, uint32_t face, Hit& hit)
{
	const TriangleBVH::NearestNeighbor nearest = reference.Nearest(at, face);
	if (!nearest.IsValid())
		return false;
	hit = {nearest.dist, nearest.idxFace, reference.ToleranceSq(nearest.idxFace)};
	if (!(hit.distance * hit.distance <= hit.toleranceSq))
		return false;
	Record(hit.distance, hit.toleranceSq);
	return true;
}

// the reference at a vertex that stays where it is: asked for once
bool DistanceBound::VertexHit(VIndex v, Hit& hit)
{
	if (near[v] < 0) {
		if (!Query(part.vertices[v], hint[v], hit))
			return false;
		hint[v] = hit.face;
		near[v] = hit.distance;
		return true;
	}
	hit = {near[v], hint[v], reference.ToleranceSq(hint[v])};
	Record(hit.distance, hit.toleranceSq);
	return true;
}

// whether two stops have a triangle in common: the edge between them is as close
// to it as they are
bool DistanceBound::OnSameFace(const Stop& last, const Stop& next)
{
	for (unsigned i = 0; i < next.count; ++i)
		for (unsigned j = 0; j < last.count; ++j)
			if (next.hit[i].face == last.hit[j].face) {
				Record(std::max(next.hit[i].distance, last.hit[j].distance), next.hit[i].toleranceSq);
				return true;
			}
	return false;
}

// The same for a stop and an end that sits on a corner of a triangle the stop is
// on, and so lies on that triangle.
bool DistanceBound::OnCorner(const Stop& stop, uint32_t r)
{
	for (unsigned i = 0; i < stop.count; ++i)
		if (reference.HasCorner(stop.hit[i].face, r)) {
			Record(stop.hit[i].distance, stop.hit[i].toleranceSq);
			return true;
		}
	return false;
}

// Whether the segment, with the reference known at its two ends by a face and a
// distance no smaller than the one to that face, lies within the tolerance of
// the reference.
bool DistanceBound::SegmentWithin(const Vertex& from, const Hit& hitFrom, const Vertex& to, const Hit& hitTo)
{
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
			Record(reachable, toleranceSq);
			continue;
		}
		// Along the piece the distance to each end's face is convex, so it
		// lies under the line between its two end values; the reference is
		// no further than the nearer face, and the lower of the two lines
		// is highest where they cross.
		const float across0 = std::sqrt(reference.DistanceSq(hit0.face, segment.x1)), across1 = std::sqrt(reference.DistanceSq(hit1.face, segment.x0));
		float at;
		const float highest = HighestOfLower(hit0.distance, across0 - hit0.distance, hit1.distance, across1 - hit1.distance, at);
		if (highest * highest <= toleranceSq) {
			Record(highest, toleranceSq);
			continue;
		}
		// a tolerance below the shortest piece is worth cutting down to; no
		// cut proves anything about a tolerance of zero
		const float shortest = toleranceSq > 0 ? std::min(reference.shortest, std::sqrt(toleranceSq)) : reference.shortest;
		if (!(length > shortest) || ++cuts > kMostCuts)
			return false;
		// cut where the bound is weakest, away from the ends
		const Vertex middle = segment.x0 + (segment.x1 - segment.x0) * std::clamp(at, 0.25f, 0.75f);
		Hit hitMiddle;
		if (!Query(middle, hit0.face, hitMiddle))
			return false;
		segments.push_back({segment.x0, middle, hit0, hitMiddle});
		segments.push_back({middle, segment.x1, hitMiddle, hit1});
	}
	return true;
}

#ifdef HALFMESH_TEST_HOOKS
bool DistanceBound::TriangleWithinForTest(const Vertex corners[3])
{
	sampled = ratio = 0;
	pieces.resize(1);
	for (int c = 0; c < 3; ++c) {
		pieces[0].x[c] = corners[c];
		if (!Query(corners[c], math::NO_ID, pieces[0].hit[c]))
			return false;
	}
	return PiecesWithin();
}

bool TriangleWithinForTest(const std::vector<HalfMesh::Vertex>& vertices, const std::vector<HalfMesh::Face>& faces, float tolerance, const HalfMesh::Vertex corners[3])
{
	DecimatorPart part;
	part.vertices = vertices;
	part.faces = faces;
	part.vertexId.resize(vertices.size());
	std::iota(part.vertexId.begin(), part.vertexId.end(), 0u);
	part.refTolerance.assign(vertices.size(), tolerance * tolerance);
	HalfMesh halfMesh;
	if (!halfMesh.Build(static_cast<HalfMesh::VIndex>(vertices.size()), part.faces))
		return false;
	std::vector<uint32_t> faceSlot;
	return DistanceBound(part, halfMesh, faceSlot).TriangleWithinForTest(corners);
}
#endif

} // namespace detail
} // namespace halfmesh
