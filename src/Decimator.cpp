/*
* Decimator.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The bounded collapse loop: which edge goes next, where its survivor stands,
// what refuses it, and keeping the rows of the part. The distance bound itself
// is DistanceBound.h.

#include "Decimator.h"

#include "Collapse.h"
#include "DecimatorQuadrics.h"
#include "DistanceBound.h"
#include "SurfaceGap.h"

#include <halfmesh/PriorityQueue.h>
#include <halfmesh/Util/Assert.h>
#include <halfmesh/Util/Geometry.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <optional>

namespace halfmesh {
namespace detail {

namespace {

typedef HalfMesh::Type Type;
typedef HalfMesh::Vertex Vertex;
typedef HalfMesh::Face Face;
typedef HalfMesh::VIndex VIndex;
typedef HalfMesh::FIndex FIndex;
typedef HalfMesh::EIndex EIndex;
typedef HalfMesh::HIndex HIndex;
typedef DecimatorPart::Quadric Quadric;
typedef Eigen::Matrix<double, 3, 1> Vector;
typedef real EdgeCost;

// the largest cosine of a triangle's corners: its smallest angle
double MaxCornerCos(const Vector& a, const Vector& b, const Vector& c)
{
	const Vector ab = b - a, bc = c - b, ca = a - c;
	const double lab = ab.norm(), lbc = bc.norm(), lca = ca.norm();
	if (!(lab > 0) || !(lbc > 0) || !(lca > 0))
		return 1.0;
	return std::max({-ab.dot(ca) / (lab * lca), -bc.dot(ab) / (lbc * lab), -ca.dot(bc) / (lca * lbc)});
}

double SegmentDistanceSq(const Vector& point, const Vector& a, const Vector& b)
{
	const Vector ab = b - a;
	const double lenSq = ab.squaredNorm();
	const double t = lenSq > 0 ? std::clamp((point - a).dot(ab) / lenSq, 0.0, 1.0) : 0.0;
	return (point - (a + ab * t)).squaredNorm();
}

// The bound is compared with the mean squared distance to the planes the merged
// quadric accumulated (its error over its plane weight), so a vertex that
// absorbed many collapses is held to the same distance as a fresh one. The
// queue orders by the raw error.
bool WithinBound(const Quadric& quadric, EdgeCost cost, float bound)
{
	const real weight = quadric.Weight();
	return cost <= bound * (weight > 0 ? weight : real(1));
}

double CosOfDegrees(float degrees) { return std::cos(double(degrees) * std::numbers::pi / 180); }

// One run of Decimate().
class Decimation
{
	public:
	explicit Decimation(DecimatorPart& part) :
	    part(part) {}
	// false when the part is not one to decimate
	bool Start();
	void Run();
	void Finish();

	private:
	// where an edge would collapse to, and at what cost
	struct Candidate
	{
		bool valid{false};
		VIndex keep{math::NO_ID}, removed{math::NO_ID}; // as in Collapse
		Quadric::Point3 point;
		EdgeCost cost{0};
	};
	// The lists of input vertices that merge in a collapse along an open edge,
	// DecimatorPart::chainHead, and the vertex that gets the result; no owner: none.
	struct Chain
	{
		VIndex owner{math::NO_ID};
		uint32_t lists[2]{math::NO_ID, math::NO_ID};
		uint32_t last{math::NO_ID}; // the end of the first
	};
	// which of two vertices stays where it is: the higher
	enum class Rank : uint8_t { Interior,
		                        Boundary,
		                        Locked };

	bool IsLocked(VIndex v) const { return !(part.bound[v] > 0); }
	bool IsFrozen(VIndex v) const { return !part.frozen.empty() && part.frozen[v]; }
	Rank RankOf(VIndex v) const { return IsLocked(v) ? Rank::Locked : halfMesh.VIsBoundary(v) ? Rank::Boundary
		                                                                                      : Rank::Interior; }
	// what a collapse is tested against; the bound itself unless the caller gave
	// what is left of it
	const std::vector<float>& Tolerances() const { return part.tolerance.empty() ? part.bound : part.tolerance; }
	// the tolerance of an edge: the smaller of its ends that are not locked
	float ToleranceOf(VIndex v0, VIndex v1) const
	{
		const std::vector<float>& tolerances = Tolerances();
		return IsLocked(v0) ? tolerances[v1] : IsLocked(v1) ? tolerances[v0]
		                                                    : std::min(tolerances[v0], tolerances[v1]);
	}

	Candidate Evaluate(EIndex iE) const;
	bool Accept(EIndex iE, Collapse& collapse, Chain& chain);
	bool KeepsSurface(EIndex iE) const;
	bool JoinsCopies(VIndex v0, VIndex v1) const;
	bool ShapeFits(EIndex iE, const Collapse& collapse) const;
	bool GuardsPass(const Collapse& collapse) const;
	bool StepFits(const Collapse& collapse, const Quadric::Point3& point);
	bool PlacesStayNear(const Collapse& collapse) const;
	bool JoinsBeyondLock(const Collapse& collapse) const;
	bool ChainFits(EIndex iE, const Collapse& collapse, Chain& chain);
	VIndex OpenNeighbor(VIndex v, bool next) const;
	// of an open-edge vertex that has not moved. (A part that is its own reference
	// has no row of tolerances under the distance bound; against a caller's
	// reference a vertex need not sit on one of that.)
	float ChainTolerance(VIndex v) const { return distanceBound && part.tolerance.empty() ? distanceBound->Tolerance(v) : Tolerances()[v]; }

	VIndex Merge(EIndex iE, const Collapse& collapse, const Chain& chain);
	void MergeChains(const Collapse& collapse, const Chain& chain);
	void MeasurePlane(FIndex iF);
	void RefreshQuadrics(VIndex v);
	void RefreshAround(VIndex survivor);
	void Requeue(VIndex survivor);

	DecimatorPart& part;
	HalfMesh halfMesh;
	std::vector<uint32_t> faceSlot;
	std::optional<DistanceBound> distanceBound;
	// distance bound: the plane and the normal of each face as it is now, by slot
	std::vector<Quadric> facePlanes;
	std::vector<Eigen::Matrix<real, 3, 1>> faceNormals;
	HeightGap heightGap;
	TPriorityQueue<EIndex, EdgeCost> queue;
	bool regularized{false};
	bool foldGuarded{false}, guarded{false}; // by the normal change; by that or the smallest angle
	double cosNormalChange{-2}, cosMinAngle{2}; // of the limits; past any cosine: none
	double sinSqMinAngle{0}; // a little over
};

bool Decimation::Start()
{
	const size_t numVertices = part.vertices.size();
	if (!halfMesh.Build(static_cast<VIndex>(numVertices), part.faces))
		return false;
	// (no early way out for a part already at its target: a run that continues
	// from this one needs its quadrics and its error rows all the same)
	if (part.options.distance) {
		distanceBound.emplace(part, halfMesh, faceSlot);
		halfMesh.faceMirror.values = &faceSlot;
		if (part.record == DecimatorPart::Record::None && !distanceBound->Adopt(part.offending))
			return false;
		facePlanes.resize(halfMesh.FSize());
		faceNormals.resize(halfMesh.FSize());
		for (FIndex iF = 0; iF < halfMesh.FSize(); ++iF)
			MeasurePlane(iF);
	} else {
		halfMesh.faceMirror.values = &part.faceId;
	}
	if (part.quadrics.empty() || distanceBound)
		BuildQuadrics(halfMesh, part.vertices, part.quadrics, part.lines, part.options.regularize);
	regularized = !part.lines.empty();
	ASSERT(!regularized || part.lines.size() == numVertices);
	if (part.options.maxNormalChange > 0)
		cosNormalChange = CosOfDegrees(part.options.maxNormalChange);
	foldGuarded = cosNormalChange > -2;
	if (part.options.minAngle > 0) {
		cosMinAngle = CosOfDegrees(part.options.minAngle);
		sinSqMinAngle = (1 - cosMinAngle * cosMinAngle) * (1 + 1e-6);
	}
	guarded = foldGuarded || cosMinAngle < 2;

	const EIndex numEdges = halfMesh.ESize();
	queue.reserve(numEdges);
	// the relabeling addresses the whole initial key range, queued or not
	queue.ReserveKeys(numEdges);
	for (EIndex iE = 0; iE < numEdges; ++iE) {
		if (!part.seed.empty() && !part.seed[halfMesh.EFirstVertex(iE)] && !part.seed[halfMesh.ESecondVertex(iE)])
			continue;
		const Candidate candidate = Evaluate(iE);
		if (candidate.valid)
			queue.emplace(iE, candidate.cost);
	}
	part.seed = std::vector<uint8_t>();
	return true;
}

void Decimation::Run()
{
	while (halfMesh.FSize() > part.options.targetFaces && !queue.empty()) {
		const EIndex iE = queue.peek().key;
		Collapse collapse;
		Chain chain;
		if (!Accept(iE, collapse, chain)) {
			queue.pop();
			continue;
		}
		const VIndex survivor = Merge(iE, collapse, chain);
		if (distanceBound)
			RefreshAround(survivor);
		Requeue(survivor);
	}
}

void Decimation::Finish()
{
	part.faces.resize(halfMesh.FSize());
	for (FIndex iF = 0; iF < halfMesh.FSize(); ++iF)
		part.faces[iF] = halfMesh.F(iF);
	if (distanceBound) {
		distanceBound->Finish();
		return;
	}
	part.error.resize(part.vertices.size());
	for (size_t v = 0; v < part.vertices.size(); ++v) {
		const Quadric& planes = part.quadrics[v];
		const real weight = planes.Weight();
		const real meanSq = weight > 0 ? (planes * Quadric::Point3(part.vertices[v].cast<real>())) / weight : real(0);
		part.error[v] = (part.spent.empty() ? 0.f : part.spent[v]) + static_cast<float>(std::sqrt(std::max(meanSq, real(0))));
	}
}

Decimation::Candidate Decimation::Evaluate(EIndex iE) const
{
	Candidate candidate;
	const auto [v0, v1] = halfMesh.EVertices(iE);
	if (IsFrozen(v0) || IsFrozen(v1))
		return candidate;
	const Rank rank0 = RankOf(v0), rank1 = RankOf(v1);
	if (rank0 == Rank::Locked && rank1 == Rank::Locked)
		return candidate;
	// the regularizer joins the planes for the order and the place, and stays
	// out of the bound
	const Quadric planes = part.quadrics[v0] + part.quadrics[v1];
	const Quadric quadric = regularized ? planes + part.lines[v0] + part.lines[v1] : planes;
	const Quadric::Point3 p0 = part.vertices[v0].cast<real>(), p1 = part.vertices[v1].cast<real>();
	if (rank0 == Rank::Interior && rank1 == Rank::Interior) {
		candidate.point = quadric.ComputeOptimalPoint(p0, p1);
		candidate.cost = static_cast<EdgeCost>(quadric * candidate.point);
	} else {
		bool keep0 = rank0 > rank1;
		if (rank0 == rank1)
			keep0 = static_cast<EdgeCost>(quadric * p0) <= static_cast<EdgeCost>(quadric * p1);
		candidate.keep = keep0 ? v0 : v1;
		candidate.removed = keep0 ? v1 : v0;
		candidate.point = keep0 ? p0 : p1;
		candidate.cost = static_cast<EdgeCost>(quadric * candidate.point);
		// a vertex on an open edge leaves only along that edge
		if (halfMesh.VIsBoundary(candidate.removed) && !halfMesh.EIsBoundary(iE))
			return candidate;
	}
	// Under the distance bound this only sorts out: the quadrics are those of the
	// faces as they are, and a point a tolerance off them in the mean is one that
	// test hardly ever takes.
	candidate.valid = WithinBound(planes, regularized ? static_cast<EdgeCost>(planes * candidate.point) : candidate.cost, ToleranceOf(v0, v1));
	return candidate;
}

// Whether an edge may go, and as which collapse.
bool Decimation::Accept(EIndex iE, Collapse& collapse, Chain& chain)
{
	if (!halfMesh.EIsCollapseValidTopologically(iE) || !KeepsSurface(iE))
		return false;
	const auto [v0, v1] = halfMesh.EVertices(iE);
	if (!part.copyOf.empty() && JoinsCopies(v0, v1))
		return false;
	// the solve of when the edge was costed, unless the distance bound has built
	// the quadrics of its vertices again since
	const Candidate candidate = Evaluate(iE);
	if (!candidate.valid)
		return false;
	const std::vector<Vertex>& vertices = part.vertices;
	collapse = {v0, v1, candidate.keep, candidate.removed, candidate.keep != math::NO_ID ? vertices[candidate.keep] : Vertex(candidate.point.cast<Type>()), math::NO_ID};
	// under the distance bound two vertices merge at one of them or at their
	// optimal point, whichever the bound takes
	const bool endsToTry = distanceBound && collapse.BothMove();
	if (!endsToTry && !ShapeFits(iE, collapse))
		return false;
	if (!distanceBound && ((part.options.maxStep > 0 && !StepFits(collapse, candidate.point)) || (part.options.leaveWithin > 0 && !PlacesStayNear(collapse))))
		return false;
	if (JoinsBeyondLock(collapse) || !ChainFits(iE, collapse, chain))
		return false;
	const auto StandsOn = [&](VIndex v) { return std::memcmp(collapse.at.data(), vertices[v].data(), sizeof(Vertex)) == 0; };
	collapse.source = !collapse.BothMove() ? collapse.keep : StandsOn(v0) ? v0
	                                                     : StandsOn(v1)   ? v1
	                                                                      : VIndex(math::NO_ID);
	if (!distanceBound)
		return true;
	if (endsToTry) {
		// At an end first, the one with the lower error before the other: half as
		// many faces change as at the optimal point, and with them what there is
		// to measure.
		const Quadric planes = part.quadrics[v0] + part.quadrics[v1];
		const bool first0 = planes * Quadric::Point3(vertices[v0].cast<real>()) <= planes * Quadric::Point3(vertices[v1].cast<real>());
		for (const VIndex keep : {first0 ? v0 : v1, first0 ? v1 : v0}) {
			const Collapse atEnd{v0, v1, keep, keep == v0 ? v1 : v0, vertices[keep], keep};
			if (ShapeFits(iE, atEnd) && distanceBound->Check(atEnd)) {
				collapse = atEnd;
				return true;
			}
		}
	}
	return (!endsToTry || ShapeFits(iE, collapse)) && distanceBound->Check(collapse);
}

// A closed tetrahedron collapses into two faces back to back, and those into
// nothing: the link condition allows both, and neither leaves a surface.
bool Decimation::KeepsSurface(EIndex iE) const
{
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
}

// Two copies of one vertex are one where the piece goes back, which the link
// condition here does not see: DecimatorPart::copyOf.
bool Decimation::JoinsCopies(VIndex v0, VIndex v1) const
{
	for (const VIndex a : halfMesh.VAdjacentVertices(v0)) {
		if (part.copyOf[a] == math::NO_ID)
			continue;
		for (const VIndex b : halfMesh.VAdjacentVertices(v1))
			if (b != a && part.copyOf[b] == part.copyOf[a])
				return true;
	}
	return false;
}

// The normal-change guard is the fold test; without it the structure's own test
// stands in, which also refuses very unequal neighbors and with them the
// collapse that would remove a needle.
bool Decimation::ShapeFits(EIndex iE, const Collapse& collapse) const
{
	return (foldGuarded || halfMesh.EIsCollapseValidGeometrically(iE, collapse.at, part.vertices)) && (!guarded || GuardsPass(collapse));
}

// None of the faces a collapse changes may turn too far, and their worst corner
// must not get worse once it is bad.
bool Decimation::GuardsPass(const Collapse& collapse) const
{
	const std::vector<Vertex>& vertices = part.vertices;
	const Vector to = collapse.at.cast<double>();
	double worstNew = -1;
	const bool turnsLittle = EachChangedFace(halfMesh, collapse, [&](FIndex, const Face& face, VIndex mover, bool removed) {
		if (removed)
			return true;
		const Vector a = vertices[face[0]].cast<double>(), b = vertices[face[1]].cast<double>(), c = vertices[face[2]].cast<double>();
		const Vector na = face[0] == mover ? to : a, nb = face[1] == mover ? to : b, nc = face[2] == mover ? to : c;
		const Vector normalOld = (b - a).cross(c - a), normalNew = (nb - na).cross(nc - na);
		const double lenOld = normalOld.norm(), lenNew = normalNew.norm();
		if (!(lenNew > 0))
			return false; // a face without area
		if (lenOld > 0 && normalOld.dot(normalNew) < cosNormalChange * lenOld * lenNew)
			return false;
		// (the sine and the cosine of the smallest angle, by the sides at it)
		const double ab = (nb - na).squaredNorm(), bc = (nc - nb).squaredNorm(), ca = (na - nc).squaredNorm();
		if (cosMinAngle < 1 && lenNew * lenNew * std::min({ab, bc, ca}) <= sinSqMinAngle * ab * bc * ca)
			worstNew = std::max(worstNew, MaxCornerCos(na, nb, nc));
		return true;
	});
	if (!turnsLittle)
		return false;
	if (!(worstNew > cosMinAngle))
		return true;
	double worstOld = -1;
	EachChangedFace(halfMesh, collapse, [&](FIndex, const Face& face, VIndex, bool) {
		worstOld = std::max(worstOld, MaxCornerCos(vertices[face[0]].cast<double>(), vertices[face[1]].cast<double>(), vertices[face[2]].cast<double>()));
		return true;
	});
	return !(worstNew > worstOld);
}

// DecimatorPart::Options::maxStep. The quadric bound holds the mean over the planes a
// vertex merged, and one collapse may still move the surface far: the faces after
// it are held to this many tolerances of the faces before. Faces that fold over
// each other cannot be compared. `point` is where the survivor stands, before it
// was rounded.
bool Decimation::StepFits(const Collapse& collapse, const Quadric::Point3& point)
{
	const float tolerance = ToleranceOf(collapse.v0, collapse.v1);
	if (part.options.stepAbove > 0) {
		// (the far steps are those of the collapses near the bound)
		const Quadric planes = part.quadrics[collapse.v0] + part.quadrics[collapse.v1];
		if (WithinBound(planes, static_cast<EdgeCost>(planes * point), part.options.stepAbove * tolerance))
			return true;
	}
	const float gap = heightGap(halfMesh, part.vertices, collapse);
	return gap >= 0 ? !(gap * gap > part.options.maxStep * part.options.maxStep * tolerance) : gap == kGapOpen;
}

// DecimatorPart::Options::leaveWithin: whether the input places the collapse takes a
// vertex out of stay near the faces after it.
bool Decimation::PlacesStayNear(const Collapse& collapse) const
{
	const auto StaysNear = [&](const Vertex& place, float limit) {
		// (the survivor is a corner of every new face)
		if ((place - collapse.at).squaredNorm() <= limit)
			return true;
		for (const VIndex end : {collapse.v0, collapse.v1})
			for (const FIndex iF : halfMesh.VAdjacentFaces(end)) {
				const Face face = halfMesh.F(iF);
				if (collapse.Removes(face))
					continue;
				Vertex corner[3];
				for (int c = 0; c < 3; ++c)
					corner[c] = face[c] == collapse.v0 || face[c] == collapse.v1 ? collapse.at : part.vertices[face[c]];
				if (math::DistanceBetweenTriangleAndPointSquared<Type>(corner[0], corner[1], corner[2], place, nullptr) <= limit)
					return true;
			}
		return false;
	};
	for (const VIndex mover : collapse.Movers())
		if (mover != math::NO_ID && !part.moved[mover] && !StaysNear(part.vertices[mover], part.options.leaveWithin * Tolerances()[mover]))
			return false;
	return true;
}

// Onto a locked vertex: no new edge may join it to another vertex that stays,
// whose faces elsewhere this piece may not see.
bool Decimation::JoinsBeyondLock(const Collapse& collapse) const
{
	if (collapse.BothMove() || !IsLocked(collapse.keep))
		return false;
	for (const VIndex neighbor : halfMesh.VAdjacentVertices(collapse.removed)) {
		if (neighbor == collapse.keep || (!IsLocked(neighbor) && !IsFrozen(neighbor)))
			continue;
		bool adjacent = false;
		for (const VIndex other : halfMesh.VAdjacentVertices(collapse.keep))
			adjacent = adjacent || other == neighbor;
		if (!adjacent)
			return true;
	}
	return false;
}

// Along an open edge: every input vertex the new open edge stands for must stay
// within its own tolerance of it.
bool Decimation::ChainFits(EIndex iE, const Collapse& collapse, Chain& chain)
{
	if (collapse.BothMove() || !halfMesh.EIsBoundary(iE))
		return true;
	// the other open edge of the removed vertex joins this one
	const bool removeTail = collapse.removed == halfMesh.HeTailVertex(halfMesh.EHalfedge(iE));
	const VIndex far = OpenNeighbor(collapse.removed, !removeTail);
	if (far == math::NO_ID || far == collapse.keep)
		return false;
	const std::vector<Vertex>& vertices = part.vertices;
	if (part.chainHead.empty())
		part.chainHead.assign(vertices.size(), math::NO_ID);
	chain.owner = removeTail ? far : collapse.keep;
	chain.lists[0] = part.chainHead[chain.owner];
	chain.lists[1] = part.chainHead[collapse.removed];
	const Vector from = vertices[chain.owner].cast<double>(), to = vertices[removeTail ? collapse.keep : far].cast<double>();
	if (!(SegmentDistanceSq(vertices[collapse.removed].cast<double>(), from, to) <= ChainTolerance(collapse.removed)))
		return false;
	for (int l = 0; l < 2; ++l)
		for (uint32_t node = chain.lists[l]; node != math::NO_ID; node = part.chainPool[node].next) {
			if (!(SegmentDistanceSq(part.chainPool[node].position.cast<double>(), from, to) <= part.chainPool[node].bound))
				return false;
			if (l == 0)
				chain.last = node;
		}
	return true;
}

// The open edge next to a vertex, on either side: the vertex it goes to, or the
// one it comes from, in the winding of its face.
VIndex Decimation::OpenNeighbor(VIndex v, bool next) const
{
	for (const EIndex iE : halfMesh.VAdjacentEdges(v)) {
		if (!halfMesh.EIsBoundary(iE))
			continue;
		const HIndex inFace = halfMesh.EHalfedge(iE);
		const VIndex tail = halfMesh.HeTailVertex(inFace), head = halfMesh.HeHeadVertex(inFace);
		if (next ? tail == v : head == v)
			return next ? head : tail;
	}
	return math::NO_ID;
}

// Does the collapse, and gives the survivor the row of both ends. Returns its
// index.
VIndex Decimation::Merge(EIndex iE, const Collapse& collapse, const Chain& chain)
{
	const VIndex v0 = collapse.v0, v1 = collapse.v1;
	std::vector<float>& bounds = part.bound;
	MergeChains(collapse, chain);
	if (distanceBound)
		distanceBound->Commit();
	// A survivor holds the tighter of the two bounds, also when it stays in
	// place, since it stands for both from here on. A locked one stays locked,
	// and holds it below zero when it holds one.
	const bool keptLocked = !collapse.BothMove() && IsLocked(collapse.keep);
	float bound = keptLocked ? bounds[collapse.keep] : std::min(bounds[v0], bounds[v1]);
	if (keptLocked && bound < 0)
		bound = std::max(bound, -bounds[collapse.removed]);
	const float tolerance = keptLocked ? Tolerances()[collapse.keep] : std::min(Tolerances()[v0], Tolerances()[v1]);
	const float spent = part.spent.empty() ? 0.f : std::max(part.spent[v0], part.spent[v1]);
	const uint32_t id = part.vertexId[collapse.source != math::NO_ID ? collapse.source : v0];
	const uint8_t moved = collapse.source != math::NO_ID ? part.moved[collapse.source] : uint8_t(1);
	const Quadric planes = part.quadrics[v0] + part.quadrics[v1];
	const Quadric line = regularized ? part.lines[v0] + part.lines[v1] : Quadric();
	// the survivor's own open edge, when it has one
	const uint32_t chainKept = part.chainHead.empty() || collapse.BothMove() ? uint32_t(math::NO_ID) : part.chainHead[collapse.keep];

	// ERemove renumbers by moving the last vertex, edges and faces into the
	// freed slots; every parallel array mirrors it in the same order
	HalfMesh::RemovedData removedData;
	const VIndex survivor = halfMesh.ERemove(iE, removedData);
	ASSERT(removedData.numVerts == 1);
	const VIndex removed = removedData.verts[0];
	if (distanceBound)
		distanceBound->Renumber(removed, survivor, removedData);
	const auto Give = [&](auto& row, const auto& value) {
		if (row.empty())
			return;
		SwapPop(row, removed);
		row[survivor] = value;
	};
	Give(part.vertices, collapse.at);
	Give(part.quadrics, planes);
	Give(part.lines, line);
	Give(bounds, bound);
	Give(part.tolerance, tolerance);
	Give(part.spent, spent);
	Give(part.vertexId, id);
	Give(part.moved, moved);
	Give(part.frozen, uint8_t(0));
	Give(part.chainHead, chainKept);
	if (!part.copyOf.empty())
		SwapPop(part.copyOf, removed);
	for (uint8_t i = 0; i < removedData.numEdges; ++i) {
		queue.pop(removedData.edges[i]);
		queue.move(halfMesh.ESize() + (removedData.numEdges - 1 - i), removedData.edges[i]);
	}
	return survivor;
}

// The removed vertex, then the first list, then the second.
void Decimation::MergeChains(const Collapse& collapse, const Chain& chain)
{
	if (chain.owner == math::NO_ID)
		return;
	const uint32_t merged = static_cast<uint32_t>(part.chainPool.size());
	part.chainPool.push_back({part.vertices[collapse.removed], ChainTolerance(collapse.removed), chain.lists[0] != math::NO_ID ? chain.lists[0] : chain.lists[1]});
	if (chain.last != math::NO_ID)
		part.chainPool[chain.last].next = chain.lists[1];
	part.chainHead[chain.owner] = merged;
	part.chainHead[collapse.removed] = math::NO_ID;
}

void Decimation::MeasurePlane(FIndex iF)
{
	const Face face = halfMesh.F(iF);
	const uint32_t slot = faceSlot[iF];
	facePlanes[slot] = PlaneQuadric(part.vertices[face[0]], part.vertices[face[1]], part.vertices[face[2]], faceNormals[slot]);
}

// Under the distance bound the quadrics only order and place, and they do both
// best when they describe the faces as they are now, not all the faces that ever
// merged. A frozen vertex is no end of a candidate, and the piece may not have
// all its faces.
void Decimation::RefreshAround(VIndex survivor)
{
	for (const FIndex iF : halfMesh.VAdjacentFaces(survivor))
		MeasurePlane(iF);
	RefreshQuadrics(survivor);
	for (const VIndex neighbor : halfMesh.VAdjacentVertices(survivor))
		if (!IsFrozen(neighbor))
			RefreshQuadrics(neighbor);
}

// BuildQuadrics() for one vertex, from the planes at hand.
void Decimation::RefreshQuadrics(VIndex v)
{
	Quadric planes(0, 0, 0, 0), line(0, 0, 0, 0);
	Regularizer regularizer;
	const bool open = halfMesh.VIsBoundary(v);
	for (const FIndex iF : halfMesh.VAdjacentFaces(v)) {
		const Eigen::Matrix<real, 3, 1>& normal = faceNormals[faceSlot[iF]];
		planes += facePlanes[faceSlot[iF]];
		regularizer.Add(normal);
		if (!open)
			continue;
		for (const HIndex iHe : halfMesh.FAdjacentHalfedges(iF)) {
			if (!halfMesh.EHeIsBoundary(iHe))
				continue;
			const VIndex tail = halfMesh.HeTailVertex(iHe), head = halfMesh.HeHeadVertex(iHe);
			if (tail == v || head == v)
				line += OpenEdgeQuadric(part.vertices[tail], part.vertices[head], normal);
		}
	}
	part.quadrics[v] = planes;
	if (!regularized)
		return;
	regularizer.AddTo(line, part.vertices[v], part.options.regularize);
	part.lines[v] = line;
}

// The edges a collapse gives another cost, or another try.
void Decimation::Requeue(VIndex survivor)
{
	for (const EIndex iE : halfMesh.VAdjacentEdges(survivor)) {
		const Candidate candidate = Evaluate(iE);
		if (!candidate.valid)
			queue.pop(iE); // now: nothing asks for the bound of one that waits
		else if (queue.contains(iE))
			queue.update(iE, candidate.cost);
		else
			queue.emplace(iE, candidate.cost);
	}
	if (!distanceBound)
		return;
	// The faces at the neighbors changed too, and with them what the distance
	// test of their other edges sees: one that was refused gets another try.
	// One that waits keeps its place in the queue.
	for (const VIndex neighbor : halfMesh.VAdjacentVertices(survivor))
		for (const EIndex iE : halfMesh.VAdjacentEdges(neighbor)) {
			if (queue.contains(iE) || halfMesh.EFirstVertex(iE) == survivor || halfMesh.ESecondVertex(iE) == survivor)
				continue;
			const Candidate candidate = Evaluate(iE);
			if (candidate.valid)
				queue.emplace(iE, candidate.cost);
		}
}

} // namespace

bool Decimate(DecimatorPart& part)
{
	const size_t numVertices = part.vertices.size();
	ASSERT(part.bound.size() == numVertices && part.vertexId.size() == numVertices);
	ASSERT(part.moved.empty() || part.moved.size() == numVertices);
	ASSERT(part.seed.empty() || part.seed.size() == numVertices);
	ASSERT(part.quadrics.empty() || part.quadrics.size() == numVertices);
	ASSERT(part.frozen.empty() || part.frozen.size() == numVertices);
	ASSERT(part.copyOf.empty() || part.copyOf.size() == numVertices);
	ASSERT(part.chainHead.empty() || part.chainHead.size() == numVertices);
	ASSERT(part.tolerance.empty() || part.tolerance.size() == numVertices);
	ASSERT(part.spent.empty() || part.spent.size() == numVertices);
	ASSERT(part.faceId.size() == part.faces.size());
	if (part.moved.empty())
		part.moved.assign(numVertices, 0);
	if (part.faces.empty())
		return true;
	Decimation run(part);
	if (!run.Start())
		return false;
	run.Run();
	run.Finish();
	return true;
}

bool RecordEdges(DecimatorPart& part, OutlineExits& exits)
{
	ASSERT(part.outline);
	HalfMesh halfMesh;
	if (!halfMesh.Build(static_cast<VIndex>(part.vertices.size()), part.faces))
		return false;
	std::vector<uint32_t> faceSlot;
	DistanceBound bound(part, halfMesh, faceSlot);
	bound.RecordEdges(exits);
	return true;
}

} // namespace detail
} // namespace halfmesh
