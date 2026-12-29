/*
* DecimatePart.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The split of the vertices a part pinches at, and the two phases of a part
// under the distance bound.

#include "DecimatePart.h"
#include "FanSplit.h"
#include "IndexUtils.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <optional>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

// The share of each squared tolerance the first phase works to, a power of two
// for a bound to scale there and back unchanged, and how often that phase is
// run before the part is decimated in one. A collapse of that phase beyond
// `kFirstFree` of its bound is where the surface strays: it is held to
// `kFirstStep` of the phase's tolerances a step, which the collapses within go
// without.
constexpr float kFirstShare = 0.125f;
constexpr float kFirstFree = 0.5f;
constexpr float kFirstStep = std::numbers::sqrt2_v<float>;
constexpr unsigned kMostAttempts = 5;

// Give each fan of faces around a vertex its own copy of the vertex, its rows
// included, in a piece cut from a manifold mesh: it can pinch only at the
// vertices of its outline, the frozen ones. The copies are frozen too and named
// in `copyOf`, so they neither move apart nor come to share a neighbor.
void SplitPinchedVertices(DecimatorPart& part)
{
	// the corners at each frozen vertex, in face order
	std::vector<std::pair<VIndex, uint32_t>> at;
	for (size_t f = 0; f < part.faces.size(); ++f)
		for (int k = 0; k < 3; ++k)
			if (part.frozen[part.faces[f][k]])
				at.emplace_back(part.faces[f][k], static_cast<uint32_t>(f * 3 + k));
	std::sort(at.begin(), at.end());
	const size_t numBefore = part.vertices.size();
	std::vector<VIndex> origins(numBefore); // the vertex each one is, or is a copy of
	std::iota(origins.begin(), origins.end(), VIndex(0));
	FanSplitter splitter;
	std::vector<FanCorner> ring;
	std::vector<uint32_t> fan;
	for (size_t begin = 0, end; begin < at.size(); begin = end) {
		for (end = begin + 1; end < at.size() && at[end].first == at[begin].first;)
			++end;
		if (end - begin == 1)
			continue;
		// (on the faces as the splits before left them, see FanSplit.h)
		ring.clear();
		for (size_t i = begin; i < end; ++i) {
			const Face& face = part.faces[at[i].second / 3];
			const int k = static_cast<int>(at[i].second % 3);
			ring.push_back({face[(k + 1) % 3], face[(k + 2) % 3]});
		}
		fan.resize(ring.size());
		const unsigned numFans = splitter.Label(ring, fan.data());
		const VIndex base = static_cast<VIndex>(origins.size());
		origins.insert(origins.end(), numFans - 1, at[begin].first);
		for (size_t i = begin; i < end; ++i)
			if (fan[i - begin] != 0)
				part.faces[at[i].second / 3][at[i].second % 3] = base + fan[i - begin] - 1;
	}
	if (origins.size() == numBefore)
		return;
	const auto Extend = [&origins](auto& rows) { rows = Gather(origins, rows); };
	Extend(part.vertices);
	Extend(part.bound);
	Extend(part.quadrics);
	Extend(part.lines);
	Extend(part.seed);
	Extend(part.vertexId);
	Extend(part.moved);
	Extend(part.frozen);
	Extend(part.chainHead);
	Extend(part.tolerance);
	Extend(part.spent);
	Extend(part.refIndex);
	if (part.reference == DecimatorPart::Reference::Input)
		Extend(part.refTolerance); // per vertex of the part
	part.copyOf.assign(origins.size(), NO_ID);
	for (size_t v = numBefore; v < origins.size(); ++v)
		part.copyOf[v] = part.copyOf[origins[v]] = origins[v];
}

// The part set up for its first phase: under the quadric bound, to a share of
// each tolerance, with the `held` vertices frozen.
DecimatorPart FirstPhase(const DecimatorPart& part, const std::vector<uint8_t>& held)
{
	DecimatorPart first = part;
	first.options.distance = false;
	first.options.maxStep = kFirstStep;
	first.options.stepAbove = kFirstFree;
	first.options.leaveWithin = 1 / kFirstShare;
	first.tolerance = std::move(first.refTolerance);
	for (float& value : first.tolerance)
		value = std::max(value, 0.f) * kFirstShare;
	first.frozen = held;
	// (the ids of the part are not unique where a pinched vertex was split: a
	// survivor is followed by its index)
	std::iota(first.vertexId.begin(), first.vertexId.end(), 0u);
	return first;
}

// What the first phase left, set up to be measured whole against the part it
// came from and to go on under the distance bound.
DecimatorPart SecondPhase(const DecimatorPart& part, DecimatorPart first)
{
	DecimatorPart second;
	second.options = part.options;
	second.record = DecimatorPart::Record::None;
	second.reference = DecimatorPart::Reference::Ancestor;
	second.refVertices = part.vertices;
	second.refFaces = part.faces;
	second.refId = part.vertexId;
	second.refTolerance = part.refTolerance;
	second.vertexId = Gather(first.vertexId, part.vertexId);
	second.frozen = Gather(first.vertexId, part.frozen);
	second.copyOf = Gather(first.vertexId, part.copyOf);
	second.refIndex = std::move(first.vertexId);
	for (size_t i = 0; i < second.refIndex.size(); ++i)
		if (first.moved[i])
			second.refIndex[i] = NO_ID;
	second.vertices = std::move(first.vertices);
	second.faces = std::move(first.faces);
	second.bound = std::move(first.bound);
	second.moved = std::move(first.moved);
	second.faceId = std::move(first.faceId);
	second.chainHead = std::move(first.chainHead);
	second.chainPool = std::move(first.chainPool);
	// (listed with the share of its bound the first phase worked to)
	for (DecimatorPart::ChainPoint& point : second.chainPool)
		point.bound /= kFirstShare;
	return second;
}

// The first phase costs a fraction of the measured test and leaves the surface
// within the tolerance nearly everywhere. Where the measurement after it finds
// a place that is not, the first phase is run again with the input vertices
// around that place frozen. Nothing, with the part as it came, when the phases
// do not come to an end.
std::optional<PartRun> DecimateInPhases(DecimatorPart& part)
{
	std::vector<uint8_t> held(part.frozen);
	for (unsigned attempt = 1; attempt <= kMostAttempts; ++attempt) {
		DecimatorPart work = FirstPhase(part, held);
		if (!Decimate(work))
			return PartRun();
		work = SecondPhase(part, std::move(work));
		if (Decimate(work)) {
			part = std::move(work);
			return PartRun{true, static_cast<uint8_t>(attempt)};
		}
		if (work.offending.empty())
			break;
		held.resize(part.vertices.size(), 0);
		for (const uint32_t r : work.offending)
			held[r] = 1;
	}
	return std::nullopt;
}

} // namespace

PartRun DecimatePart(DecimatorPart& part)
{
	if (part.options.distance && part.reference != DecimatorPart::Reference::Input && !part.shared && part.refFaces.empty()) {
		part.moved.resize(part.vertices.size(), 0);
		return PartRun{.bare = true};
	}
	// its own reference, and nothing on record
	const bool phases = part.options.distance && part.reference == DecimatorPart::Reference::Input && part.seed.empty() && part.ownedHead.empty();
	// (most pieces of a large mesh pinch somewhere along their outline)
	if (!part.frozen.empty())
		SplitPinchedVertices(part);
	std::optional<PartRun> run;
	if (phases)
		run = DecimateInPhases(part);
	if (!run)
		run = PartRun{Decimate(part)};
	if (!run->decimated)
		part.moved.resize(part.vertices.size(), 0);
	return *run;
}

bool RecordPart(DecimatorPart& part, OutlineExits& exits)
{
	if (part.refFaces.empty())
		return false;
	SplitPinchedVertices(part);
	return RecordEdges(part, exits);
}

void CountRun(const DecimatorPart& part, [[maybe_unused]] const PartRun& run, SimplifyArraysResult& result)
{
	result.maxError = std::max(result.maxError, std::sqrt(part.maxRatio));
#ifdef HALFMESH_TEST_HOOKS
	result.numPhasedParts += run.phaseRuns > 0;
	result.numPhaseRuns += run.phaseRuns;
	result.counters += part.counters;
#endif
}

} // namespace detail
} // namespace halfmesh
