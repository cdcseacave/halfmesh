/*
* SimplifyInput.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The locks, bounds and tolerances of the working input, and their rows in a part.

#include "SimplifyInput.h"
#include "IndexUtils.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace halfmesh {
namespace detail {

SimplifyInput::SimplifyInput(std::span<const Vertex> inVertices, std::span<const Face> inFaces, const RepairResult& repaired, const SimplifyParams& params) :
    params(params), repaired(repaired),
    vertices(repaired.unchanged ? inVertices : std::span<const Vertex>(repaired.vertices)),
    faces(repaired.unchanged ? inFaces : std::span<const Face>(repaired.faces)),
    distance(HasBound() && params.bound == ErrorBound::Distance),
    external(distance && params.reference.Given()),
    wholeFaces(distance && params.wholeFaces)
{
	const VIndex numVertices = static_cast<VIndex>(vertices.size());
	const bool locksOpen = params.lockBoundary || !params.lockBoundaryMask.empty();
	if (locksOpen)
		locked = OpenVertices();
	else if (!params.locked.empty())
		locked.assign(numVertices, 0);
	for (VIndex v = 0; v < locked.size(); ++v) {
		const bool open = locked[v] && (params.lockBoundary || params.lockBoundaryMask[Source(v)] != 0);
		locked[v] = open || (!params.locked.empty() && params.locked[Source(v)] != 0);
	}

	// distances add up: what is left of a bound is the difference of the roots
	const bool hasSpent = !params.vertexError.empty();
	if (hasSpent) {
		spent.resize(numVertices);
		for (VIndex v = 0; v < numVertices; ++v) {
			// one that is no squared distance (negative, NaN) leaves nothing
			const float error = params.vertexError[Source(v)];
			spent[v] = error >= 0 ? std::sqrt(error) : std::numeric_limits<float>::infinity();
		}
	}
	if (hasSpent || (distance && !external)) {
		tolerance.assign(numVertices, -1.f);
		for (VIndex v = 0; v < numVertices; ++v) {
			const float bound = CallerBound(v);
			if (!(bound > 0))
				continue;
			const float left = std::sqrt(bound) - (hasSpent ? spent[v] : 0.f);
			tolerance[v] = left > 0 ? left * left : 0.f;
		}
	}
	if (distance && !external)
		SpreadTolerance(tolerance, faces);
}

float SimplifyInput::CallerBound(VIndex v) const
{
	return HasBound() ? params.vertexMaxError[Source(v)] : std::numeric_limits<float>::max();
}

float SimplifyInput::KernelBound(VIndex v) const
{
	const float bound = CallerBound(v);
	if (!(bound > 0))
		return 0.f;
	return !locked.empty() && locked[v] ? -bound : bound;
}

std::vector<uint8_t> SimplifyInput::OpenVertices() const
{
	// around a closed fan every neighbor is once the next and once the previous
	// one, so that the two cancel exactly where no edge is open
	std::vector<VIndex> balance(vertices.size(), 0);
	for (const Face& face : faces)
		for (int c = 0; c < 3; ++c)
			balance[face[c]] += face[(c + 1) % 3] - face[(c + 2) % 3];
	std::vector<uint8_t> open(balance.size());
	for (size_t v = 0; v < open.size(); ++v)
		open[v] = balance[v] != 0;
	return open;
}

void SimplifyInput::SetOptions(DecimatorPart& part) const
{
	part.options.maxNormalChange = params.maxNormalChange;
	part.options.minAngle = params.minAngle;
	part.options.maxStep = params.maxStep > 0 ? params.maxStep : 0.f;
	part.options.regularize = params.regularize > 0 ? params.regularize : 0.f;
	part.options.distance = distance;
	part.options.wholeFaces = wholeFaces;
}

void SimplifyInput::SetVertices(DecimatorPart& part) const
{
	ASSERT(!external);
	SetOptions(part);
	const std::vector<uint32_t>& ids = part.vertexId;
	part.vertices = Gather(ids, vertices);
	part.bound.resize(ids.size());
	for (size_t i = 0; i < ids.size(); ++i)
		part.bound[i] = KernelBound(ids[i]);
	if (distance) {
		part.refTolerance = Gather(ids, tolerance);
	} else if (!spent.empty()) {
		part.spent = Gather(ids, spent);
		part.tolerance = Gather(ids, tolerance);
		for (float& value : part.tolerance)
			value = std::max(value, 0.f);
	}
}

void SpreadTolerance(std::vector<float>& tolerance, std::span<const Face> faces)
{
	float smallest = std::numeric_limits<float>::max();
	for (const float value : tolerance)
		if (value >= 0)
			smallest = std::min(smallest, value);
	if (smallest == std::numeric_limits<float>::max())
		smallest = 0;
	std::vector<float> next;
	const bool given = std::none_of(tolerance.begin(), tolerance.end(), [](float value) { return value < 0; });
	for (int ring = 0; ring < 2 && !given; ++ring) {
		next = tolerance;
		for (const Face& face : faces)
			for (int c = 0; c < 3; ++c) {
				if (tolerance[face[c]] >= 0)
					continue;
				float& value = next[face[c]];
				for (int o = 1; o < 3; ++o) {
					const float other = tolerance[face[(c + o) % 3]];
					if (other >= 0 && (value < 0 || other < value))
						value = other;
				}
			}
		tolerance.swap(next);
	}
	for (float& value : tolerance)
		if (value < 0)
			value = smallest;
	next = tolerance;
	for (const Face& face : faces) {
		const float low = std::min({tolerance[face[0]], tolerance[face[1]], tolerance[face[2]]});
		for (int c = 0; c < 3; ++c)
			next[face[c]] = std::min(next[face[c]], low);
	}
	tolerance.swap(next);
}

} // namespace detail
} // namespace halfmesh
