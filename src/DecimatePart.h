/*
* DecimatePart.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// One run of the kernel on one part, the vertices its outline pinches split
// first and, under the distance bound, begun under the quadric bound.
// Library-internal header.
#pragma once

#include "SimplifyInput.h"

namespace halfmesh {
namespace detail {

struct PartRun
{
	bool decimated{false}; // false: the structure refused the part
	uint8_t phaseRuns{0}; // how often the first phase was run, 0 without one
};

// Decimate a part; one the half-edge structure refuses is left as it came. A
// part with frozen vertices is a piece of a larger mesh that it goes back into
// by the ids of its vertices, where the copies of a split vertex are one again.
// `phases`: begin under the quadric bound, for a part under the distance bound
// that is its own reference and has nothing on record.
PartRun DecimatePart(DecimatorPart& part, bool phases);

// The largest ratio and, in test builds, the counters of a part that was run.
void CountRun(const DecimatorPart& part, const PartRun& run, SimplifyArraysResult& result);

} // namespace detail
} // namespace halfmesh
