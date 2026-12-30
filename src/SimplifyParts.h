/*
* SimplifyParts.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Bounded decimation of a large mesh in spatial parts, in parallel.
// Library-internal header.
#pragma once

#include "SimplifyInput.h"

#include <chrono>

namespace halfmesh {
namespace detail {

struct PartsReport
{
	size_t numParts{1}, numBorderFaces{0};
	double partition{0}, parts{0}, borders{0}; // seconds
};

// One kernel per part of about `partFaces` faces with the vertices between two
// parts frozen, then a second round around those; `start` is when it began. Against
// a reference of the caller's the parts are chunks of a stage from the start, since
// an edge of that passes over any border: it is on record on both sides before
// either changes. Such a run may be of one part, `partFaces` 0, and only one of one
// part has a face target.
SimplifiedMesh SimplifyInParts(const SimplifyInput& input, unsigned partFaces, size_t targetFaces, std::chrono::steady_clock::time_point start, SimplifyArraysResult& result, PartsReport& report);

} // namespace detail
} // namespace halfmesh
