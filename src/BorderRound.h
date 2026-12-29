/*
* BorderRound.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The second round of a run in parts, which decimates what the first one kept
// frozen between the parts. Library-internal header.
#pragma once

#include "Stage.h"

namespace halfmesh {
namespace detail {

// Decimate the faces within a few rings of the seeds of the stage, going on
// from what the first round left on record. Returns how many faces that was.
size_t DecimateBorders(const SimplifyInput& input, unsigned partFaces, StageRunner& runner, Stage& stage, SimplifyArraysResult& result);

} // namespace detail
} // namespace halfmesh
