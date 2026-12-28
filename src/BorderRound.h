/*
* BorderRound.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The mesh between the two rounds of a run in parts, and the second round,
// which decimates what the first one kept frozen between the parts.
// Library-internal header.
#pragma once

#include "SimplifyInput.h"

#include <unordered_map>
#include <vector>

#include <BS_thread_pool.hpp>

namespace halfmesh {
namespace detail {

// The rows of one face of a Stage; the last three under the distance bound only.
struct StageFace
{
	Face face;
	FIndex origin; // face of the working input it descends from
	uint32_t group; // what it last ran in: its part, then its chunk
	float error{0}; // DecimatorPart::faceError
	// the head of the list of working-input vertices it holds, linked through
	// Stage::ownedNext
	VIndex owned{math::NO_ID};
	// the head of the list of working-input edges that pass over it between the
	// faces that hold their ends, linked through Stage::throughPool
	uint32_t through{math::NO_ID};
};

// The mesh between two rounds. The rows are apart, as the kernel reads them.
struct Stage : SimplifiedMesh
{
	typedef std::vector<DecimatorPart::ChainPoint> Chain;

	// quadric bound only: under the distance bound the kernel builds them from
	// the faces as they are
	std::vector<DecimatorPart::Quadric> quadrics, lines;
	// quadric bound with an error spent before: DecimatorPart::tolerance, spent
	std::vector<float> tolerance, spent;
	std::vector<uint8_t> seed; // per vertex: held only by a border of the round before
	// the input vertices an open edge has replaced, by the vertex the edge leaves
	std::unordered_map<VIndex, Chain> chains;
	std::vector<uint32_t> faceGroup;
	std::vector<VIndex> ownedHead, ownedNext;
	std::vector<uint32_t> throughHead;
	std::vector<DecimatorPart::Through> throughPool;

	// every row of the faces, those of the distance bound included if `distance`
	void ResizeFaces(size_t numFaces, bool distance);
	StageFace GetFace(size_t f) const;
	void SetFace(size_t f, const StageFace& row);

	// the chain at vertex `v` of a part
	static Chain ChainOf(const DecimatorPart& part, size_t v);
};

// Decimate the faces within a few rings of the seeds of the stage, going on
// from what the first round left on record. Returns how many faces that was.
size_t DecimateBorders(const SimplifyInput& input, unsigned partFaces, BS::light_thread_pool& pool, Stage& stage, SimplifyArraysResult& result);

} // namespace detail
} // namespace halfmesh
