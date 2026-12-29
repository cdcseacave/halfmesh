/*
* CallerReference.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// SimplifyParams::reference and how the mesh lies against it before anything is
// decimated. Library-internal header.
#pragma once

#include "SimplifyInput.h"
#include <halfmesh/TriangleBVH.h>

#include <memory>
#include <optional>
#include <vector>

#include <BS_thread_pool.hpp>

namespace halfmesh {
namespace detail {

class CallerReference
{
	public:
	// `input` has to outlive this
	CallerReference(const SimplifyInput& input, BS::light_thread_pool& pool);
	CallerReference(const CallerReference&) = delete;
	CallerReference& operator=(const CallerReference&) = delete;

	const std::span<const Vertex> vertices;
	std::vector<Face> faces; // those that are a surface
	// Per vertex of it, squared: its own bound spread as SpreadTolerance() does it,
	// or the smaller bound of a vertex of the mesh at that place.
	std::vector<float> tolerance;

	// Per vertex of the mesh: the vertex of the reference it sits on, NO_ID for none;
	// the face of the reference nearest to it with the tolerance there, NO_ID and 0
	// when it is further than that.
	std::vector<uint32_t> on, under;
	std::vector<float> toleranceAt;
	// The lists of a part, DecimatorPart::Record::Vertices, in the ids of the
	// reference: each vertex of it goes to the vertex of the mesh that sits on it, or
	// to the nearest face when that is within its tolerance; any other is held by
	// nothing, like one beyond the outline of a piece.
	std::vector<uint32_t> ownedHead, ownedNext;
	std::vector<float> faceError;
	// the mesh to search, until it changes
	struct Searched
	{
		Mesh mesh;
		std::optional<TriangleBVH> tree;
	};
	std::unique_ptr<Searched> searched{std::make_unique<Searched>()};
	// the largest squared ratio of a distance between a vertex of either and the
	// other to the tolerance, of those within it
	float maxRatio{0};
	// Per vertex of the mesh, or empty: a locked vertex on an open edge is the
	// outline of a piece cut from a larger mesh, which the reference goes on beyond.
	std::vector<uint8_t> frozen;

	// Gives the part, which is the whole mesh, these rows and what of the reference
	// is near; no face where nothing is.
	void SetPart(DecimatorPart& part) const;

	private:
	// per vertex of the reference, the face of the mesh nearest to it, NO_ID when
	// that is beyond the tolerance; and the distances of `holder` and `under`
	struct Nearest
	{
		std::vector<FIndex> holder;
		std::vector<float> gap, underGap;
	};
	void FindNearest(BS::light_thread_pool& pool, Nearest& nearest);
	void TakeSmallerBounds(Nearest& nearest);
	void ListHeld(const Nearest& nearest);
	std::vector<uint32_t> CutNear(DecimatorPart& part) const;

	const SimplifyInput& input;
};

} // namespace detail
} // namespace halfmesh
