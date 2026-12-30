/*
* Stage.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The mesh between two passes of a run in parts, and a pass over it: chunks of its
// faces, each decimated on its own next to the others and put back.
// Library-internal header.
#pragma once

#include "DecimatePart.h"
#include "IndexUtils.h"
#include "SimplifyInput.h"

#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <BS_thread_pool.hpp>

namespace halfmesh {
namespace detail {

// The rows of one face of a Stage; the last three under the distance bound only.
struct StageFace
{
	Face face;
	FIndex origin; // face of the working input it descends from
	uint32_t group; // the chunk it last ran in
	float error{0}; // DecimatorPart::faceError
	// the head of the list of reference vertices it holds, linked through
	// Stage::ownedNext
	uint32_t owned{math::NO_ID};
	// the head of its list in Stage::through
	uint32_t through{math::NO_ID};
};

// The mesh between two passes. The rows are apart, as the kernel reads them.
struct Stage : SimplifiedMesh
{
	typedef std::vector<DecimatorPart::ChainPoint> Chain;

	// quadric bound only: under the distance bound the kernel builds them from
	// the faces as they are
	std::vector<DecimatorPart::Quadric> quadrics, lines;
	// DecimatorPart::tolerance and spent; empty where the kernel has none
	std::vector<float> tolerance, spent;
	// per vertex: held only by an outline of the pass before. Empty: any edge may go
	std::vector<uint8_t> seed;
	// the input vertices an open edge has replaced, by the vertex the edge leaves
	std::unordered_map<VIndex, Chain> chains;
	std::vector<uint32_t> faceGroup;

	// Distance bound: by the vertices of the StageReference.
	std::vector<uint32_t> ownedHead, ownedNext;
	EdgeLists through; // per face: DecimatorPart::through

	// Against a reference of the caller's, else empty: the vertex of it each vertex
	// sits on, NO_ID for none, where a mesh that is its own reference has `origin`;
	// the outline of a piece that the reference goes on beyond; and where the edges
	// of the reference leave by it, Surroundings::exits.
	std::vector<uint32_t> on;
	std::vector<uint8_t> frozen;
	OutlineExits exits;

	uint32_t On(size_t v) const { return on.empty() ? origin[v] : on[v]; }
	bool Frozen(size_t v) const { return !frozen.empty() && frozen[v]; }

	// every row of the faces, those of the distance bound included if `distance`
	void ResizeFaces(size_t numFaces, bool distance);
	StageFace GetFace(size_t f) const;
	void SetFace(size_t f, const StageFace& row);

	// the chain at vertex `v` of a part
	static Chain ChainOf(const DecimatorPart& part, size_t v);
};

// What a stage under the distance bound is measured against: the working input
// itself, or a reference of the caller's.
struct StageReference
{
	std::span<const Vertex> vertices;
	std::span<const Face> faces;
	const std::vector<float>& tolerance; // squared, per vertex
	const FacesAtVertices& facesAt;
	// a reference of the caller's: the face of it under each vertex of the working
	// input, NO_ID for none; else null
	const std::vector<uint32_t>* under{nullptr};
};

// a part whose ids are those of the stage
struct Chunk
{
	DecimatorPart part;
	PartRun run;
};

struct Pass
{
	bool followed{false}; // by another pass, around `joint`
	// per face of the stage: in one of the chunks
	std::vector<uint8_t> inRegion;
	// Per vertex of the stage. `outline`: frozen, with faces in two chunks or
	// outside the region; `joint`: in two chunks and inside the region.
	std::vector<uint8_t> outline, joint;
	std::vector<Chunk> chunks; // on the way in the ids of their faces, sorted
};

class StageRunner
{
	public:
	// `reference`: under the distance bound, else null. All have to outlive this.
	StageRunner(const SimplifyInput& input, const StageReference* reference, BS::light_thread_pool& pool, Stage& stage, SimplifyArraysResult& result) :
	    input(input), reference(reference), pool(pool), stage(stage), result(result) {}

	// Decimates each chunk and puts back what is left. Then only `joint` vertices
	// are seeds, of a pass that follows.
	void Run(Pass& pass);

	// For a stage that holds the vertices of a caller's reference and has none of its
	// edges on record: puts them on record, and finds where they leave the stage,
	// which `outline` is of. `parts` has all the faces, and each part is looked at with
	// a few rings of faces around it. `knownRatio`: the largest squared ratio of a
	// distance to its tolerance known so far; an edge is asked to be that near.
	void RecordEdges(const std::vector<std::vector<FIndex>>& parts, const HeldOutline& outline, float knownRatio);

	private:
	// what the chunks of a pass are told of the mesh beyond their outlines
	struct Beyond
	{
		std::vector<uint32_t> faceChunk; // of each face of the stage
		std::vector<uint32_t> holder; // Surroundings::holder
		std::vector<Side> sides; // that may lie between two chunks, sorted
		std::optional<Surroundings> around;
	};

	DecimatorPart::Reference Kind() const { return reference->under ? DecimatorPart::Reference::Caller : DecimatorPart::Reference::Ancestor; }
	void LookAcross(const Pass& pass, Beyond& beyond) const;
	void PrepareShared();
	void BuildChunk(const Pass& pass, const Beyond& beyond, DecimatorPart& part) const;
	void TakeFaces(DecimatorPart& part) const;
	void TakeChains(DecimatorPart& part) const;
	template <class Fn>
	void TakeThrough(DecimatorPart& part, const Fn& RefIndex) const;
	void GatherReference(DecimatorPart& part, size_t numFaces, size_t numVertices) const;
	void TakeOutline(const Pass& pass, const Beyond& beyond, DecimatorPart& part) const;
	void PutBack(Pass& pass);
	void PutVertices(const Pass& pass, const DecimatorPart& part);
	void PutFaces(const Pass& pass, const DecimatorPart& part, std::vector<StageFace>& left);

	const SimplifyInput& input;
	const StageReference* const reference;
	BS::light_thread_pool& pool;
	Stage& stage;
	SimplifyArraysResult& result;
	std::optional<SharedReference> shared;
	bool shares{false}; // the chunks of the pass that runs are against that one
};

} // namespace detail
} // namespace halfmesh
