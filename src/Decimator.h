/*
* Decimator.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The bounded QEM collapse loop on one self-contained piece of a mesh.
// Library-internal header.
#pragma once

#include "DistanceReference.h" // SharedReference
#include "EdgeLists.h"

#include <halfmesh/Arrays.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Quadric.h>

#include <unordered_map>
#include <vector>

namespace halfmesh {
namespace detail {

class HeldOutline;

// in a list of who holds each vertex of a reference: a vertex sits on it, by its
// index; else a face holds it, or with NO_ID nobody
inline constexpr uint32_t kOnVertex = 0x80000000u;

// The outline of a piece whose reference goes on beyond it: by the EdgeKey() of a
// reference edge that leaves by it, that of the edge of the outline where it did
// before the first collapse; by the caller's ids.
typedef std::unordered_map<uint64_t, uint64_t> OutlineExits;

// The mesh a pass over pieces of it began with, by the caller's ids; nothing of
// it changes during the pass.
struct Surroundings
{
	const std::vector<HalfMesh::Vertex>& vertices;
	const std::vector<HalfMesh::Face>& faces;
	const std::vector<uint32_t>& facePiece; // the piece each face runs in, NO_ID: none
	const std::vector<float>& faceError; // DecimatorPart::faceError
	const EdgeLists& through; // DecimatorPart::through, by the ids of the reference
	const std::vector<uint32_t>& holder; // per vertex of the reference: who held it
	const OutlineExits& exits; // of the outline of that mesh itself
};

// One manifold piece with part-local indices. Every per-vertex array follows
// the renumbering of the collapses; on return they describe the survivors.
struct DecimatorPart
{
	typedef TQuadric<real> Quadric;

	// What the kernel is told to do, the same in every phase and round but for
	// what those set themselves.
	struct Options
	{
		// The distance bound: a collapse is tested against the reference surface
		// instead of the quadric. Every reference vertex, and every reference
		// edge at a vertex whose face changes, must stay within its tolerance of
		// the faces that replace it, and the new vertex and every new edge within
		// the tolerance of the reference.
		bool distance{false};
		// Distance bound: a face a collapse changes is shown within the tolerance
		// of the reference all over, not along its sides alone, and `faceError`
		// then bounds the whole face. Under each such face the reference is
		// followed from triangle to triangle; one it cannot be followed under is
		// cut in pieces that are measured.
		bool wholeFaces{false};
		// stop at this many faces (1: the bound alone stops)
		size_t targetFaces{1};
		// weight of the regularizer against one face plane; 0 disables
		float regularize{0};
		// reject a collapse that turns a surviving face by more than this many
		// degrees; 0 disables
		float maxNormalChange{0};
		// reject a collapse whose smallest new angle is below this many degrees and
		// below the smallest angle of the faces it replaces; 0 disables
		float minAngle{0};
		// quadric bound: reject a collapse whose faces are further from the faces
		// it replaces than this many tolerances, or fold over them; 0 disables
		float maxStep{0};
		// quadric bound: a collapse whose error is within this share of the bound
		// goes without the step test; 0 tests every collapse
		float stepAbove{0};
		// quadric bound: reject a collapse that takes a vertex out of its input
		// place and leaves that place further from the new faces than its
		// tolerance, squared, times this; 0 disables. The quadric is a mean over
		// planes weighted by area, which a spike of small faces hardly moves.
		float leaveWithin{0};
	};
	Options options;

	std::vector<HalfMesh::Vertex> vertices;
	std::vector<HalfMesh::Face> faces;
	// collapse bound per vertex, a squared distance; zero, negative or NaN locks.
	// A survivor takes the smaller bound of the two vertices it merges. A locked
	// vertex given a negative bound stands for its opposite: it stays locked and
	// ends at minus the smallest bound among its own and what merged onto it.
	std::vector<float> bound;
	// plane quadric per vertex, what the bound reads. Empty: built here from the
	// faces. Given: used as they are, which continues an earlier run exactly.
	// Under the distance bound they only order and place: they are built here
	// in any case, and again around each collapse from the faces as they are.
	std::vector<Quadric> quadrics;
	// What orders the collapses and places the new vertex without being part of
	// the bound, per vertex, built and continued with `quadrics`. The plane
	// through each open edge across its face, which keeps the edge from sliding
	// inward: where that edge may go is the open-boundary rule's to say, and in
	// the bound it would outweigh the faces. And the regularizer, the squared
	// distance to the line through the vertex along its normal, which prices the
	// motion inside the surface that the plane quadrics leave free.
	std::vector<Quadric> lines;
	// when not empty, only the edges with a marked endpoint start as candidates;
	// the edges a collapse changes join them as usual. Input only.
	std::vector<uint8_t> seed;
	// caller's id per vertex. A survivor that ends exactly where one of its two
	// vertices was takes that vertex's id and `moved`; any other survivor keeps
	// one of the two ids and is marked moved. `moved` empty on input: none has.
	std::vector<uint32_t> vertexId;
	std::vector<uint8_t> moved;
	// caller's id per face; a collapse only removes faces
	std::vector<uint32_t> faceId;
	// when not empty: vertices no collapse may touch, at either end. The outline
	// of a piece cut from a larger mesh, whose other faces the piece cannot see.
	std::vector<uint8_t> frozen;
	// when not empty: per vertex NO_ID, or a number that the copies of one
	// vertex share. A piece cut from a larger mesh holds a vertex of its outline
	// once for each fan of its faces there. The copies are frozen, and one
	// vertex where the piece goes back: no collapse leaves its survivor next
	// to two of them, which would be one edge with four faces there.
	std::vector<uint32_t> copyOf;
	// The input vertices each open edge has replaced, as a list per vertex: the
	// list of the open edge that leaves the vertex in the winding of its face.
	// Empty until the first collapse along an open edge, then one head per vertex
	// (NO_ID: none) into the pool. Given on input, a run continues from them.
	struct ChainPoint
	{
		HalfMesh::Vertex position;
		float bound;
		uint32_t next;
	};
	std::vector<uint32_t> chainHead;
	std::vector<ChainPoint> chainPool;
	// What a collapse is tested against, per vertex and merged like `bound`.
	// Empty: the bound itself. A run that follows an earlier one gives what the
	// error already spent leaves of each bound, and one against a reference of
	// the caller's the tolerance of that.
	std::vector<float> tolerance;
	// error already spent at each vertex before this run, a distance; a survivor
	// takes the larger of the two it merges. Empty: none. Quadric bound only.
	std::vector<float> spent;

	// The rows of the distance bound, Options::distance.
	// What the part is measured against.
	enum class Reference : uint8_t {
		// itself, as it comes: `refTolerance` has one entry per vertex of the part,
		// `refId` returns the caller's id of each, and the rest is not read
		Input,
		// the surface the part descends from, in the rows below. Its faces were
		// measured against that: `faceError` bounds their sides as well.
		Ancestor,
		// a surface of the caller's, in the rows below: nothing tells how far the
		// sides of the faces that came in are from it
		Caller
	};
	Reference reference{Reference::Input};
	// The reference, with its own indices; no face when nothing of it is near.
	// With `shared` set none of them is read, nor `ownedNext`: the reference
	// is that one, and `refIndex` and `ownedHead` are in its indices.
	const SharedReference* shared{nullptr};
	std::vector<HalfMesh::Vertex> refVertices;
	std::vector<HalfMesh::Face> refFaces;
	std::vector<uint32_t> refId;
	// the caller's id of a reference vertex
	uint32_t RefName(uint32_t r) const { return shared ? r : refId[r]; }
	// per reference vertex: the tolerance, a squared distance
	std::vector<float> refTolerance;
	// reference vertex each vertex sits on, NO_ID once moved
	std::vector<uint32_t> refIndex;
	// The reference vertices each face holds, within their tolerance of it: a
	// list per face (its head, NO_ID: none) linked through `ownedNext`, which
	// has one entry per reference vertex. A reference vertex is held from the
	// moment the vertex on it moves or goes. Empty: none yet.
	std::vector<uint32_t> ownedHead;
	std::vector<uint32_t> ownedNext;
	// largest deviation measured on each face, a distance. Empty: none yet.
	std::vector<float> faceError;
	// in and out, distance bound: per face the reference edges that pass over it
	// between the faces that hold their ends, by the indices of the reference.
	// The kernel tests such an edge again when the face changes. Empty: none.
	EdgeLists through;
	// In, distance bound: the mesh a piece was cut from, for one that runs beside
	// others, and the edges of its outline with a face of that mesh on the other
	// side, each with the face on either side.
	// A reference edge with an end held beyond the outline is followed to the
	// place where it is handed over, and the mesh as it was holds the rest.
	// Both pieces find that place from the mesh as it was, so the edge stays
	// held from end to end whichever of the two changes. It is the one edge of
	// the outline with the reference edge on record on both sides, where the
	// faces beyond held the rest of it; with no such edge, a point both
	// holders of its ends reached. An edge with neither is not handed over.
	struct OutlineEdge
	{
		uint32_t a, b; // its vertices, a < b
		uint32_t inside, beyond;
	};
	const Surroundings* around{nullptr};
	std::vector<OutlineEdge> outlineEdges;
	// In, for RecordEdges(): the mesh this is a piece of, or all of.
	const HeldOutline* outline{nullptr};
	// In, distance bound: whether the rows say how the part lies against its
	// reference. Always so for one that is its own.
	enum class Record : uint8_t {
		Whole,
		// None of them. Before any collapse each reference vertex without a
		// vertex on it goes to the nearest face, and the part is measured whole
		// against the reference, the way a collapse measures the faces it changes.
		// Where that finds the two further apart than the tolerance, or cannot
		// show them within it, nothing is decimated: Decimate() returns false with
		// the reference vertices around each such place in `offending`, and the
		// part is not to be used again.
		None
	};
	Record record{Record::Whole};
	std::vector<uint32_t> offending;
	// out, quadric bound: per vertex, the root of the mean squared distance to
	// the planes it merged, plus `spent`
	std::vector<float> error;
	// distance bound: the largest squared ratio of a measured distance to its
	// tolerance among the collapses done, added to what comes in
	float maxRatio{0};
#ifdef HALFMESH_TEST_HOOKS
	DistanceCounters counters; // out, test builds only
#endif
};

// Collapse edges in order of quadric error while the mean squared distance of
// the new position to the planes of the merged faces stays within the edge's
// bound, or with Options::distance while both surfaces stay within the tolerance of
// each other. Two interior vertices merge at the optimal point of their quadric; a
// locked or open-edge vertex keeps its place and takes the other. Single-threaded.
// Returns false when the faces do not form a manifold the half-edge structure can
// hold, or with `offending` when the part is not within the tolerance.
bool Decimate(DecimatorPart& part);

// For a part of `outline` that holds the vertices of a caller's reference and has
// none of its edges on record: each edge is followed once, and goes on record at
// the faces it passes over, or, where it is not followed to its end, at every face
// that holds a piece of it. `faceError` and `maxRatio` take what that measures, the
// distance to the nearest face of the whole mesh, and `exits` where the edges leave
// it. `maxRatio` goes in as the largest ratio known so far: an edge is asked to be
// as near as that, and one that is not costs a closer look. False when the
// structure refuses the part.
bool RecordEdges(DecimatorPart& part, OutlineExits& exits);

#ifdef HALFMESH_TEST_HOOKS
// test builds only: whether the distance bound finds every point of the
// triangle within `tolerance`, a distance, of the surface
bool TriangleWithinForTest(const std::vector<HalfMesh::Vertex>& vertices, const std::vector<HalfMesh::Face>& faces, float tolerance, const HalfMesh::Vertex corners[3]);
#endif

} // namespace detail
} // namespace halfmesh
