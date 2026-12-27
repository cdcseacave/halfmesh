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

#include <halfmesh/HalfMesh.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Quadric.h>
#include <halfmesh/TriangleBVH.h>

#include <array>
#include <optional>
#include <vector>

namespace halfmesh {
namespace detail {

// A reference of the distance bound that several parts are run against at a
// time, each naming its vertices by their index here. Nothing of it changes
// during a run but `ownedNext`, where a part writes only at the vertices its
// own faces hold.
struct SharedReference
{
	// in: the surface, and per vertex its tolerance, a squared distance, the
	// error already spent there, a distance (empty: none), and the link of
	// the list it is held in; the faces at each vertex in their order, those
	// of vertex v from start[v] to start[v + 1] in `at`
	Mesh mesh;
	const std::vector<float>* tolerance{nullptr};
	const std::vector<float>* spent{nullptr};
	std::vector<uint32_t>* ownedNext{nullptr};
	const std::vector<uint32_t>* start{nullptr};
	const std::vector<uint32_t>* at{nullptr};
	// set by PrepareSharedReference(): the search structure and the scales
	// of the test
	std::optional<TriangleBVH> tree;
	float shortest{0}, reach{0}, smallest{0};
	// in, with DecimatorPart::outlineEdges: per vertex who held it when the
	// pass began, as DecimatorPart::refHolder has it
	const std::vector<uint32_t>* holder{nullptr};
	// in: a part will run with DecimatorPart::wholeFaces. `across` is then
	// set by PrepareSharedReference(): the face across each side of each
	// face, NO_ID where the side has no single face running the other way
	bool wholeFaces{false};
	std::vector<uint32_t> across;
};
void PrepareSharedReference(SharedReference& shared);

// One manifold piece with part-local indices. Every per-vertex array follows
// the renumbering of the collapses; on return they describe the survivors.
struct DecimatorPart
{
	typedef TQuadric<real> Quadric;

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
	// error already spent leaves of each bound.
	std::vector<float> tolerance;
	// error already spent at each vertex before this run, a distance; a survivor
	// takes the larger of the two it merges. Empty: none. Quadric bound only.
	std::vector<float> spent;

	// The distance bound: a collapse is tested against the reference surface
	// instead of the quadric. Every reference vertex, and every reference edge
	// at a vertex whose face changes, must stay within its tolerance of the
	// faces that replace it, and the new vertex and every new edge within the
	// tolerance of the reference.
	bool distance{false};
	// The reference, with its own indices. Left empty, the part's input is its
	// own reference: `refTolerance` and `refSpent` then have one entry per
	// vertex of the part, and `refId` returns the caller's id of each.
	// With `shared` set none of them is read, nor `ownedNext`: the reference
	// is that one, and `refIndex` and `ownedHead` are in its indices.
	const SharedReference* shared{nullptr};
	std::vector<HalfMesh::Vertex> refVertices;
	std::vector<HalfMesh::Face> refFaces;
	std::vector<uint32_t> refId;
	// per reference vertex: the tolerance, a squared distance, and the error
	// already spent there, a distance (empty: none)
	std::vector<float> refTolerance;
	std::vector<float> refSpent;
	// reference vertex each vertex sits on, NO_ID once moved
	std::vector<uint32_t> refIndex;
	// The reference vertices each face holds, within their tolerance of it: a
	// list per face (its head, NO_ID: none) linked through `ownedNext`, which
	// has one entry per reference vertex. A reference vertex is held from the
	// moment the vertex on it moves or goes. Empty: none yet.
	std::vector<uint32_t> ownedHead;
	std::vector<uint32_t> ownedNext;
	// largest deviation measured on each face, a distance, the error spent
	// before at what the face replaced included. Empty: none yet.
	std::vector<float> faceError;
	// in and out, distance bound: the reference edges that pass over a face
	// between the faces that hold their ends, a list per face (its head, NO_ID:
	// none) linked through `throughPool`, by the indices of the reference. The
	// kernel tests such an edge again when the face changes. Empty: none.
	struct Through
	{
		uint32_t ra, rb;
		uint32_t next;
	};
	std::vector<uint32_t> throughHead;
	std::vector<Through> throughPool;
	// In, distance bound, for a piece that runs beside others cut from the same
	// mesh (`handsOver`): that mesh as the pass began, by the caller's ids. The
	// edges of the outline of the piece with a face of the mesh on the other
	// side, each with the face on either side; per reference vertex who held
	// it, a face or a vertex with kOnVertex set, NO_ID: nobody; the faces and
	// vertices of the mesh, and per face the piece it runs in (NO_ID: none),
	// the largest deviation measured on it and the edges on record at it, by
	// the ids of the working input.
	// A reference edge with an end held beyond the outline is followed to the
	// place where it is handed over, and the mesh as it was holds the rest.
	// Both pieces find that place from the mesh as it was, so the edge stays
	// held from end to end whichever of the two changes. It is the one edge of
	// the outline with the reference edge on record on both sides, where the
	// faces beyond held the rest of it; with no such edge, a point both
	// holders of its ends reached. An edge with neither is not handed over.
	// Without `handsOver` a frozen edge of the outline is one the caller's
	// mesh goes on behind, and any such edge is handed over there.
	static constexpr uint32_t kOnVertex = 0x80000000u;
	struct OutlineEdge
	{
		uint32_t a, b; // its vertices, a < b
		uint32_t inside, beyond;
	};
	bool handsOver{false};
	std::vector<OutlineEdge> outlineEdges;
	std::vector<uint32_t> refHolder;
	const std::vector<HalfMesh::Face>* callerFaces{nullptr};
	const std::vector<HalfMesh::Vertex>* callerVertices{nullptr};
	const std::vector<uint32_t>* callerFaceChunk{nullptr};
	const std::vector<float>* callerFaceError{nullptr};
	const std::vector<uint32_t>* callerThroughHead{nullptr};
	const std::vector<Through>* callerThroughPool{nullptr};
	// false when `faceError` was not left by a run of this kernel: it then says
	// how far the held reference vertices are from each face, and nothing of how
	// far the face is from the reference
	bool faceErrorBothWays{true};
	// With a reference given and nothing on record of how the part lies against
	// it (`ownedHead`, `ownedNext` and `faceError` empty): before any collapse
	// each reference vertex without a vertex on it goes to the nearest face,
	// and the part is measured whole against the reference, the way a collapse
	// measures the faces it changes. Where that finds the two further apart
	// than the tolerance, or cannot show them within it, nothing is decimated:
	// Decimate() returns false with the reference vertices around each such
	// place in `offending`, and the part is not to be used again.
	bool unmeasured{false};
	std::vector<uint32_t> offending;
	// Distance bound: a face a collapse changes is shown within the tolerance
	// of the reference all over, not along its sides alone, and `faceError`
	// then bounds the whole face. Under each such face the reference is
	// followed from triangle to triangle; one it cannot be followed under is
	// cut in pieces that are measured.
	bool wholeFaces{false};
	// With a reference and the lists given (`ownedHead`, `ownedNext`) and no
	// record of the reference edges that pass over a face without an end on
	// it: before any collapse each edge with an end the part holds is followed
	// once and goes on record at the faces it passes over. One that is not
	// followed to its end is on record nowhere, and no collapse takes an end
	// of it.
	bool unrecorded{false};
	// out, quadric bound: per vertex, the root of the mean squared distance to
	// the planes it merged, plus `spent`
	std::vector<float> error;
	// out, distance bound: the largest squared ratio of a measured distance to
	// its tolerance among the collapses done
	float maxRatio{0};
#ifdef HALFMESH_TEST_HOOKS
	// out, distance bound, test builds only: the collapses passed on the gap
	// between the faces before and after, without a measurement
	size_t numShortcuts{0};
	// out, distance bound, test builds only: the times a reference edge was
	// put on record at a face it passes over between the faces at its ends
	size_t numThrough{0};
	// out, distance bound, test builds only, with `unrecorded`: the reference
	// edges that left through the outline before the first collapse
	size_t numExits{0};
	// out, distance bound, test builds only: the times a face at an open edge
	// was found turned against the reference, and how many of those the
	// reference ended under, which were tested whole
	size_t numTurned{0}, numWhole{0};
	// out, distance bound, test builds only, with `wholeFaces`: the faces
	// the reference was followed under, and those cut in pieces instead
	size_t numFacesFollowed{0}, numFacesCut{0};
	// out, distance bound, test builds only: the times a collapse was measured
	size_t numMeasured{0};
#endif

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

// Collapse edges in order of quadric error while the mean squared distance of
// the new position to the planes of the merged faces stays within the edge's
// bound, or with `distance` while both surfaces stay within the tolerance of
// each other. Two interior vertices merge at the optimal point of their quadric; a
// locked or open-edge vertex keeps its place and takes the other. Single-threaded. Returns false, with the part untouched, when the
// faces do not form a manifold the half-edge structure can hold.
bool Decimate(DecimatorPart& part);

// The regularizer of one vertex: `weight` times the squared distance to the line
// through `position` along the unit vector `normal`.
DecimatorPart::Quadric LineQuadric(const HalfMesh::Vertex& position, const Eigen::Matrix<real, 3, 1>& normal, real weight);

// The plane of a face, and in `normal` its normal with the length of twice its
// area; a face without area gives nothing.
DecimatorPart::Quadric PlaneQuadric(const HalfMesh::Vertex& a, const HalfMesh::Vertex& b, const HalfMesh::Vertex& c, Eigen::Matrix<real, 3, 1>& normal);

// The weighted plane through the open edge tail -> head, perpendicular to its
// face, whose normal is given at any length.
DecimatorPart::Quadric OpenEdgeQuadric(const HalfMesh::Vertex& tail, const HalfMesh::Vertex& head, const Eigen::Matrix<real, 3, 1>& faceNormal);

// Three planes over a triangle, each given by its values at the three corners:
// `plane[i][c]` is plane i at corner c. Returns the largest value the lowest of
// the three takes over the triangle.
float HighestOfLowest(const float plane[3][3]);

#ifdef HALFMESH_TEST_HOOKS
// test builds only: whether the distance bound finds every point of the
// triangle within `tolerance`, a distance, of the surface
bool TriangleWithinForTest(const std::vector<HalfMesh::Vertex>& vertices, const std::vector<HalfMesh::Face>& faces, float tolerance, const HalfMesh::Vertex corners[3]);
#endif

} // namespace detail
} // namespace halfmesh
