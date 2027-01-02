/*
* Arrays.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Operations over plain vertex / face arrays. They read the input through spans,
// so a caller holding the data in another container (a numpy array, a mapped file,
// another library's mesh) runs them without first copying it into a Mesh, and they
// say where every output element came from.
#pragma once

#include <halfmesh/HalfMesh.h>

#include <span>
#include <vector>

namespace halfmesh {

// Which steps Repair runs. Each step is independent; they run in this order.
struct RepairParams
{
	// merge vertices at the same position into the first of them
	// (weldEpsilon 0: bit-equal, -0 == +0; > 0: within that distance)
	bool weldVertices{true};
	float weldEpsilon{0};
	// drop faces that repeat a vertex index
	bool dropDegenerateFaces{true};
	// drop faces over the same three vertices as an earlier face, in any winding
	bool dropDuplicateFaces{true};
	// give every fan of faces around a vertex its own vertex: the first fan keeps
	// the vertex, each further fan a copy appended after all input vertices. Two
	// faces are in one fan when they share an edge at the vertex that no third face
	// uses and that they traverse in opposite directions.
	bool splitNonManifold{true};
	// drop vertices no face references
	bool dropUnreferencedVertices{true};
	// 0 leaves every copy at its source's position, so no vertex moves. > 0 moves
	// the source and its copies by this fraction of the way to the mean of their
	// own neighbors, which keeps a later weld by position from merging them again.
	float displace{0};
	// worker threads, 0 = all; the result does not depend on it
	unsigned threads{0};

	friend bool operator==(const RepairParams&, const RepairParams&) = default;
};

struct RepairStats
{
	HalfMesh::VIndex welded{0}; // vertices merged into an earlier one
	HalfMesh::FIndex degenerateFaces{0}; // faces dropped for repeating an index
	HalfMesh::FIndex duplicateFaces{0}; // faces dropped as duplicates
	HalfMesh::VIndex split{0}; // copies appended
	HalfMesh::VIndex unreferenced{0}; // vertices dropped as unreferenced
};

struct RepairResult
{
	// true when the input needs none of the requested steps: the arrays below are
	// then empty and the input is its own repair
	bool unchanged{false};
	// surviving input vertices in their input order, then the copies
	std::vector<HalfMesh::Vertex> vertices;
	// surviving faces in their input order
	std::vector<HalfMesh::Face> faces;
	// input vertex each output vertex is, or is a copy of
	std::vector<HalfMesh::VIndex> vertexOrigins;
	// input face of each output face
	std::vector<HalfMesh::FIndex> faceOrigins;
	RepairStats stats;
};

// Make a triangle soup fit for the half-edge build without moving a vertex:
// see RepairParams for the steps. Surviving elements keep their relative order
// and nothing is renumbered beyond closing the gaps of what was dropped. The
// work is spread over the vertices, and the result is the same for any thread
// count. Every face index must address a vertex.
RepairResult RepairArrays(std::span<const HalfMesh::Vertex> vertices, std::span<const HalfMesh::Face> faces, const RepairParams& params = {});

// What SimplifyParams::vertexMaxError bounds.
enum class ErrorBound : uint8_t {
	// the mean squared distance of a new vertex to the planes of the faces it
	// replaced: fast, and not a bound on the distance between the surfaces
	Quadric,
	// the distance between the input and the output surface, both ways, as
	// measured: every input vertex and every input edge along its whole length
	// against the faces that replace them, and every new edge along its whole
	// length against the input. A new face at an open edge is tested whole where
	// it is turned against the input under its corners and the input ends under
	// it. The inside of any other new face is measured only with
	// SimplifyParams::wholeFaces, the inside of an input face never. Slower,
	// and it keeps more faces.
	Distance
};

// A surface that ErrorBound::Distance measures against in place of the input,
// SimplifyParams::reference: all three arrays, or none. It may be larger than
// the mesh and need not be manifold.
struct SimplifyReference
{
	std::span<const HalfMesh::Vertex> vertices;
	std::span<const HalfMesh::Face> faces;
	// the bound of each vertex, a SQUARED distance; one that is not positive
	// takes the smallest next to it. All finite, and at least one positive.
	std::span<const float> maxError;

	// whether any of it is given
	bool Given() const { return !vertices.empty() || !faces.empty() || !maxError.empty(); }
	// whether it is one to measure against: all three given, one finite bound for
	// each vertex and one of them positive, and every face index inside the
	// vertices
	bool Valid() const;
};

// Where a bounded run is done.
enum class SimplifyDevice : uint8_t {
	Cpu,
	// On an NVIDIA GPU, in a build with HALFMESH_CUDA: the distance bound, with
	// or without a reference of the caller's, and no face target or wholeFaces.
	// Within the same bounds as on the CPU, by another order of collapses:
	// another mesh, of about as many faces.
	Gpu
};

// whether this build and this machine can run SimplifyDevice::Gpu
bool GpuAvailable();

// What Simplify may collapse and when it stops. The per-vertex arrays have one
// entry per input vertex; on input that needs the implicit repair a copy of a
// split vertex takes its source's entries. Through Mesh::Simplify,
// maxNormalChange, minAngle, maxStep, regularize and threads apply only with a
// bound or a lock.
struct SimplifyParams
{
	// faces to keep: in (0,1) a fraction of the input, > 1 a count, 1 no face
	// target (the bound alone stops the run)
	float target{1};
	// bound on the collapse error per vertex, a SQUARED distance: an edge
	// collapses only while the mean squared distance of its optimal point to the
	// planes of the faces merged at it stays within the smaller bound of its
	// endpoints. Zero, negative or NaN locks the vertex. Empty: no bound.
	std::span<const float> vertexMaxError;
	// what vertexMaxError bounds; Distance needs a bound
	ErrorBound bound{ErrorBound::Quadric};
	// Quadric bound only: error a previous pass already spent at each vertex,
	// as that pass returned it (a SQUARED distance, like the bound). This pass
	// then works with what is left. A negative or NaN entry counts as the whole
	// bound spent. Empty: none. A later pass under the distance bound is given
	// the first input as its reference instead.
	std::span<const float> vertexError;
	// Distance bound only: what the distances are measured against, with its own
	// bound. For a later pass over a mesh an earlier pass decimated: given the
	// first input as the reference, both passes together stay within its bound.
	// A place is held to the smaller of the two bounds there, that of the
	// reference and vertexMaxError, which still locks where it is not positive.
	// A part of the mesh further from the reference than that stays as it is,
	// and is left out of the errors returned, which are those of the whole
	// output against the reference, whether a collapse touched it or not.
	// A locked vertex on an open edge is taken for the outline of a piece
	// cut from a larger mesh, where the reference goes on: no vertex merges onto
	// it. The GPU does not refuse such a merge.
	SimplifyReference reference;
	// vertices that must stay: a locked vertex that a face uses is in the output
	// at its exact position (one that no face uses goes with the repair, like any
	// other), and an edge between two locked vertices is never removed. An
	// unlocked neighbor may collapse onto a locked vertex, unless that would
	// join two locked vertices by a new edge.
	std::span<const uint8_t> locked;
	// lock every vertex on an open edge
	bool lockBoundary{false};
	// lock the open-edge vertices this mask selects
	std::span<const uint8_t> lockBoundaryMask;
	// Shape guards, in degrees; 0 disables one. A collapse is rejected when it
	// turns a surviving face by more than maxNormalChange, or when its smallest
	// new angle is below minAngle and below the smallest angle of the faces it
	// replaces: bad input never blocks, good regions never fall under minAngle.
	float maxNormalChange{75};
	float minAngle{5};
	// Quadric bound only: the furthest one collapse may move the surface, in
	// tolerances (the square root of the smaller bound of its two vertices);
	// 0 = no limit. The faces after a collapse are compared with the faces it
	// replaces, both ways. A collapse inside the surface whose faces fold over
	// each other cannot be compared and is rejected; one that moves a vertex
	// on an open edge is left to the rule for open edges. It limits each
	// collapse and not their sum: it trims the largest errors, at the price of
	// some faces and time, and does not bound them. At about 1 tolerance
	// ErrorBound::Distance keeps fewer faces and is a limit; this is for a mesh
	// where that takes too long.
	float maxStep{0};
	// Distance bound only: every face a collapse changes is shown within the
	// bound of the input all over. Without it a new face is measured along
	// its edges, and whole only at an open edge where the input ends under
	// it: on a body a few tolerances thick a face can then cut through the
	// inside, further from the input than the bound while its edges and the
	// input around it are within it. It takes longer and keeps a few more
	// faces.
	bool wholeFaces{false};
	// Weight of the regularizer against one face plane; 0 disables. It adds to
	// each vertex the squared distance to the line through it along its normal,
	// so that where the surface is flat and the planes say nothing, short edges
	// collapse first and the new vertex lands between the two it replaces. It
	// orders and places; the bound is tested without it.
	float regularize{1e-3f};
	// false refuses input that is not manifold as indexed instead of repairing it
	bool repair{true};
	// A run without a face target on a mesh of at least three parts is cut into
	// spatial parts of about this many faces (0 = the default, which is smaller
	// under the distance bound), decimated in parallel with their borders
	// locked, and finished across the borders by a second round that continues
	// from the first, itself in pieces that run in parallel. The cut depends on
	// the input alone.
	unsigned partFaces{0};
	// worker threads, 0 = all; the result does not depend on it
	unsigned threads{0};
	SimplifyDevice device{SimplifyDevice::Cpu};

	// Why these options cannot be run together, null when they can: an option of
	// the other bound, or one whose bound is missing. Mesh::Simplify refuses
	// them; SimplifyArrays needs options without a conflict.
	const char* Conflict() const;
#ifdef HALFMESH_TEST_HOOKS
	// test builds only, distance bound: the result counts the points of input
	// edges that nothing on record holds, SimplifyArraysResult::numEdgePointsAdrift
	bool checkEdgeRecordsForTest{false};
#endif
};

#ifdef HALFMESH_TEST_HOOKS
// test builds only: what the distance bound did, added up over all it ran on
struct DistanceCounters
{
	// the parts that began with a phase under the quadric bound and were
	// measured whole after it, and how often that phase was run for them in all
	size_t numPhasedParts{0}, numPhaseRuns{0};
	// the times an input edge was put on record at a face it passes over
	// between the faces that hold its ends
	size_t numThroughEdges{0};
	// with a reference given: the reference edges that left the mesh through
	// its held outline before the first collapse, each of which leaves by the
	// same edge of the outline after
	size_t numOutlineExits{0};
	// the times a face at an open edge was found turned against the input, and
	// how many of those the input ended under, which were tested whole
	size_t numTurnedFaces{0}, numWholeFaces{0};
	// with SimplifyParams::wholeFaces: the faces the input was followed under,
	// and those cut in pieces instead
	size_t numFollowedFaces{0}, numCutFaces{0};

	DistanceCounters& operator+=(const DistanceCounters& other)
	{
		numPhasedParts += other.numPhasedParts;
		numPhaseRuns += other.numPhaseRuns;
		numThroughEdges += other.numThroughEdges;
		numOutlineExits += other.numOutlineExits;
		numTurnedFaces += other.numTurnedFaces;
		numWholeFaces += other.numWholeFaces;
		numFollowedFaces += other.numFollowedFaces;
		numCutFaces += other.numCutFaces;
		return *this;
	}
};
#endif

struct SimplifyArraysResult
{
	// true when nothing was to be done: the arrays below are then empty and the
	// input is the result
	bool unchanged{false};
	// true when the input needs a repair that SimplifyParams::repair forbids;
	// nothing was done
	bool refused{false};
	std::vector<HalfMesh::Vertex> vertices;
	std::vector<HalfMesh::Face> faces;
	// input vertex each output vertex is, at its exact input position (for the
	// copy of a split vertex, its source); NO_ID for a vertex a collapse placed
	// somewhere new
	std::vector<HalfMesh::VIndex> vertexOrigins;
	// input face of each output face
	std::vector<HalfMesh::FIndex> faceOrigins;
	// with a bound given: the bound of each output vertex (a merged vertex holds
	// the smaller of the two it replaced, also when a mask locked it)
	std::vector<float> vertexMaxError;
	// With a bound given: the error spent at each output vertex, a SQUARED
	// distance. Distance bound: the largest distance on the faces around the
	// vertex, measured or bounded from above. It may exceed vertexMaxError of
	// the vertex, since those faces reach places with a larger bound, and it is
	// no input to a later pass. Quadric bound: the mean squared distance to the
	// planes the vertex merged, SimplifyParams::vertexError included, for a
	// later pass to be given.
	std::vector<float> vertexError;
	// distance bound: the largest ratio of a distance, measured or bounded
	// from above, to the tolerance at its place, never above 1. Of the
	// collapses done, or with a reference of the whole output. Bounded only as
	// closely as the tolerance asks: it may be near 1 for surfaces that touch.
	// On the GPU this and vertexError take the distance to the face that holds
	// a place, which need not be the nearest one, and against a reference up
	// to 1.0003 passes, and more where a tolerance is near what floats tell apart.
	float maxError{0};
#ifdef HALFMESH_TEST_HOOKS
	// test builds only: the chunks the second round of a run in parts was cut
	// into, the passes after its first and their chunks, and the passes whose
	// chunks shared one reference
	unsigned numChunks{0}, numJointPasses{0}, numJointChunks{0}, numSharedPasses{0};
	DistanceCounters counters;
	// test builds only, distance bound: how many such records the chunks of
	// the second round were handed with their faces
	size_t numThroughCarried{0};
	// test builds only, distance bound, with SimplifyParams::checkEdgeRecordsForTest:
	// the points sampled on input edges further than the tolerance from every
	// face that holds an end of the edge or has it on record; with a reference
	// given, of those the mesh as it came was within the tolerance of, unless
	// that of a place that stays. On the GPU: what did not fit together in the
	// connectivity and the record after a round
	size_t numEdgePointsAdrift{0};
#endif
};

// Bounded QEM decimation over arrays, the engine behind Mesh::Simplify(params).
// A vertex on an open edge never moves: it leaves only by a collapse along the
// boundary, and only while every input vertex the new open edge replaces stays
// within its own bound of it, so an open boundary stays within the bound of the
// input's, in both directions.
// Needs a bound or a face target; every per-vertex argument must have one entry
// per vertex. Input that is not manifold as indexed is repaired first, without
// a weld and without moving a vertex. Output order: unrelated to the input's,
// see the origin maps.
SimplifyArraysResult SimplifyArrays(std::span<const HalfMesh::Vertex> vertices, std::span<const HalfMesh::Face> faces, const SimplifyParams& params);

} // namespace halfmesh
