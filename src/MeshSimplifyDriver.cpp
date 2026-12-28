/*
* MeshSimplifyDriver.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// SimplifyArrays, bounded decimation over arrays: the repair of the input, one
// kernel on the whole mesh (Decimator.h) or one per part of a large one
// (SimplifyParts.h), and the output in the caller's terms.

#include "DecimatePart.h"
#include "IndexUtils.h"
#include "ParallelFor.h"
#include "SimplifyInput.h"
#include "SimplifyParts.h"
#ifdef HALFMESH_TEST_HOOKS
	#include "EdgeRecordsCheck.h"
#endif

#include <halfmesh/TriangleBVH.h>
#include <halfmesh/Util/Log.h>
#include <halfmesh/Util/Maths.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

#include <BS_thread_pool.hpp>

namespace halfmesh {

using namespace detail;
using math::NO_ID;

namespace {

// Faces per part of a run in parts: small enough that the working set of one
// stays in the cache, which is where most of the speed comes from. Under the
// distance bound a part also holds its reference and the search structure over
// it, and its collapses differ more in what they cost: smaller parts fit the
// cache again and even out the threads.
constexpr unsigned kDefaultPartFaces = 48 * 1024;
constexpr unsigned kDistancePartFaces = 24 * 1024;
// a mesh below this many parts is decimated whole
constexpr unsigned kMinParts = 3;

double SecondsSince(std::chrono::steady_clock::time_point start)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The caller's reference on its way into a part.
struct Reference
{
	// per vertex of it: the squared tolerance, and the face of the mesh nearest
	// to it with its distance, NO_ID when that is beyond the tolerance
	std::vector<float> tolerance;
	std::vector<FIndex> holder;
	std::vector<float> gap;
	// per vertex of the mesh: the face of the reference nearest to it with the
	// squared tolerance there, NO_ID and 0 when it is beyond that
	std::vector<uint32_t> under;
	std::vector<float> toleranceAt;
};

// a face without area, or with a vertex nowhere, is no surface
bool IsSurface(std::span<const Vertex> vertices, const Face& face)
{
	return face[0] != face[1] && face[1] != face[2] && face[2] != face[0] && vertices[face[0]].allFinite() && vertices[face[1]].allFinite() && vertices[face[2]].allFinite();
}

// The reference under each vertex of the mesh, which lies in `box`.
void FindUnder(const SimplifyInput& input, Eigen::AlignedBox<Type, 3> box, BS::light_thread_pool& pool, Reference& held)
{
	const std::span<const Vertex> refVertices = input.params.reference.vertices;
	const size_t numVertices = input.vertices.size();
	held.under.assign(numVertices, NO_ID);
	held.toleranceAt.assign(numVertices, 0.f);
	const float reach = std::sqrt(*std::max_element(held.tolerance.begin(), held.tolerance.end())) * 1.001f + std::numeric_limits<float>::min();
	box.min().array() -= reach;
	box.max().array() += reach;
	Mesh probe;
	std::vector<uint32_t> faceId;
	for (size_t f = 0; f < input.params.reference.faces.size(); ++f) {
		const Face& face = input.params.reference.faces[f];
		if (!IsSurface(refVertices, face))
			continue;
		Eigen::AlignedBox<Type, 3> around(refVertices[face[0]]);
		around.extend(refVertices[face[1]]).extend(refVertices[face[2]]);
		if (!box.intersects(around))
			continue;
		probe.faces.push_back(face);
		faceId.push_back(static_cast<uint32_t>(f));
	}
	if (probe.faces.empty())
		return;
	probe.vertices.assign(refVertices.begin(), refVertices.end());
	const TriangleBVH bvh(probe, 4u, TriangleBVH::Split::Morton);
	ParallelForPool(pool, numVertices, [&](size_t v) {
		const TriangleBVH::NearestNeighbor nearest = bvh.NearestPoint(input.vertices[v], reach);
		if (!nearest.IsValid())
			return;
		const Face& face = probe.faces[nearest.idxFace];
		const float tolerance = std::min({held.tolerance[face[0]], held.tolerance[face[1]], held.tolerance[face[2]]});
		if (!(nearest.dist * nearest.dist <= tolerance))
			return;
		held.under[v] = faceId[nearest.idxFace];
		held.toleranceAt[v] = tolerance;
	});
}

Reference HoldReference(const SimplifyInput& input)
{
	const std::span<const Vertex> refVertices = input.params.reference.vertices;
	const size_t numRef = refVertices.size();
	Reference held{std::vector<float>(numRef), std::vector<FIndex>(numRef, NO_ID), std::vector<float>(numRef, 0.f), {}, {}};
	std::vector<float>& tolerance = held.tolerance;
	for (size_t r = 0; r < numRef; ++r)
		tolerance[r] = input.params.reference.maxError[r] > 0 ? input.params.reference.maxError[r] : -1.f;
	SpreadTolerance(tolerance, input.params.reference.faces);
	Mesh probe;
	probe.vertices.assign(input.vertices.begin(), input.vertices.end());
	probe.faces.assign(input.faces.begin(), input.faces.end());
	const TriangleBVH bvh(probe);
	const Eigen::AlignedBox<Type, 3> box = bvh.GetAABBox();
	BS::light_thread_pool pool(input.params.threads);
	ParallelForPool(pool, numRef, [&](size_t r) {
		if (!(box.squaredExteriorDistance(refVertices[r]) <= tolerance[r]))
			return;
		const TriangleBVH::NearestNeighbor nearest = bvh.NearestPoint(refVertices[r], std::sqrt(tolerance[r]) * 1.001f + std::numeric_limits<float>::min());
		if (!nearest.IsValid() || !(nearest.dist * nearest.dist <= tolerance[r]))
			return;
		held.holder[r] = nearest.idxFace;
		held.gap[r] = nearest.dist;
	});
	FindUnder(input, box, pool, held);
	return held;
}

// Cut the reference down to its faces at a vertex the mesh holds or under a
// vertex of the mesh, and three rings more. Returns the index in the part of each vertex, NO_ID when cut.
std::vector<uint32_t> CutReference(const SimplifyInput& input, const Reference& held, DecimatorPart& part)
{
	const std::span<const Vertex> refVertices = input.params.reference.vertices;
	const std::span<const Face> refFaces = input.params.reference.faces;
	const size_t numRef = refVertices.size();
	std::vector<uint8_t> near(numRef), taken(refFaces.size(), 0);
	for (size_t r = 0; r < numRef; ++r)
		near[r] = held.holder[r] != NO_ID;
	for (const uint32_t f : held.under)
		if (f != NO_ID)
			near[refFaces[f][0]] = near[refFaces[f][1]] = near[refFaces[f][2]] = 1;
	for (int ring = 0; ring < 4; ++ring) {
		std::vector<uint8_t> next(near);
		for (size_t f = 0; f < refFaces.size(); ++f) {
			const Face& face = refFaces[f];
			if (taken[f] || !(near[face[0]] || near[face[1]] || near[face[2]]))
				continue;
			if (!IsSurface(refVertices, face))
				continue;
			taken[f] = 1;
			next[face[0]] = next[face[1]] = next[face[2]] = 1;
		}
		near.swap(next);
	}
	std::vector<uint32_t> local(numRef, NO_ID);
	for (size_t f = 0; f < refFaces.size(); ++f) {
		if (!taken[f])
			continue;
		Face face = refFaces[f];
		for (int c = 0; c < 3; ++c) {
			uint32_t& index = local[face[c]];
			if (index == NO_ID) {
				index = static_cast<uint32_t>(part.refId.size());
				part.refId.push_back(face[c]);
			}
			face[c] = index;
		}
		part.refFaces.push_back(face);
	}
	part.refVertices = Gather(part.refId, refVertices);
	part.refTolerance = Gather(part.refId, held.tolerance);
	return local;
}

// Give the part, which is the whole mesh, the caller's reference: each vertex of
// it goes to the vertex of the mesh that sits on it, or to the nearest face when
// that is within its tolerance; any other is held by nothing here, like one
// beyond the outline of a piece.
void SetReference(const SimplifyInput& input, DecimatorPart& part)
{
	Reference held = HoldReference(input);
	const std::vector<uint32_t> local = CutReference(input, held, part);
	part.tolerance = std::move(held.toleranceAt);
	const size_t numVertices = input.vertices.size(), numFaces = input.faces.size();
	part.refIndex.assign(numVertices, NO_ID);
	part.ownedHead.assign(numFaces, NO_ID);
	part.ownedNext.assign(part.refVertices.size(), NO_ID);
	part.faceError.assign(numFaces, 0.f);
	part.faceErrorBothWays = false;
	part.unrecorded = true;
	for (size_t r = 0; r < local.size(); ++r) {
		const FIndex f = held.holder[r];
		if (f == NO_ID || local[r] == NO_ID)
			continue;
		const Face& face = input.faces[f];
		int on = 0;
		while (on < 3 && !(input.vertices[face[on]] == input.params.reference.vertices[r] && part.refIndex[face[on]] == NO_ID))
			++on;
		if (on < 3) {
			part.refIndex[face[on]] = local[r];
			continue;
		}
		part.ownedNext[local[r]] = part.ownedHead[f];
		part.ownedHead[f] = local[r];
		part.faceError[f] = std::max(part.faceError[f], held.gap[r]);
	}
	// A locked vertex on an open edge is the outline of a piece cut from a larger
	// mesh: the reference goes on beyond it.
	if (!input.locked.empty()) {
		part.frozen = input.OpenVertices();
		for (size_t v = 0; v < numVertices; ++v)
			part.frozen[v] = part.frozen[v] && input.locked[v];
	}
}

// One kernel on the whole mesh.
SimplifiedMesh SimplifyWhole(const SimplifyInput& input, size_t targetFaces, SimplifyArraysResult& result)
{
	DecimatorPart part;
	part.faces.assign(input.faces.begin(), input.faces.end());
	part.faceId.resize(input.faces.size());
	std::iota(part.faceId.begin(), part.faceId.end(), 0u);
	part.vertexId.resize(input.vertices.size());
	std::iota(part.vertexId.begin(), part.vertexId.end(), 0u);
	part.options.targetFaces = targetFaces;
	input.SetVertices(part);
	if (input.external)
		SetReference(input, part);
#ifdef HALFMESH_TEST_HOOKS
	const bool checks = input.distance && input.params.checkEdgeRecordsForTest;
	// (the kernel takes the reference of the part)
	const DecimatorPart before = checks && input.external ? part : DecimatorPart();
#endif
	PartRun run;
	if (input.external && part.refFaces.empty()) {
		part.moved.resize(part.vertices.size(), 0); // the reference is nowhere near: the mesh stays as it is
	} else {
		run = DecimatePart(part);
		if (!run.decimated)
			REPORT_WARNING("Simplify: the half-edge structure refused the mesh; nothing decimated");
	}
	CountRun(part, run, result);
	SimplifiedMesh mesh;
	mesh.vertices = std::move(part.vertices);
	mesh.faces = std::move(part.faces);
	mesh.bound = std::move(part.bound);
	mesh.origin = std::move(part.vertexId);
	for (size_t v = 0; v < mesh.origin.size(); ++v)
		if (part.moved[v])
			mesh.origin[v] = NO_ID;
	mesh.faceOrigin = std::move(part.faceId);
	mesh.error = std::move(part.error);
	mesh.faceError = std::move(part.faceError);
#ifdef HALFMESH_TEST_HOOKS
	if (checks) {
		EdgeRecords records{.refVertices = input.vertices, .refFaces = input.faces, .refTolerance = input.tolerance, .vertices = mesh.vertices, .faces = mesh.faces, .on = mesh.origin, .ownedHead = part.ownedHead, .ownedNext = part.ownedNext, .throughHead = part.throughHead, .throughPool = part.throughPool};
		if (input.external) {
			records.refVertices = before.refVertices;
			records.refFaces = before.refFaces;
			records.refTolerance = before.refTolerance;
			records.on = part.refIndex;
			records.givenVertices = input.vertices;
			records.givenFaces = input.faces;
		}
		result.numEdgePointsAdrift = EdgePointsAdrift(records);
	}
#endif
	return mesh;
}

// The repaired input as the result, for a run with nothing to decimate.
SimplifiedMesh TakeRepaired(const SimplifyInput& input, RepairResult& repaired)
{
	SimplifiedMesh mesh;
	mesh.bound.resize(input.vertices.size());
	mesh.origin.resize(input.vertices.size());
	for (VIndex v = 0; v < mesh.origin.size(); ++v) {
		mesh.bound[v] = input.KernelBound(v);
		mesh.origin[v] = v;
	}
	mesh.faceOrigin.resize(input.faces.size());
	std::iota(mesh.faceOrigin.begin(), mesh.faceOrigin.end(), FIndex(0));
	mesh.vertices = std::move(repaired.vertices);
	mesh.faces = std::move(repaired.faces);
	return mesh;
}

// The vertices the faces still use, in their order, and the origins and errors
// in the terms of the caller.
void WriteResult(const SimplifyInput& input, SimplifiedMesh mesh, SimplifyArraysResult& result)
{
	std::vector<VIndex> index(mesh.vertices.size(), NO_ID);
	for (const Face& face : mesh.faces)
		for (int c = 0; c < 3; ++c)
			index[face[c]] = 0;
	VIndex numOut = 0;
	for (VIndex& slot : index)
		if (slot != NO_ID)
			slot = numOut++;
	const bool hasBound = input.HasBound();
	result.vertices.resize(numOut);
	result.vertexOrigins.resize(numOut);
	result.vertexMaxError.resize(hasBound ? numOut : 0);
	// the error spent, as a distance: what the vertex carried in when it has not
	// moved, then what this run measured at it or on its faces
	std::vector<float>& error = result.vertexError;
	error.assign(hasBound ? numOut : 0, 0.f);
	for (size_t v = 0; v < index.size(); ++v) {
		if (index[v] == NO_ID)
			continue;
		const VIndex out = index[v], origin = mesh.origin[v];
		result.vertices[out] = mesh.vertices[v];
		result.vertexOrigins[out] = origin == NO_ID ? NO_ID : input.Source(origin);
		if (!hasBound)
			continue;
		// a vertex a mask locked holds its bound below zero; one that holds none
		// is where it was and takes back what the caller gave it
		const float bound = std::abs(mesh.bound[v]);
		result.vertexMaxError[out] = bound > 0 || origin == NO_ID ? bound : input.CallerBound(origin);
		if (!input.spent.empty() && origin != NO_ID)
			error[out] = input.spent[origin];
		if (!mesh.error.empty())
			error[out] = std::max(error[out], mesh.error[v]);
	}
	result.faces = std::move(mesh.faces);
	for (Face& face : result.faces)
		face = Face(index[face[0]], index[face[1]], index[face[2]]);
	for (size_t f = 0; f < result.faces.size() && !mesh.faceError.empty(); ++f)
		for (int c = 0; c < 3; ++c)
			error[result.faces[f][c]] = std::max(error[result.faces[f][c]], mesh.faceError[f]);
	for (float& value : error)
		value *= value;
	result.faceOrigins = std::move(mesh.faceOrigin);
	for (FIndex& origin : result.faceOrigins)
		origin = input.FaceSource(origin);
}

} // namespace

bool SimplifyReference::Valid() const
{
	const size_t numVertices = vertices.size();
	return numVertices > 0 && !faces.empty() && maxError.size() == numVertices && std::all_of(faces.begin(), faces.end(), [numVertices](const Face& face) { return face[0] < numVertices && face[1] < numVertices && face[2] < numVertices; });
}

SimplifyArraysResult SimplifyArrays(std::span<const Vertex> vertices, std::span<const Face> faces, const SimplifyParams& params)
{
	SimplifyArraysResult result;
	const bool hasBound = !params.vertexMaxError.empty();
	ASSERT(params.target > 0);
	ASSERT(!hasBound || params.vertexMaxError.size() == vertices.size());
	ASSERT(params.locked.empty() || params.locked.size() == vertices.size());
	ASSERT(params.lockBoundaryMask.empty() || params.lockBoundaryMask.size() == vertices.size());
	ASSERT(params.vertexError.empty() || (hasBound && params.bound == ErrorBound::Quadric && params.vertexError.size() == vertices.size()));
	ASSERT(params.bound == ErrorBound::Quadric || hasBound);
	ASSERT(!params.reference.Given() || (params.bound == ErrorBound::Distance && params.reference.Valid()));
	if (faces.empty() || (!hasBound && params.target == 1.f)) {
		result.unchanged = true;
		return result;
	}
	const auto start = std::chrono::steady_clock::now();

	RepairParams repairParams;
	repairParams.weldVertices = false;
	repairParams.threads = params.threads;
	RepairResult repaired = RepairArrays(vertices, faces, repairParams);
	if (!repaired.unchanged) {
		if (!params.repair) {
			result.refused = true;
			return result;
		}
		REPORT_STATUS("Simplify: input repaired first ({} degenerate and {} duplicate faces dropped, {} vertices split, {} unreferenced dropped)",
		              repaired.stats.degenerateFaces, repaired.stats.duplicateFaces, repaired.stats.split, repaired.stats.unreferenced);
	}
	const size_t numFaces = repaired.unchanged ? faces.size() : repaired.faces.size();
	const size_t targetFaces = params.target == 1.f  ? size_t(1)
	                           : params.target > 1.f ? static_cast<size_t>(std::llround(params.target))
	                                                 : RoundCast<size_t>(numFaces * params.target);
	if (repaired.unchanged && numFaces <= targetFaces) {
		result.unchanged = true;
		return result;
	}

	const SimplifyInput input(vertices, faces, repaired, params);
	const unsigned partFaces = params.partFaces ? params.partFaces : input.distance ? kDistancePartFaces
	                                                                                : kDefaultPartFaces;
	PartsReport report;
	SimplifiedMesh mesh;
	if (numFaces <= targetFaces)
		mesh = TakeRepaired(input, repaired);
	else if (!input.external && params.target == 1.f && numFaces >= size_t(partFaces) * kMinParts)
		mesh = SimplifyInParts(input, partFaces, start, result, report);
	else
		mesh = SimplifyWhole(input, targetFaces, result);
	WriteResult(input, std::move(mesh), result);

	if (report.numParts > 1)
		REPORT_STATUS("Mesh decimated: {} -> {} faces in {} parts ({:.2f}s: partition {:.2f}, parts {:.2f}, borders {:.2f} over {} faces)",
		              faces.size(), result.faces.size(), report.numParts, SecondsSince(start), report.partition, report.parts, report.borders, report.numBorderFaces);
	else
		REPORT_STATUS("Mesh decimated: {} -> {} faces ({:.2f}s)", faces.size(), result.faces.size(), SecondsSince(start));
	return result;
}

} // namespace halfmesh
