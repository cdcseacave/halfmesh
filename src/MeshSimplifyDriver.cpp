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
#ifdef HALFMESH_CUDA
	#include "GpuDecimator.h"
#endif
#include "IndexUtils.h"
#include "SimplifyInput.h"
#include "SimplifyParts.h"
#ifdef HALFMESH_TEST_HOOKS
	#include "EdgeRecordsCheck.h"
#endif

#include <halfmesh/Util/Log.h>
#include <halfmesh/Util/Maths.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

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

// One kernel on the whole mesh, for a run without a reference of the caller's.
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
	if (!DecimatePart(part).decimated)
		REPORT_WARNING("Simplify: the half-edge structure refused the mesh; nothing decimated");
	CountRun(part, result);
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
	if (input.distance && input.params.checkEdgeRecordsForTest)
		result.numEdgePointsAdrift = EdgePointsAdrift({.refVertices = input.vertices, .refFaces = input.faces, .refTolerance = input.tolerance, .vertices = mesh.vertices, .faces = mesh.faces, .on = mesh.origin, .ownedHead = part.ownedHead, .ownedNext = part.ownedNext, .through = part.through});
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

#ifdef HALFMESH_CUDA
// False when the input is not fit for the device as it is.
bool RunOnGpu(std::span<const Vertex> vertices, std::span<const Face> faces, std::span<const float> maxError, std::span<const uint8_t> locked, std::span<const uint8_t> lockBoundaryMask, const SimplifyParams& params, SimplifyArraysResult& result)
{
	static_assert(sizeof(Vertex) == 3 * sizeof(float) && sizeof(Face) == 3 * sizeof(uint32_t));
	gpu::DecimateInput task;
	task.positions = vertices.data()->data();
	task.faces = faces.data()->data();
	task.maxError = maxError.data();
	task.locked = locked.empty() ? nullptr : locked.data();
	task.lockBoundaryMask = lockBoundaryMask.empty() ? nullptr : lockBoundaryMask.data();
	task.numVertices = vertices.size();
	task.numFaces = faces.size();
	if (params.reference.Given()) {
		task.refPositions = params.reference.vertices.data()->data();
		task.refFaces = params.reference.faces.data()->data();
		task.refMaxError = params.reference.maxError.data();
		task.numRefVertices = params.reference.vertices.size();
		task.numRefFaces = params.reference.faces.size();
	}
	task.lockBoundary = params.lockBoundary;
	task.maxNormalChange = params.maxNormalChange;
	task.minAngle = params.minAngle;
	task.regularize = params.regularize;
	task.repair = params.repair;
	#ifdef HALFMESH_TEST_HOOKS
	task.countFaults = params.checkEdgeRecordsForTest;
	#endif
	gpu::DecimateOutput done;
	if (!gpu::Decimate(task, done))
		return false;
	if (done.numSplit + done.numDropped > 0)
		REPORT_STATUS("Simplify: input repaired first ({} vertices split, {} unreferenced dropped)", done.numSplit, done.numDropped);
	const size_t numVertices = done.origin.size();
	result.vertices.resize(numVertices);
	std::memcpy(result.vertices.data()->data(), done.positions.data(), done.positions.size() * sizeof(float));
	result.faces.resize(done.faceOrigin.size());
	std::memcpy(result.faces.data()->data(), done.faces.data(), done.faces.size() * sizeof(uint32_t));
	result.vertexOrigins = std::move(done.origin);
	result.faceOrigins = std::move(done.faceOrigin);
	result.vertexMaxError = std::move(done.maxError);
	result.vertexError = std::move(done.error);
	for (size_t v = 0; v < numVertices; ++v) {
		// (as WriteResult() has it)
		if (!(result.vertexMaxError[v] > 0) && result.vertexOrigins[v] != NO_ID)
			result.vertexMaxError[v] = maxError[result.vertexOrigins[v]];
		result.vertexError[v] *= result.vertexError[v];
	}
	result.maxError = std::sqrt(done.maxRatio);
	#ifdef HALFMESH_TEST_HOOKS
	result.numEdgePointsAdrift = done.numFaults;
	#endif
	return true;
}

// The whole run on the device. Faces that repeat a vertex or another face, which
// are rare, are dropped here first.
void SimplifyOnGpu(std::span<const Vertex> vertices, std::span<const Face> faces, const SimplifyParams& params, SimplifyArraysResult& result)
{
	if (RunOnGpu(vertices, faces, params.vertexMaxError, params.locked, params.lockBoundaryMask, params, result))
		return;
	if (!params.repair) {
		result.refused = true;
		return;
	}
	RepairParams repairParams;
	repairParams.weldVertices = false;
	repairParams.threads = params.threads;
	const RepairResult repaired = RepairArrays(vertices, faces, repairParams);
	if (repaired.faces.empty())
		return;
	const std::vector<VIndex>& origins = repaired.vertexOrigins;
	const std::vector<float> maxError = Gather(origins, params.vertexMaxError);
	const std::vector<uint8_t> locked = params.locked.empty() ? std::vector<uint8_t>() : Gather(origins, params.locked);
	const std::vector<uint8_t> mask = params.lockBoundaryMask.empty() ? std::vector<uint8_t>() : Gather(origins, params.lockBoundaryMask);
	if (!RunOnGpu(repaired.vertices, repaired.faces, maxError, locked, mask, params, result))
		throw std::runtime_error("GPU decimation: the repaired input was refused");
	for (VIndex& origin : result.vertexOrigins)
		origin = origin == NO_ID ? NO_ID : origins[origin];
	for (FIndex& origin : result.faceOrigins)
		origin = repaired.faceOrigins[origin];
}
#endif

} // namespace

bool SimplifyReference::Valid() const
{
	const size_t numVertices = vertices.size();
	return numVertices > 0 && !faces.empty() && maxError.size() == numVertices && std::all_of(maxError.begin(), maxError.end(), [](float bound) { return std::isfinite(bound); }) && std::any_of(maxError.begin(), maxError.end(), [](float bound) { return bound > 0; }) && std::all_of(faces.begin(), faces.end(), [numVertices](const Face& face) { return face[0] < numVertices && face[1] < numVertices && face[2] < numVertices; });
}

const char* SimplifyParams::Conflict() const
{
	const bool distance = bound == ErrorBound::Distance;
	if (vertexMaxError.empty() && (distance || !vertexError.empty()))
		return "the distance bound and vertexError need vertexMaxError";
	if (distance && !vertexError.empty())
		return "vertexError belongs to the quadric bound; give a later pass under the distance bound the first input as its reference";
	if (distance && maxStep > 0)
		return "maxStep limits a collapse of the quadric bound; the distance bound already bounds the distance";
	if (!distance && wholeFaces)
		return "wholeFaces belongs to the distance bound";
	if (reference.Given() && !(distance && reference.Valid()))
		return "a reference needs its vertices, its faces with every index inside them, one finite bound per reference vertex with at least one of them positive, and the distance bound";
	if (device == SimplifyDevice::Gpu && (!distance || wholeFaces || target != 1.f))
		return "the GPU runs the distance bound without a face target or wholeFaces";
	if (device == SimplifyDevice::Gpu && !GpuAvailable())
		return "no GPU to run on: this build is without HALFMESH_CUDA, or there is no device";
	return nullptr;
}

bool GpuAvailable()
{
#ifdef HALFMESH_CUDA
	return gpu::Available();
#else
	return false;
#endif
}

SimplifyArraysResult SimplifyArrays(std::span<const Vertex> vertices, std::span<const Face> faces, const SimplifyParams& params)
{
	SimplifyArraysResult result;
	const bool hasBound = !params.vertexMaxError.empty();
	ASSERT(params.target > 0);
	ASSERT(!hasBound || params.vertexMaxError.size() == vertices.size());
	ASSERT(params.locked.empty() || params.locked.size() == vertices.size());
	ASSERT(params.lockBoundaryMask.empty() || params.lockBoundaryMask.size() == vertices.size());
	ASSERT(params.vertexError.empty() || params.vertexError.size() == vertices.size());
	ASSERT(!params.Conflict());
	if (faces.empty() || (!hasBound && params.target == 1.f)) {
		result.unchanged = true;
		return result;
	}
	const auto start = std::chrono::steady_clock::now();
	if (params.device == SimplifyDevice::Gpu) {
#ifdef HALFMESH_CUDA
		SimplifyOnGpu(vertices, faces, params, result);
		REPORT_STATUS("Mesh decimated: {} -> {} faces on the GPU ({:.2f}s)", faces.size(), result.faces.size(), SecondsSince(start));
		return result;
#else
		throw std::runtime_error("GPU decimation: this build is without HALFMESH_CUDA");
#endif
	}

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
	// (also a mesh nothing is taken from; the repair may leave no face)
	const bool measures = params.reference.Given() && numFaces > 0;
	if (repaired.unchanged && numFaces <= targetFaces && !measures) {
		result.unchanged = true;
		return result;
	}

	const SimplifyInput input(vertices, faces, repaired, params);
	const unsigned partFaces = params.partFaces ? params.partFaces : input.distance ? kDistancePartFaces
	                                                                                : kDefaultPartFaces;
	PartsReport report;
	SimplifiedMesh mesh;
	if (numFaces <= targetFaces && !measures)
		mesh = TakeRepaired(input, repaired);
	else if (params.target == 1.f && numFaces >= size_t(partFaces) * kMinParts)
		mesh = SimplifyInParts(input, partFaces, targetFaces, start, result, report);
	else if (input.external)
		mesh = SimplifyInParts(input, 0, targetFaces, start, result, report);
	else
		mesh = SimplifyWhole(input, targetFaces, result);
	WriteResult(input, std::move(mesh), result);

	if (report.numParts > 1)
		REPORT_STATUS("Mesh decimated: {} -> {} faces in {} parts ({:.2f}s: partition {:.2f}, parts {:.2f}, borders {:.2f} over {} faces)",
		              faces.size(), result.faces.size(), report.numParts, SecondsSince(start), report.partition, report.parts, report.borders, report.numBorderFaces);
	else
		REPORT_STATUS("Mesh decimated: {} -> {} faces in one part, on one thread ({:.2f}s)", faces.size(), result.faces.size(), SecondsSince(start));
	return result;
}

} // namespace halfmesh
