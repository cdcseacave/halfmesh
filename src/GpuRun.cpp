/*
* GpuRun.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#include "GpuRun.h"

#include <halfmesh/Mesh.h>
#include <halfmesh/Util/Log.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifdef HALFMESH_CUDA
	#include "FillBound.h"
	#include "GpuDecimator.h"
#endif

namespace halfmesh {

#ifdef HALFMESH_CUDA
using math::NO_ID;

namespace {

static_assert(sizeof(Mesh::Vertex) == 3 * sizeof(float) && sizeof(Mesh::Face) == 3 * sizeof(uint32_t));

template <typename T>
const T* DataOf(std::span<const T> row) { return row.empty() ? nullptr : row.data(); }
const float* DataOf(std::span<const Mesh::Vertex> row) { return reinterpret_cast<const float*>(row.data()); }
const uint32_t* DataOf(std::span<const Mesh::Face> row) { return reinterpret_cast<const uint32_t*>(row.data()); }

// (the arrays may be in device memory: nothing is read here)
gpu::DecimateInput TaskOf(std::span<const Mesh::Vertex> vertices, std::span<const Mesh::Face> faces, const SimplifyParams& params)
{
	gpu::DecimateInput task;
	task.positions = DataOf(vertices);
	task.faces = DataOf(faces);
	task.numVertices = vertices.size();
	task.numFaces = faces.size();
	task.maxError = DataOf(params.vertexMaxError);
	task.locked = DataOf(params.locked);
	task.lockBoundaryMask = DataOf(params.lockBoundaryMask);
	if (params.reference.Given()) {
		task.refPositions = DataOf(params.reference.vertices);
		task.refFaces = DataOf(params.reference.faces);
		task.refMaxError = DataOf(params.reference.maxError);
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
	return task;
}

gpu::DecimateInput PieceOf(std::span<const Mesh::Vertex> vertices, std::span<const Mesh::Face> faces, const Mesh::PieceParams& params)
{
	gpu::DecimateInput task = TaskOf(vertices, faces, params.simplify);
	if (params.closeHoles) {
		task.closeHoles = [&holes = params.holes](gpu::HoleStrip& strip) { detail::GpuRun::FillStrip(strip, holes); };
		task.maxHoleEdges = params.holes.maxHoleEdges;
		task.exclude = DataOf(params.holes.exclude);
		task.only = DataOf(params.holes.only);
	}
	task.minFaces = params.components.minFaces;
	task.minArea = params.components.minArea;
	task.keep = DataOf(params.components.keep);
	return task;
}

bool Run(const gpu::DecimateInput& task, gpu::DecimateOutput& done)
{
	const auto start = std::chrono::steady_clock::now();
	if (!gpu::Decimate(task, done))
		return false;
	if (done.numSplit + done.numDropped + done.numDroppedFaces > 0)
		REPORT_STATUS("Simplify: input repaired first ({} degenerate or duplicate faces dropped, {} vertices split, {} unreferenced dropped)", done.numDroppedFaces, done.numSplit, done.numDropped);
	if (done.holesClosed + done.componentsRemoved > 0)
		REPORT_STATUS("Closed {} holes and removed {} small components", done.holesClosed, done.componentsRemoved);
	REPORT_STATUS("Mesh decimated: {} -> {} faces on the GPU ({:.2f}s)", task.numFaces, done.numFaces, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	return true;
}

template <typename Row>
std::vector<Row> Triples(const auto& values)
{
	std::vector<Row> rows(values.size() / 3);
	if (!rows.empty())
		std::memcpy(static_cast<void*>(rows.data()), values.data(), values.size() * sizeof(values[0]));
	return rows;
}

SimplifyArraysResult ResultOf(gpu::DecimateOutput& done, std::span<const float> maxError)
{
	SimplifyArraysResult result;
	result.vertices = Triples<Mesh::Vertex>(done.positions.host);
	result.faces = Triples<Mesh::Face>(done.faces.host);
	result.vertexOrigins = std::move(done.origin.host);
	result.faceOrigins = std::move(done.faceOrigin.host);
	result.vertexMaxError = std::move(done.maxError.host);
	result.vertexError = std::move(done.error.host);
	// (as WriteResult() has it)
	for (size_t v = 0; v < result.vertices.size(); ++v)
		if (!(result.vertexMaxError[v] > 0) && result.vertexOrigins[v] != NO_ID)
			result.vertexMaxError[v] = maxError[result.vertexOrigins[v]];
	result.maxError = std::sqrt(done.maxRatio);
	#ifdef HALFMESH_TEST_HOOKS
	result.numEdgePointsAdrift = done.numFaults;
	#endif
	return result;
}

// The calling thread on the device that holds the arrays of a task.
class OnTheirDevice
{
	public:
	explicit OnTheirDevice(const gpu::DecimateInput& task) :
	    before(gpu::UseDeviceOf(task.Rows()))
	{
		if (before < 0)
			throw std::invalid_argument("the arrays are not all in the memory of one GPU");
	}
	~OnTheirDevice() { gpu::UseDevice(before); }
	OnTheirDevice(const OnTheirDevice&) = delete;
	OnTheirDevice& operator=(const OnTheirDevice&) = delete;

	private:
	int before;
};

} // namespace

SimplifyArraysResult detail::SimplifyOnGpu(std::span<const HalfMesh::Vertex> vertices, std::span<const HalfMesh::Face> faces, const SimplifyParams& params)
{
	gpu::DecimateOutput done;
	if (Run(TaskOf(vertices, faces, params), done))
		return ResultOf(done, params.vertexMaxError);
	SimplifyArraysResult refused;
	refused.refused = true;
	return refused;
}

// The holes of a piece that is on a GPU, closed here from the faces around them.
void detail::GpuRun::FillStrip(gpu::HoleStrip& strip, const Mesh::CloseHolesParams& params)
{
	using VIndex = Mesh::VIndex;
	using FIndex = Mesh::FIndex;
	const std::size_t numVertices = strip.maxError.size(), numFaces = strip.faces.size() / 3;
	Mesh mesh;
	mesh.vertices.resize(numVertices);
	std::memcpy(static_cast<void*>(mesh.vertices.data()), strip.positions.data(), strip.positions.size() * sizeof(float));
	mesh.faces.resize(numFaces);
	std::memcpy(static_cast<void*>(mesh.faces.data()), strip.faces.data(), strip.faces.size() * sizeof(uint32_t));
	mesh.TrackOrigins();
	// (a vertex two edges from the rims has only some of its faces here, maybe in several fans)
	RepairParams fans;
	fans.weldVertices = false;
	fans.threads = params.threads;
	mesh.Repair(fans);
	std::vector<uint8_t> rim(mesh.vertices.size());
	std::vector<double> areas(mesh.vertices.size());
	for (std::size_t v = 0; v < rim.size(); ++v) {
		rim[v] = strip.rim[mesh.vertexOrigins[v]];
		areas[v] = strip.area[mesh.vertexOrigins[v]];
	}
	// the masks are in `rim`, which the border of the strip itself is not
	Mesh::CloseHolesParams holes = params;
	holes.exclude = {};
	holes.only = rim;
	std::vector<std::vector<FIndex>> fills;
	std::vector<std::vector<VIndex>> rims;
	strip.numClosed = mesh.CloseHolesImpl(holes, &fills, &rims, areas);
	if (strip.numClosed == 0)
		return;

	// in the strip's vertices again, a new one with the smallest bound of its rim
	std::vector<VIndex> index = mesh.vertexOrigins;
	for (std::size_t hole = 0; hole < fills.size(); ++hole) {
		const float bound = FillBound(rims[hole], [&](VIndex v) { return mesh.vertexOrigins[v] != NO_ID ? strip.maxError[mesh.vertexOrigins[v]] : 0.f; });
		for (const FIndex f : fills[hole])
			for (int c = 0; c < 3; ++c) {
				const VIndex v = mesh.faces[f][c];
				if (index[v] != NO_ID)
					continue;
				index[v] = static_cast<VIndex>(numVertices + strip.newMaxError.size());
				strip.newMaxError.push_back(bound);
				for (int axis = 0; axis < 3; ++axis)
					strip.newPositions.push_back(mesh.vertices[v][axis]);
			}
	}
	for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
		std::size_t at = mesh.faceOrigins[f];
		if (at == NO_ID) {
			at = strip.faces.size() / 3;
			strip.faces.resize(strip.faces.size() + 3);
		}
		for (int c = 0; c < 3; ++c)
			strip.faces[3 * at + c] = index[mesh.faces[f][c]];
	}
}

void detail::GpuRun::Decimate(Mesh& mesh, const Mesh::PieceParams& params, Mesh::PieceResult* result)
{
	gpu::DecimateInput task = PieceOf(mesh.vertices, mesh.faces, params);
	task.repair = true;
	gpu::DecimateOutput done;
	Run(task, done);
	SimplifyArraysResult decimated = ResultOf(done, params.simplify.vertexMaxError);
	mesh.TakeDecimated(decimated, result);
	if (result) {
		result->holesClosed = done.holesClosed;
		result->componentsRemoved = done.componentsRemoved;
	}
}
#endif

bool detail::GpuRun::Repairs(const RepairParams& repair)
{
	RepairParams there = Mesh::PieceParams().repair;
	there.threads = repair.threads;
	return repair == there;
}

Mesh::GpuPieceResult Mesh::DecimatePieceOnGpu(std::span<const Vertex> vertices, std::span<const Face> faces, const PieceParams& params)
{
	const auto Refuse = [](const char* why) { throw std::invalid_argument(why); };
	const SimplifyParams& simplify = params.simplify;
	for (const size_t size : {simplify.vertexMaxError.size(), simplify.locked.size(), simplify.lockBoundaryMask.size(), params.holes.exclude.size(), params.holes.only.size(), params.components.keep.size()})
		if (size != 0 && size != vertices.size())
			Refuse("a per-vertex argument does not have one entry for each vertex");
	// (the values of the reference are looked at where they are)
	SimplifyParams options = simplify;
	options.device = SimplifyDevice::Gpu;
	options.reference = {};
	if (const char* conflict = options.Conflict())
		Refuse(conflict);
	const SimplifyReference& reference = simplify.reference;
	if (reference.Given() && (reference.vertices.empty() || reference.faces.empty() || reference.maxError.size() != reference.vertices.size()))
		Refuse("a reference needs its vertices, its faces and one bound per reference vertex");
	if (!detail::GpuRun::Repairs(params.repair))
		Refuse("the GPU repairs as PieceParams does by default, and not otherwise");
	GpuPieceResult result;
	if (faces.empty() && !reference.Given())
		return result;
#ifdef HALFMESH_CUDA
	gpu::DecimateInput task = PieceOf(vertices, faces, params);
	task.onDevice = true;
	const OnTheirDevice used(task);
	gpu::DecimateOutput done;
	if (!Run(task, done))
		Refuse("the mesh is not manifold as indexed (a non-manifold edge or vertex, a duplicate or degenerate face, or an unreferenced vertex), and no repair is asked for");
	result.numVertices = done.numVertices;
	result.numFaces = done.numFaces;
	result.vertices = std::reinterpret_pointer_cast<Vertex>(done.positions.device);
	result.faces = std::reinterpret_pointer_cast<Face>(done.faces.device);
	result.vertexOrigins = std::move(done.origin.device);
	result.faceOrigins = std::move(done.faceOrigin.device);
	result.vertexMaxError = std::move(done.maxError.device);
	result.vertexError = std::move(done.error.device);
	result.maxError = std::sqrt(done.maxRatio);
	result.holesClosed = done.holesClosed;
	result.componentsRemoved = done.componentsRemoved;
#endif
	return result;
}

} // namespace halfmesh
