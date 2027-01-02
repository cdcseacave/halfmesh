/*
* binding.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// pybind11 bindings for the halfmesh library — the native half of the
// pip-installable `halfmesh` package (see python/halfmesh/__init__.py).
// numpy in and out, and for the GPU decimation arrays on the GPU as well (GpuArrays.h);
// no other library is needed for either.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <halfmesh/Arrays.h>
#include <halfmesh/Mesh.h>
#include <halfmesh/Version.h>
#include <halfmesh/Parametrize.h>
#include <halfmesh/AtlasCharting.h>
#include <halfmesh/AtlasPacking.h>
#include <halfmesh/RectPacking.h>

#include "GpuArrays.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace py = pybind11;

using halfmesh::Mesh;

namespace {

using VertArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using FaceArray = py::array_t<uint32_t, py::array::c_style | py::array::forcecast>;
using BoundArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Int64Array = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
// a page size: one int for a square page, or (width, height)
using PageSizeArg = std::variant<int, std::array<int, 2>>;

// The memcpy bulk copies below require the element types to be padding-free
// scalar triples. Size-only, like the asserts guarding the same copies in
// src/MeshIO.cpp: Eigen's fixed-size matrices fail is_trivially_copyable
// (user-provided copy-assignment) even though their storage is a plain array.
static_assert(sizeof(Mesh::Vertex) == 3 * sizeof(float),
              "Mesh::Vertex must be memcpy-compatible with float[3]");
static_assert(sizeof(Mesh::Face) == 3 * sizeof(uint32_t),
              "Mesh::Face must be memcpy-compatible with uint32_t[3]");

// Shape and index-range checks shared by everything that takes a mesh.
void CheckArrays(const VertArray& v, const FaceArray& f);

Mesh MeshFromArrays(const VertArray& v, const FaceArray& f)
{
	CheckArrays(v, f);
	Mesh m;
	// Bulk-copy the buffers (memcpy compatibility static_asserted above). The
	// empty guards matter: a zero-size numpy array may hand out a null data
	// pointer, and memcpy(dst, nullptr, 0) is undefined behavior.
	m.vertices.resize(static_cast<size_t>(v.shape(0)));
	if (!m.vertices.empty())
		std::memcpy(static_cast<void*>(m.vertices.data()), v.data(), sizeof(float) * 3 * m.vertices.size());
	m.faces.resize(static_cast<size_t>(f.shape(0)));
	if (!m.faces.empty())
		std::memcpy(static_cast<void*>(m.faces.data()), f.data(), sizeof(uint32_t) * 3 * m.faces.size());
	return m;
}

void CheckArrays(const VertArray& v, const FaceArray& f)
{
	if (v.ndim() != 2 || v.shape(1) != 3)
		throw py::value_error("vertices must have shape [N,3] (float32)");
	if (f.ndim() != 2 || f.shape(1) != 3)
		throw py::value_error("faces must have shape [M,3] (uint32)");
	const auto numVertices = static_cast<uint64_t>(v.shape(0));
	if (numVertices == 0 && f.shape(0) != 0)
		throw py::value_error("faces reference vertices, but vertices array is empty");
	const uint32_t* faceData = f.data();
	const size_t numFaceIndices = static_cast<size_t>(f.shape(0)) * 3;
	for (size_t i = 0; i < numFaceIndices; ++i) {
		if (faceData[i] >= numVertices)
			throw py::value_error("face index " + std::to_string(faceData[i]) + " is out of range for " + std::to_string(numVertices) + " vertices");
	}
}

// A numpy array over `values` without a copy: the vector moves to the heap and
// is freed with the array.
template <typename T, typename Scalar>
py::array OwningArray(std::vector<T>&& values, std::vector<py::ssize_t> shape)
{
	static_assert(sizeof(T) % sizeof(Scalar) == 0);
	if (values.empty())
		return py::array(py::dtype::of<Scalar>(), std::move(shape));
	auto* owner = new std::vector<T>(std::move(values));
	const py::capsule keep(owner, [](void* held) { delete static_cast<std::vector<T>*>(held); });
	return py::array(py::dtype::of<Scalar>(), std::move(shape), owner->data(), keep);
}

// An origin map as int64 with -1 for an element that has no source.
py::array_t<int64_t> MapArray(const std::vector<uint32_t>& origins)
{
	py::array_t<int64_t> map(static_cast<py::ssize_t>(origins.size()));
	int64_t* out = map.mutable_data();
	for (size_t i = 0; i < origins.size(); ++i)
		out[i] = origins[i] == math::NO_ID ? int64_t(-1) : static_cast<int64_t>(origins[i]);
	return map;
}

// The maps of a mesh whose origins were tracked from the input arrays on.
py::dict MapsFromMesh(Mesh& m)
{
	m.SyncFaces();
	py::dict maps;
	maps["vertex_map"] = MapArray(m.vertexOrigins);
	maps["face_map"] = MapArray(m.faceOrigins);
	return maps;
}

// on_non_manifold: "repair" lets the operation manifoldize the input in place
// (no vertex moves), "raise" refuses input that would need it.
void ApplyNonManifoldPolicy(Mesh& mesh, const std::string& policy)
{
	if (policy == "repair")
		return;
	if (policy != "raise")
		throw py::value_error("on_non_manifold must be 'repair' or 'raise', got '" + policy + "'");
	if (mesh.faces.empty())
		return;
	bool built = false;
	{
		py::gil_scoped_release release;
		built = mesh.BuildHalfEdges();
	}
	if (!built)
		throw py::value_error("input is not manifold as indexed (a non-manifold edge or vertex, a duplicate or degenerate face, or an unreferenced vertex); call repair() first, or pass on_non_manifold='repair'");
}

// A per-vertex boolean mask as bytes; None is no mask. Boolean only: forcecasting
// would read any nonzero number as set.
std::vector<uint8_t> MaskPerVertex(const py::object& mask, py::ssize_t numVertices, const char* name)
{
	std::vector<uint8_t> values;
	if (mask.is_none())
		return values;
	const py::array array = py::array::ensure(mask);
	if (!array || array.dtype().kind() != 'b' || array.ndim() != 1 || array.shape(0) != numVertices)
		throw py::value_error(std::string(name) + " must be a boolean array of shape [N] matching the N vertices");
	const py::array_t<bool, py::array::c_style | py::array::forcecast> flags(array);
	values.resize(static_cast<size_t>(numVertices));
	for (py::ssize_t i = 0; i < numVertices; ++i)
		values[static_cast<size_t>(i)] = flags.at(i) ? 1 : 0;
	return values;
}

py::tuple ArraysFromMesh(Mesh& m)
{
	m.SyncFaces();
	py::array_t<float> v({static_cast<py::ssize_t>(m.vertices.size()), py::ssize_t(3)});
	if (!m.vertices.empty())
		std::memcpy(v.mutable_data(), m.vertices.data(), sizeof(float) * 3 * m.vertices.size());
	py::array_t<uint32_t> f({static_cast<py::ssize_t>(m.faces.size()), py::ssize_t(3)});
	if (!m.faces.empty())
		std::memcpy(f.mutable_data(), m.faces.data(), sizeof(uint32_t) * 3 * m.faces.size());
	return py::make_tuple(std::move(v), std::move(f));
}

// Run a counting op without the GIL and return (vertices, faces, count), with
// the origin maps appended when asked for. Tracking starts before anything can
// touch the mesh, so the maps cover an implicit repair too.
template <typename Op>
py::tuple ArraysWithCount(Mesh& mesh, Op op, bool returnMaps = false, const std::string& onNonManifold = "repair")
{
	if (returnMaps && !mesh.TracksOrigins())
		mesh.TrackOrigins();
	ApplyNonManifoldPolicy(mesh, onNonManifold);
	const auto count = [&] {
		py::gil_scoped_release release;
		return op(mesh);
	}();
	py::tuple vf = ArraysFromMesh(mesh);
	if (!returnMaps)
		return py::make_tuple(vf[0], vf[1], count);
	return py::make_tuple(vf[0], vf[1], count, MapsFromMesh(mesh));
}

// Copy a per-vertex [N] array, never alias it: the op runs without the GIL, so it
// must not read a buffer Python could resize or free underneath it.
std::vector<float> CopyPerVertex(const BoundArray& a, py::ssize_t numVertices, const char* name)
{
	if (a.ndim() != 1 || a.shape(0) != numVertices)
		throw py::value_error(std::string(name) + " must have shape [N] matching the N vertices");
	std::vector<float> values(static_cast<size_t>(numVertices));
	if (!values.empty())
		std::memcpy(values.data(), a.data(), sizeof(float) * values.size());
	return values;
}

// Integer dtypes only: forcecasting a boolean array would read True/False as 1/0,
// and a float array would be truncated, instead of either failing.
Int64Array IntegerArray(const py::array& a, py::ssize_t ndim, const char* error)
{
	const char kind = a.dtype().kind();
	if (a.ndim() != ndim || (kind != 'i' && kind != 'u'))
		throw py::value_error(error);
	return Int64Array::ensure(a);
}

// [N,2] integer (width, height) pairs as the cv::Rect list RectPacking.h consumes.
std::vector<cv::Rect> RectsFromSizes(const py::array& sizes)
{
	const Int64Array s = IntegerArray(sizes, 2, "sizes must be an [N,2] integer array of (width, height)");
	if (s.shape(1) != 2)
		throw py::value_error("sizes must be an [N,2] integer array of (width, height)");
	std::vector<cv::Rect> rects;
	rects.reserve(static_cast<size_t>(s.shape(0)));
	const int64_t* wh = s.data();
	for (py::ssize_t i = 0; i < s.shape(0); ++i) {
		const int64_t w = wh[2 * i];
		const int64_t h = wh[2 * i + 1];
		// a negative size is a caller bug, not the "degenerate, left unpacked" a zero is
		if (w < 0 || h < 0 || w > std::numeric_limits<int>::max() || h > std::numeric_limits<int>::max())
			throw py::value_error("rect sizes must lie in [0, 2^31 - 1], got (" + std::to_string(w) + ", " + std::to_string(h) + ")");
		rects.emplace_back(0, 0, static_cast<int>(w), static_cast<int>(h));
	}
	return rects;
}

cv::Size ToSize(const PageSizeArg& size)
{
	if (const int* side = std::get_if<int>(&size))
		return cv::Size(*side, *side);
	const auto& wh = std::get<std::array<int, 2>>(size);
	return cv::Size(wh[0], wh[1]);
}

// Build the half-edge up front for an op taking an argument stated over INPUT vertex
// indices. A failed build would make the op repair and potentially remap vertices,
// silently misaddressing the argument, so require callers to repair first instead.
void RequireIndexStableBuild(Mesh& mesh, const char* name, const char* elementKind = "vertices")
{
	if (mesh.faces.empty())
		return;
	bool built = false;
	{
		py::gil_scoped_release release;
		built = mesh.halfMesh.Build(mesh);
	}
	if (!built)
		throw py::value_error(std::string("input requires topology repair, so ") + name + " may no longer address its " + elementKind + "; call repair() first and state it over its output");
}

// The vertex count of an argument whose shape has not been checked yet.
py::ssize_t Rows(const VertArray& v)
{
	if (v.ndim() != 2 || v.shape(1) != 3)
		throw py::value_error("vertices must have shape [N,3] (float32)");
	return v.shape(0);
}

// vertex_error: one squared distance per vertex, under the quadric bound. One
// that is none (negative, NaN) would read as the whole bound spent.
void CheckSpentError(const std::optional<BoundArray>& vertexError, py::ssize_t numVertices, const std::string& bound)
{
	if (!vertexError)
		return;
	if (bound == "distance")
		throw py::value_error("vertex_error belongs to bound='quadric': give a later pass under bound='distance' the first input as its reference (reference_vertices, reference_faces, reference_max_error)");
	if (vertexError->ndim() != 1 || vertexError->shape(0) != numVertices)
		throw py::value_error("vertex_error must have shape [N] matching the N vertices");
	const float* values = vertexError->data();
	for (py::ssize_t i = 0; i < numVertices; ++i)
		if (!(values[i] >= 0.f) || !std::isfinite(values[i]))
			throw py::value_error("vertex_error must be finite and >= 0 (squared distances)");
}

// reference_vertices, reference_faces and reference_max_error of a bounded run,
// read in place for the duration of the call.
struct ReferenceArguments
{
	const std::optional<VertArray>& vertices;
	const std::optional<FaceArray>& faces;
	const std::optional<BoundArray>& maxError;
};

void SetReference(halfmesh::SimplifyParams& params, const ReferenceArguments& reference, bool distance)
{
	if (!reference.vertices && !reference.faces && !reference.maxError)
		return;
	if (!reference.vertices || !reference.faces || !reference.maxError)
		throw py::value_error("reference_vertices, reference_faces and reference_max_error go together: pass all three or none");
	if (!distance)
		throw py::value_error("a reference is measured against, which is bound='distance' (with vertex_max_error)");
	const VertArray& v = *reference.vertices;
	const FaceArray& f = *reference.faces;
	if (v.ndim() != 2 || v.shape(1) != 3 || f.ndim() != 2 || f.shape(1) != 3 || f.shape(0) == 0)
		throw py::value_error("reference_vertices must have shape [R,3] (float32) and reference_faces shape [K,3] (uint32), K > 0");
	const size_t numVertices = static_cast<size_t>(v.shape(0)), numFaces = static_cast<size_t>(f.shape(0));
	if (reference.maxError->ndim() != 1 || static_cast<size_t>(reference.maxError->shape(0)) != numVertices)
		throw py::value_error("reference_max_error must have shape [R] matching the R reference vertices");
	const uint32_t* indices = f.data();
	for (size_t i = 0; i < numFaces * 3; ++i)
		if (indices[i] >= numVertices)
			throw py::value_error("reference face index " + std::to_string(indices[i]) + " is out of range for " + std::to_string(numVertices) + " reference vertices");
	const float* bounds = reference.maxError->data();
	if (!std::all_of(bounds, bounds + numVertices, [](float bound) { return std::isfinite(bound); }))
		throw py::value_error("reference_max_error must be finite: it has a NaN or infinite entry");
	if (!std::any_of(bounds, bounds + numVertices, [](float bound) { return bound > 0; }))
		throw py::value_error("reference_max_error has no positive entry: a reference needs at least one positive bound (squared distances)");
	params.reference = {{reinterpret_cast<const Mesh::Vertex*>(v.data()), numVertices}, {reinterpret_cast<const Mesh::Face*>(f.data()), numFaces}, {bounds, numVertices}};
}

// max_step limits a collapse of the quadric bound: the distance bound would drop it
void CheckMaxStep(float maxStep, const std::string& bound)
{
	if (!(maxStep >= 0.f) || !std::isfinite(maxStep))
		throw py::value_error("max_step must be finite and >= 0 (0 = no limit)");
	if (maxStep > 0.f && bound == "distance")
		throw py::value_error("max_step limits a collapse under bound='quadric'; bound='distance' already bounds the distance: leave it at 0");
}

// whole_faces is part of the distance bound: the quadric bound would drop it
void CheckWholeFaces(bool wholeFaces, const std::string& bound)
{
	if (wholeFaces && bound != "distance")
		throw py::value_error("whole_faces holds the inside of each new face within the bound, which is bound='distance'");
}

halfmesh::SimplifyDevice ParseDevice(const std::string& device)
{
	if (device != "cpu" && device != "gpu")
		throw py::value_error("device must be 'cpu' or 'gpu', got '" + device + "'");
	return device == "gpu" ? halfmesh::SimplifyDevice::Gpu : halfmesh::SimplifyDevice::Cpu;
}

// Options the library does not run together, for those the checks above, which
// name the argument, do not know of.
void CheckConflict(const halfmesh::SimplifyParams& params)
{
	if (const char* conflict = params.Conflict())
		throw py::value_error(conflict);
}

// The options of a bounded decimation and of the stages before it, without the arrays.
struct PieceOptions
{
	const std::string& bound;
	bool lockBoundary{false};
	float minAngle, maxNormalChange, maxStep;
	bool wholeFaces;
	float regularize;
	unsigned threads;
	bool closeHoles{true};
	std::optional<unsigned> maxHoleEdges{};
	std::optional<float> maxPerimeter{}, maxDiameter{};
	const std::string& fill;
	unsigned minComponentFaces{0};
	std::optional<float> minComponentArea{};
	halfmesh::SimplifyDevice device{halfmesh::SimplifyDevice::Cpu};
};

Mesh::PieceParams ParamsOf(const std::string& prefix, const PieceOptions& options)
{
	if (options.bound != "quadric" && options.bound != "distance")
		throw py::value_error("bound must be 'quadric' or 'distance', got '" + options.bound + "'");
	if (!(options.minAngle >= 0.f) || !(options.minAngle < 60.f) || !(options.maxNormalChange >= 0.f) || !(options.maxNormalChange <= 180.f))
		throw py::value_error(prefix + "min_angle must lie in [0, 60) and max_normal_change in [0, 180] degrees (0 disables)");
	if (!(options.regularize >= 0.f) || !std::isfinite(options.regularize))
		throw py::value_error(prefix + "regularize must be finite and >= 0 (0 disables)");
	CheckMaxStep(options.maxStep, options.bound);
	CheckWholeFaces(options.wholeFaces, options.bound);
	Mesh::PieceParams params;
	using Holes = Mesh::CloseHolesParams;
	if (options.fill == "triangulate")
		params.holes.fill = Holes::Fill::Triangulate;
	else if (options.fill == "refine")
		params.holes.fill = Holes::Fill::Refine;
	else if (options.fill != "refine_fair")
		throw py::value_error("fill must be 'triangulate', 'refine' or 'refine_fair', got '" + options.fill + "'");
	const auto Limit = [](const std::optional<float>& limit, const char* what) {
		if (!limit)
			return 0.f;
		if (!(*limit > 0.f) || !std::isfinite(*limit))
			throw py::value_error(std::string(what) + " must be finite and > 0, or None for no limit");
		return *limit;
	};
	params.holes.maxPerimeter = Limit(options.maxPerimeter, "max_perimeter");
	params.holes.maxDiameter = Limit(options.maxDiameter, "max_diameter");
	params.holes.maxHoleEdges = options.maxHoleEdges.value_or(0u);
	// 0 edges closes nothing, as in close_holes; None is no edge limit
	params.closeHoles = options.closeHoles && !(options.maxHoleEdges && *options.maxHoleEdges == 0);
	params.components.minFaces = options.minComponentFaces;
	params.components.minArea = Limit(options.minComponentArea, "min_component_area");
	params.simplify.lockBoundary = options.lockBoundary;
	params.simplify.bound = options.bound == "distance" ? halfmesh::ErrorBound::Distance : halfmesh::ErrorBound::Quadric;
	params.simplify.minAngle = options.minAngle;
	params.simplify.maxNormalChange = options.maxNormalChange;
	params.simplify.regularize = options.regularize;
	params.simplify.maxStep = options.maxStep;
	params.simplify.wholeFaces = options.wholeFaces;
	params.simplify.threads = options.threads;
	params.simplify.device = options.device;
	params.repair.threads = options.threads;
	params.holes.threads = options.threads;
	return params;
}

// decimate_piece and finish_seam: Mesh::DecimatePiece on a copy of the arrays.
struct PieceArguments
{
	PieceOptions options;
	const py::object& locked;
	const py::object& lockBoundaryMask;
	const std::optional<BoundArray>& vertexError;
	std::vector<uint8_t> exclude{}, only{};
	const py::object& keep;
	ReferenceArguments reference;
	bool returnInfo;
};

py::object RunPiece(const char* name, const VertArray& v, const FaceArray& f, const BoundArray& vertexMaxError, const PieceArguments& args)
{
	const py::ssize_t numVertices = Rows(v);
	if (vertexMaxError.ndim() != 1 || vertexMaxError.shape(0) != numVertices)
		throw py::value_error("vertex_max_error must have shape [N] matching the N vertices");
	Mesh::PieceParams params = ParamsOf(std::string(name) + " ", args.options);
	CheckSpentError(args.vertexError, numVertices, args.options.bound);
	params.holes.exclude = args.exclude;
	params.holes.only = args.only;
	const std::vector<uint8_t> keepMask = MaskPerVertex(args.keep, numVertices, "keep");
	params.components.keep = keepMask;
	const std::vector<uint8_t> lockedMask = MaskPerVertex(args.locked, numVertices, "locked");
	const std::vector<uint8_t> boundaryMask = MaskPerVertex(args.lockBoundaryMask, numVertices, "lock_boundary_mask");
	params.simplify.vertexMaxError = std::span<const float>(vertexMaxError.data(), static_cast<size_t>(numVertices));
	if (args.vertexError)
		params.simplify.vertexError = std::span<const float>(args.vertexError->data(), static_cast<size_t>(numVertices));
	params.simplify.locked = lockedMask;
	params.simplify.lockBoundaryMask = boundaryMask;
	SetReference(params.simplify, args.reference, args.options.bound == "distance");
	CheckConflict(params.simplify);
	Mesh mesh = MeshFromArrays(v, f);
	Mesh::PieceResult result;
	{
		py::gil_scoped_release release;
		mesh.TrackOrigins();
		mesh.DecimatePiece(params, &result);
		if (result.vertexMaxError.size() != mesh.vertices.size()) {
			// nothing was decimated (no face, or nothing to do): the arguments as they came
			result.vertexMaxError.assign(mesh.vertices.size(), 0.f);
			result.vertexError.assign(mesh.vertices.size(), 0.f);
			for (size_t i = 0; i < mesh.vertices.size(); ++i) {
				const uint32_t origin = mesh.vertexOrigins[i];
				if (origin == math::NO_ID)
					continue;
				result.vertexMaxError[i] = params.simplify.vertexMaxError[origin];
				if (args.vertexError)
					result.vertexError[i] = params.simplify.vertexError[origin];
			}
		}
	}
	const py::ssize_t outVertices = static_cast<py::ssize_t>(mesh.vertices.size());
	py::tuple vf = ArraysFromMesh(mesh);
	py::array outBounds = OwningArray<float, float>(std::move(result.vertexMaxError), {outVertices});
	if (!args.returnInfo)
		return py::make_tuple(vf[0], vf[1], std::move(outBounds));
	py::dict info = MapsFromMesh(mesh);
	info["vertex_max_error"] = std::move(outBounds);
	info["vertex_error"] = OwningArray<float, float>(std::move(result.vertexError), {outVertices});
	info["max_error"] = result.maxError;
	info["holes_closed"] = result.holesClosed;
	info["components_removed"] = result.componentsRemoved;
	return py::make_tuple(vf[0], vf[1], std::move(info));
}

// simplify, decimate_piece and finish_seam for arrays on a GPU: Mesh::DecimatePieceOnGpu.
struct GpuPieceArguments
{
	PieceOptions options;
	const OnGpu& vertices;
	const py::object &faces, &vertexMaxError;
	const py::object &locked, &lockBoundaryMask, &exclude, &only, &keep;
	const py::object &referenceVertices, &referenceFaces, &referenceMaxError;
	bool repair{true};
	const char* lockedName{"locked"};
};

py::dict RunPieceOnGpu(const char* name, const GpuPieceArguments& args)
{
	if (args.options.device != halfmesh::SimplifyDevice::Gpu)
		throw py::value_error("the arrays are on the GPU: pass device='gpu', or numpy arrays");
	const GpuInput vertices(args.vertices.array, "vertices", 3), faces(args.faces, "faces", 3), bounds(args.vertexMaxError, "vertex_max_error", 0);
	if (!faces.Given() || !bounds.Given())
		throw py::value_error("faces and vertex_max_error must be given");
	const size_t numVertices = vertices.Rows();
	if (bounds.Rows() != numVertices)
		throw py::value_error("vertex_max_error must have shape [N] matching the N vertices");
	Mesh::PieceParams params = ParamsOf(std::string(name) + " ", args.options);
	const GpuInput locked(args.locked, args.lockedName, 0), boundaryMask(args.lockBoundaryMask, "lock_boundary_mask", 0), only(args.only, "only", 0), keep(args.keep, "keep", 0);
	// (finish_seam passes one array as both)
	const GpuInput exclude = args.exclude.is(args.locked) ? locked : GpuInput(args.exclude, "exclude", 0);
	params.simplify.vertexMaxError = bounds.Floats<float>();
	params.simplify.locked = locked.Mask(numVertices);
	params.simplify.lockBoundaryMask = boundaryMask.Mask(numVertices);
	params.simplify.repair = args.repair;
	params.holes.exclude = exclude.Mask(numVertices);
	params.holes.only = only.Mask(numVertices);
	params.components.keep = keep.Mask(numVertices);
	const GpuInput refVertices(args.referenceVertices, "reference_vertices", 3), refFaces(args.referenceFaces, "reference_faces", 3), refBounds(args.referenceMaxError, "reference_max_error", 0);
	if (refVertices.Given() != refFaces.Given() || refFaces.Given() != refBounds.Given())
		throw py::value_error("reference_vertices, reference_faces and reference_max_error go together: pass all three or none");
	if (refFaces.Given() && (refFaces.Rows() == 0 || refVertices.Rows() == 0))
		throw py::value_error("a reference needs at least one vertex and one face");
	params.simplify.reference = {refVertices.Floats<Mesh::Vertex>(), refFaces.Indices<Mesh::Face>(), refBounds.Floats<float>()};
	const std::span<const Mesh::Vertex> positions = vertices.Floats<Mesh::Vertex>();
	const std::span<const Mesh::Face> corners = faces.Indices<Mesh::Face>();
	Mesh::GpuPieceResult result;
	{
		py::gil_scoped_release release;
		result = Mesh::DecimatePieceOnGpu(positions, corners, params);
	}
	const int device = vertices.DeviceId();
	const auto outVertices = static_cast<int64_t>(result.numVertices), outFaces = static_cast<int64_t>(result.numFaces);
	constexpr dlpack::Type kFloat32{dlpack::kFloat, 32, 1}, kInt32{dlpack::kInt, 32, 1};
	py::dict out;
	out["vertices"] = GpuOutput(result.vertices, {outVertices, 3}, kFloat32, device);
	out["faces"] = GpuOutput(result.faces, {outFaces, 3}, faces.Type(), device);
	out["vertex_max_error"] = GpuOutput(result.vertexMaxError, {outVertices}, kFloat32, device);
	// (an element without a source is NO_ID, which is -1 here)
	out["vertex_map"] = GpuOutput(result.vertexOrigins, {outVertices}, kInt32, device);
	out["face_map"] = GpuOutput(result.faceOrigins, {outFaces}, kInt32, device);
	out["vertex_error"] = GpuOutput(result.vertexError, {outVertices}, kFloat32, device);
	out["max_error"] = result.maxError;
	out["holes_closed"] = result.holesClosed;
	out["components_removed"] = result.componentsRemoved;
	return out;
}

// What the overloads for numpy return, from that.
py::object Returned(py::dict out, bool returnInfo)
{
	const auto Take = [&out](const char* name) { return py::object(out.attr("pop")(name)); };
	const py::object v = Take("vertices"), f = Take("faces");
	if (returnInfo)
		return py::make_tuple(v, f, std::move(out));
	return py::make_tuple(v, f, Take("vertex_max_error"));
}

} // namespace

PYBIND11_MODULE(_halfmesh, m)
{
	m.doc() = "halfmesh — fast half-edge triangle mesh processing "
	          "(repair / smooth / simplify / holes / remesh / UV atlas)";
	m.def("version", []() { return std::string(halfmesh::Version()); }, "halfmesh library version string");
	m.def("gpu_available", &halfmesh::GpuAvailable, "Whether simplify, decimate_piece and finish_seam can run with device='gpu': this build has the GPU code and the machine an NVIDIA GPU.");

	m.def("repair", [](const VertArray& v, const FaceArray& f, bool weld, float weld_epsilon, bool drop_degenerate, bool drop_duplicate_faces, bool split_non_manifold, bool drop_unreferenced, float displace, bool return_maps) -> py::object {
		CheckArrays(v, f);
		if (!(weld_epsilon >= 0.f) || !std::isfinite(weld_epsilon))
			throw py::value_error("repair weld_epsilon must be finite and >= 0");
		if (!(displace >= 0.f) || !std::isfinite(displace))
			throw py::value_error("repair displace must be finite and >= 0");
		halfmesh::RepairParams params;
		params.weldVertices = weld;
		params.weldEpsilon = weld_epsilon;
		params.dropDegenerateFaces = drop_degenerate;
		params.dropDuplicateFaces = drop_duplicate_faces;
		params.splitNonManifold = split_non_manifold;
		params.dropUnreferencedVertices = drop_unreferenced;
		params.displace = displace;
		const size_t numVertices = static_cast<size_t>(v.shape(0)), numFaces = static_cast<size_t>(f.shape(0));
		// read in place: `v` and `f` hold the arrays (or their converted copies) for the call
		const std::span<const Mesh::Vertex> vertices(reinterpret_cast<const Mesh::Vertex*>(v.data()), numVertices);
		const std::span<const Mesh::Face> faces(reinterpret_cast<const Mesh::Face*>(f.data()), numFaces);
		halfmesh::RepairResult result;
		{
			py::gil_scoped_release release;
			result = halfmesh::RepairArrays(vertices, faces, params);
			if (result.unchanged) {
				// new arrays out, also when the input is its own repair
				result.vertices.assign(vertices.begin(), vertices.end());
				result.faces.assign(faces.begin(), faces.end());
				result.vertexOrigins.resize(numVertices);
				std::iota(result.vertexOrigins.begin(), result.vertexOrigins.end(), 0u);
				result.faceOrigins.resize(numFaces);
				std::iota(result.faceOrigins.begin(), result.faceOrigins.end(), 0u);
			}
		}
		const py::ssize_t outVertices = static_cast<py::ssize_t>(result.vertices.size()), outFaces = static_cast<py::ssize_t>(result.faces.size());
		py::array outV = OwningArray<Mesh::Vertex, float>(std::move(result.vertices), {outVertices, py::ssize_t(3)});
		py::array outF = OwningArray<Mesh::Face, uint32_t>(std::move(result.faces), {outFaces, py::ssize_t(3)});
		if (!return_maps)
			return py::make_tuple(std::move(outV), std::move(outF));
		py::dict maps;
		maps["vertex_map"] = MapArray(result.vertexOrigins);
		maps["face_map"] = MapArray(result.faceOrigins);
		return py::make_tuple(std::move(outV), std::move(outF), std::move(maps)); }, py::arg("vertices"), py::arg("faces"), py::kw_only(), py::arg("weld") = true, py::arg("weld_epsilon") = 0.f, py::arg("drop_degenerate") = true, py::arg("drop_duplicate_faces") = true, py::arg("split_non_manifold") = true, py::arg("drop_unreferenced") = true, py::arg("displace") = 0.f, py::arg("return_maps") = false, "Make a triangle soup manifold without moving a vertex: weld coincident vertices (bit-equal, or within weld_epsilon), drop faces that repeat an index and duplicate faces (the first copy stays), give every fan of a non-manifold vertex its own copy AT THE SAME POSITION, and drop unreferenced vertices. Each step has its switch. Surviving vertices and faces keep their relative order; the copies are appended after all surviving vertices. The result is the same for any thread count.\n\ndisplace > 0 moves every split vertex and its copies by that fraction of the way to the mean of their own neighbors (0.01 is what repair did before 0.5.3); the default 0 moves nothing. Coincident copies are separate vertices: welding the result by position makes it non-manifold again.\n\nfloat32 / uint32 C-contiguous input is read in place, without a copy: do not write to it from another thread during the call. return_maps=True returns (vertices, faces, maps), where maps holds vertex_map and face_map: the input index of each output vertex (for a copy, its source) and face, as int64.");

	m.def("smooth", [](const VertArray& v, const FaceArray& f, int iterations, const std::string& method) {
		if (method != "taubin" && method != "hc")
			throw py::value_error("smooth method must be 'taubin' or 'hc', got '" + method + "'");
		if (iterations <= 0)
			throw py::value_error("smooth iterations must be > 0");
		Mesh mesh = MeshFromArrays(v, f);
		{
			py::gil_scoped_release release;
			if (method == "taubin")
				mesh.SmoothTaubin(iterations);
			else
				mesh.SmoothHCLaplacian(iterations);
		}
		return ArraysFromMesh(mesh); }, py::arg("vertices"), py::arg("faces"), py::arg("iterations"), py::arg("method"), "Smooth vertex positions: 'taubin' (band-pass, ~zero shrink) or 'hc' (anti-shrink Laplacian).");

	GpuOutput::Bind(m);
	// (one place for what the calls share, arrays on the CPU or on a GPU)
	const halfmesh::SimplifyParams defaults;
	constexpr unsigned kMaxHoleEdges = 30;
	m.def("simplify", [](const OnGpu& v, const py::object& f, const py::object& vertexMaxError, const py::object& locked, bool lock_boundary, const py::object& lock_boundary_mask, const std::string& bound, float min_angle, float max_normal_change, float regularize, unsigned threads, const py::object& referenceVertices, const py::object& referenceFaces, const py::object& referenceMaxError, const std::string& on_non_manifold, bool return_info, const std::string& device) -> py::object {
		if (on_non_manifold != "repair" && on_non_manifold != "raise")
			throw py::value_error("on_non_manifold must be 'repair' or 'raise', got '" + on_non_manifold + "'");
		const py::none none;
		py::dict out = RunPieceOnGpu("simplify", {.options = {.bound = bound, .lockBoundary = lock_boundary, .minAngle = min_angle, .maxNormalChange = max_normal_change, .maxStep = 0.f, .wholeFaces = false, .regularize = regularize, .threads = threads, .closeHoles = false, .fill = "refine_fair", .device = ParseDevice(device)}, .vertices = v, .faces = f, .vertexMaxError = vertexMaxError, .locked = locked, .lockBoundaryMask = lock_boundary_mask, .exclude = none, .only = none, .keep = none, .referenceVertices = referenceVertices, .referenceFaces = referenceFaces, .referenceMaxError = referenceMaxError, .repair = on_non_manifold == "repair"});
		out.attr("pop")("holes_closed");
		out.attr("pop")("components_removed");
		return Returned(std::move(out), return_info); }, py::arg("vertices"), py::arg("faces"), py::kw_only(), py::arg("vertex_max_error"), py::arg("locked") = py::none(), py::arg("lock_boundary") = false, py::arg("lock_boundary_mask") = py::none(), py::arg("bound") = "quadric", py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("on_non_manifold") = "repair", py::arg("return_info") = false, py::arg("device") = "cpu", "The same for arrays that are on a GPU, with bound='distance' and device='gpu': neither they nor the result pass through the host. Every array is then there, on one GPU, as any object with __dlpack__ (torch, cupy): float32, faces int32 or uint32, masks boolean. The arrays returned are GpuArray objects, for torch.from_dlpack; vertex_map and face_map are int32.");
	m.def("simplify", [](const VertArray& v, const FaceArray& f, float target, float aggressiveness, std::optional<BoundArray> vertexMaxError, const py::object& locked, bool lock_boundary, const py::object& lock_boundary_mask, const std::string& bound, std::optional<BoundArray> vertexError, float min_angle, float max_normal_change, float max_step, bool whole_faces, float regularize, unsigned threads, std::optional<VertArray> referenceVertices, std::optional<FaceArray> referenceFaces, std::optional<BoundArray> referenceMaxError, const std::string& on_non_manifold, bool return_info, const std::string& device) -> py::object {
		if (!(target > 0.f) || !std::isfinite(target))
			throw py::value_error("simplify target must be finite and > 0 (fraction in (0,1) or absolute count > 1)");
		if (!(aggressiveness >= 0.f) || !std::isfinite(aggressiveness))
			throw py::value_error("simplify aggressiveness must be finite and >= 0 (0 = exact mode)");
		if (on_non_manifold != "repair" && on_non_manifold != "raise")
			throw py::value_error("on_non_manifold must be 'repair' or 'raise', got '" + on_non_manifold + "'");
		const std::vector<uint8_t> lockedMask = MaskPerVertex(locked, Rows(v), "locked");
		const std::vector<uint8_t> boundaryMask = MaskPerVertex(lock_boundary_mask, Rows(v), "lock_boundary_mask");
		const bool constrained = vertexMaxError || !lockedMask.empty() || lock_boundary || !boundaryMask.empty();
		if (constrained && aggressiveness > 0.f)
			throw py::value_error("vertex_max_error and the locks are exact-mode only: leave aggressiveness at 0");
		if (!(min_angle >= 0.f) || !(min_angle < 60.f) || !(max_normal_change >= 0.f) || !(max_normal_change <= 180.f))
			throw py::value_error("simplify min_angle must lie in [0, 60) and max_normal_change in [0, 180] degrees (0 disables)");
		if (!(regularize >= 0.f) || !std::isfinite(regularize))
			throw py::value_error("simplify regularize must be finite and >= 0 (0 disables)");
		if (vertexMaxError && (vertexMaxError->ndim() != 1 || vertexMaxError->shape(0) != v.shape(0)))
			throw py::value_error("vertex_max_error must have shape [N] matching the N vertices");
		if (bound != "quadric" && bound != "distance")
			throw py::value_error("bound must be 'quadric' or 'distance', got '" + bound + "'");
		if ((bound == "distance" || vertexError) && !vertexMaxError)
			throw py::value_error("bound='distance' and vertex_error need vertex_max_error");
		CheckMaxStep(max_step, bound);
		CheckWholeFaces(whole_faces, bound);
		CheckSpentError(vertexError, v.shape(0), bound);
		if (!vertexMaxError && (referenceVertices || referenceFaces || referenceMaxError))
			throw py::value_error("a reference is measured against, which is bound='distance' (with vertex_max_error)");
		const halfmesh::SimplifyDevice runsOn = ParseDevice(device);
		if (runsOn == halfmesh::SimplifyDevice::Gpu && !vertexMaxError)
			throw py::value_error("device='gpu' runs bound='distance', which needs vertex_max_error");
		if (!constrained) {
			// the unbounded modes read none of these
			const halfmesh::SimplifyParams defaults;
			if (min_angle != defaults.minAngle || max_normal_change != defaults.maxNormalChange || max_step != defaults.maxStep || regularize != defaults.regularize || threads != 0)
				throw py::value_error("simplify min_angle, max_normal_change, max_step, regularize and threads apply only to a call with vertex_max_error or a lock: leave them at their defaults");
			// the unbounded modes run on a Mesh copy
			Mesh mesh = MeshFromArrays(v, f);
			if (return_info)
				mesh.TrackOrigins();
			ApplyNonManifoldPolicy(mesh, on_non_manifold);
			if (!mesh.faces.empty()) {
				py::gil_scoped_release release;
				mesh.Simplify(target, /*minEdgeLength=*/0.f, aggressiveness);
			}
			py::tuple vf = ArraysFromMesh(mesh);
			if (return_info)
				return py::make_tuple(vf[0], vf[1], MapsFromMesh(mesh));
			return vf;
		}
		CheckArrays(v, f);
		const size_t numVertices = static_cast<size_t>(v.shape(0)), numFaces = static_cast<size_t>(f.shape(0));
		// read in place: the arguments hold the arrays (or their converted copies) for the call
		const std::span<const Mesh::Vertex> vertices(reinterpret_cast<const Mesh::Vertex*>(v.data()), numVertices);
		const std::span<const Mesh::Face> faces(reinterpret_cast<const Mesh::Face*>(f.data()), numFaces);
		halfmesh::SimplifyParams params;
		params.target = target;
		if (vertexMaxError)
			params.vertexMaxError = std::span<const float>(vertexMaxError->data(), numVertices);
		params.locked = lockedMask;
		params.lockBoundary = lock_boundary;
		params.lockBoundaryMask = boundaryMask;
		params.bound = bound == "distance" ? halfmesh::ErrorBound::Distance : halfmesh::ErrorBound::Quadric;
		if (vertexError)
			params.vertexError = std::span<const float>(vertexError->data(), numVertices);
		params.maxNormalChange = max_normal_change;
		params.minAngle = min_angle;
		params.maxStep = max_step;
		params.wholeFaces = whole_faces;
		params.regularize = regularize;
		params.repair = on_non_manifold == "repair";
		params.threads = threads;
		params.device = runsOn;
		SetReference(params, {referenceVertices, referenceFaces, referenceMaxError}, bound == "distance");
		CheckConflict(params);
		halfmesh::SimplifyArraysResult result;
		{
			py::gil_scoped_release release;
			if (numFaces > 0)
				result = halfmesh::SimplifyArrays(vertices, faces, params);
			else
				result.unchanged = true;
			if (result.unchanged) {
				// new arrays out, also when there was nothing to do
				result.vertices.assign(vertices.begin(), vertices.end());
				result.faces.assign(faces.begin(), faces.end());
				result.vertexOrigins.resize(numVertices);
				std::iota(result.vertexOrigins.begin(), result.vertexOrigins.end(), 0u);
				result.faceOrigins.resize(numFaces);
				std::iota(result.faceOrigins.begin(), result.faceOrigins.end(), 0u);
				result.vertexMaxError.assign(params.vertexMaxError.begin(), params.vertexMaxError.end());
				if (vertexError)
					result.vertexError.assign(params.vertexError.begin(), params.vertexError.end());
				else
					result.vertexError.assign(vertexMaxError ? numVertices : size_t(0), 0.f);
			}
		}
		if (result.refused)
			throw py::value_error("input is not manifold as indexed (a non-manifold edge or vertex, a duplicate or degenerate face, or an unreferenced vertex); call repair() first, or pass on_non_manifold='repair'");
		const py::ssize_t outVertices = static_cast<py::ssize_t>(result.vertices.size()), outFaces = static_cast<py::ssize_t>(result.faces.size());
		py::array outV = OwningArray<Mesh::Vertex, float>(std::move(result.vertices), {outVertices, py::ssize_t(3)});
		py::array outF = OwningArray<Mesh::Face, uint32_t>(std::move(result.faces), {outFaces, py::ssize_t(3)});
		py::object outBounds = py::none();
		if (vertexMaxError)
			outBounds = OwningArray<float, float>(std::move(result.vertexMaxError), {outVertices});
		if (return_info) {
			py::dict info;
			info["vertex_map"] = MapArray(result.vertexOrigins);
			info["face_map"] = MapArray(result.faceOrigins);
			if (vertexMaxError) {
				info["vertex_max_error"] = outBounds;
				info["vertex_error"] = OwningArray<float, float>(std::move(result.vertexError), {outVertices});
				info["max_error"] = result.maxError;
			}
			return py::make_tuple(std::move(outV), std::move(outF), std::move(info));
		}
		if (vertexMaxError)
			return py::make_tuple(std::move(outV), std::move(outF), std::move(outBounds));
		return py::make_tuple(std::move(outV), std::move(outF)); }, py::arg("vertices"), py::arg("faces"), py::arg("target") = 1.f, py::arg("aggressiveness") = 0.f, py::arg("vertex_max_error") = py::none(), py::kw_only(), py::arg("locked") = py::none(), py::arg("lock_boundary") = false, py::arg("lock_boundary_mask") = py::none(), py::arg("bound") = "quadric", py::arg("vertex_error") = py::none(), py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("max_step") = 0.f, py::arg("whole_faces") = false, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("on_non_manifold") = "repair", py::arg("return_info") = false, py::arg("device") = "cpu", "QEM edge-collapse decimation. target in (0,1) = keep-fraction, > 1 = absolute face count, 1 = no face target.\n\nvertex_max_error: optional [N] float32 per-vertex bound on the error, a SQUARED distance (exact mode only, so leave aggressiveness at 0); zero or less LOCKS its vertex. With target == 1 the bound alone stops the decimation (it is no longer the identity call); with a face target, whichever comes first. Passing it returns a 3-tuple (vertices, faces, vertex_max_error) whose third entry holds each surviving vertex's bound.\n\nbound says what the bound is tested against. 'quadric' (default, fast): an edge collapses only while the mean squared distance of its new point to the planes of its merged quadric stays within the smaller bound of its endpoints; this follows the surface closely but is not a distance, and a thin fold can vanish within it. 'distance': the input and the output stay within the bound of each other: every input vertex and every input edge, along its whole length, is measured against the faces that replace it, and every new edge, along its whole length, against the input. It keeps more faces and takes several times longer.\n\nmax_step (bound='quadric' only; 0 = no limit): the furthest one collapse may move the surface, in tolerances (the square root of the smaller bound of its two vertices). It trims the largest errors, at the price of some faces and time, and does not bound them. At about max_step=1 bound='distance' keeps fewer faces and is a limit; max_step is for a mesh where that takes too long.\n\nwhole_faces (bound='distance' only): every new face is held within the bound of the input all over, not along its edges alone; on a body a few tolerances thick a face can otherwise cut through the inside. It takes longer and keeps a few more faces.\n\nvertex_error (bound='quadric' only): optional [N] float32, the error an earlier pass already spent at each vertex (a squared distance: the vertex_error that pass returned in its info). The pass then has only what is left of each bound.\n\nreference_vertices ([R,3] float32), reference_faces ([K,3] uint32) and reference_max_error ([R] float32, squared distances, finite and at least one of them positive; one that is not positive takes the smallest next to it), all three or none, with bound='distance' only: the surface the distances are measured against in place of the input. For a later pass over a mesh an earlier pass decimated: with the first input as the reference, both passes together stay within the bound. The reference may be larger than the mesh and need not be manifold; it is read in place. A place is held to the smaller of the two bounds there, that of the reference and vertex_max_error, which still locks where it is not positive. A part of the mesh further from the reference than that stays as it is. On the CPU a locked vertex on an open edge is then taken for the outline of a piece cut from a larger mesh: no vertex merges onto it. The errors returned are those of the whole output against the reference, also where nothing was removed, but for the parts out of its reach.\n\nWith a bound or a lock the collapses are guarded: min_angle rejects a collapse whose smallest new angle is below it (degrees) and below the smallest angle of the faces it replaces; max_normal_change rejects one that turns a surviving face by more than it (degrees); 0 disables either. regularize weighs a term that keeps a merged vertex near its edge where the planes leave it free (flat ground); 0 disables. A vertex on an open edge never moves and leaves only along the boundary, while the vertices its new edge replaces stay within their bound of it.\n\nlocked: optional [N] boolean mask of vertices that must stay. A locked vertex is in the output at its exact position, and an edge between two locked vertices is never removed. lock_boundary=True locks every vertex on an open edge; lock_boundary_mask ([N] boolean) locks only the open-edge vertices it selects (a cut shared with another piece, not the scene's own boundaries). Locks alone leave the target as the stopping rule.\n\nNon-manifold input is manifoldized in place first (no vertex moves; a copy of a split vertex takes its source's bound, error, lock and mask); on_non_manifold='raise' refuses it instead. A call with a bound or a lock reads float32 / uint32 C-contiguous input in place, without a copy (do not write to it from another thread during the call), and returns arrays that own the result. With a bound and no face target a large mesh is cut into spatial parts that are decimated in parallel and then finished across their borders; threads (0 = all) changes the time, never the result.\n\ndevice='gpu' runs the whole decimation on an NVIDIA GPU (gpu_available() says whether this build and machine can), with bound='distance' and without a face target or whole_faces; anything else raises ValueError. It is several times faster on a large mesh and within the same bound, but collapses in another order, so the faces differ from those of device='cpu'. RuntimeError when the GPU fails or has no memory left.\n\nreturn_info=True returns (vertices, faces, info): info holds vertex_map and face_map (the input index of each output vertex and face as int64; -1 for a vertex the decimation placed at a new position) and, when a bound was passed, vertex_max_error, vertex_error and max_error. vertex_error is a squared distance per output vertex. bound='quadric': the error spent there, to pass to a later pass. bound='distance': the largest distance on the faces around it, measured or bounded from above; it is no input to a later pass, and it may exceed the vertex_max_error of its vertex, since those faces reach places with a larger bound. max_error (bound='distance'; 0 otherwise) is the largest ratio of a distance, measured or bounded from above, to the tolerance at its place, never above 1 (1.0003 with device='gpu' and a reference, see docs/PYTHON.md).");

	m.def("close_holes", [](const VertArray& v, const FaceArray& f, std::optional<unsigned> max_hole_edges, std::optional<float> max_perimeter, std::optional<float> max_diameter, const py::object& exclude, const py::object& only, const std::string& fill, const std::string& on_non_manifold, bool return_info, bool return_maps) -> py::tuple {
		using Params = Mesh::CloseHolesParams;
		Params params;
		if (fill == "triangulate")
			params.fill = Params::Fill::Triangulate;
		else if (fill == "refine")
			params.fill = Params::Fill::Refine;
		else if (fill != "refine_fair")
			throw py::value_error("fill must be 'triangulate', 'refine' or 'refine_fair', got '" + fill + "'");
		const auto Limit = [](const std::optional<float>& limit, const char* name) {
			if (!limit)
				return 0.f;
			if (!(*limit > 0.f) || !std::isfinite(*limit))
				throw py::value_error(std::string(name) + " must be finite and > 0, or None for no limit");
			return *limit;
		};
		params.maxPerimeter = Limit(max_perimeter, "max_perimeter");
		params.maxDiameter = Limit(max_diameter, "max_diameter");
		if (return_info && return_maps)
			throw py::value_error("pass return_info or return_maps, not both: info holds the maps");
		const std::vector<uint8_t> excludeMask = MaskPerVertex(exclude, Rows(v), "exclude");
		const std::vector<uint8_t> onlyMask = MaskPerVertex(only, Rows(v), "only");
		params.exclude = excludeMask;
		params.only = onlyMask;
		params.maxHoleEdges = max_hole_edges.value_or(0u);
		// 0 edges closes nothing, as it always did; None is no edge limit
		const bool none = max_hole_edges && *max_hole_edges == 0;
		Mesh mesh = MeshFromArrays(v, f);
		Mesh::CloseHolesResult result;
		const auto op = [&](Mesh& self) -> unsigned { return none ? self.CloseHoles(0u) : self.CloseHoles(params, &result); };
		if (!return_info)
			return ArraysWithCount(mesh, op, return_maps, on_non_manifold);
		const py::tuple out = ArraysWithCount(mesh, op, true, on_non_manifold);
		py::dict info = out[3].cast<py::dict>();
		const auto Flatten = [&info](const std::vector<std::vector<uint32_t>>& lists, const char* values, const char* offsets) {
			py::array_t<int64_t> bounds(static_cast<py::ssize_t>(lists.size() + 1));
			int64_t* bound = bounds.mutable_data();
			bound[0] = 0;
			for (size_t i = 0; i < lists.size(); ++i)
				bound[i + 1] = bound[i] + static_cast<int64_t>(lists[i].size());
			py::array_t<int64_t> flat(bound[lists.size()]);
			int64_t* value = flat.mutable_data();
			for (const std::vector<uint32_t>& list : lists)
				value = std::copy(list.begin(), list.end(), value);
			info[values] = std::move(flat);
			info[offsets] = std::move(bounds);
		};
		Flatten(result.faces, "fill_faces", "fill_offsets");
		Flatten(result.rims, "rim_vertices", "rim_offsets");
		return py::make_tuple(out[0], out[1], std::move(info)); }, py::arg("vertices"), py::arg("faces"), py::arg("max_hole_edges") = kMaxHoleEdges, py::kw_only(), py::arg("max_perimeter") = py::none(), py::arg("max_diameter") = py::none(), py::arg("exclude") = py::none(), py::arg("only") = py::none(), py::arg("fill") = "refine_fair", py::arg("on_non_manifold") = "repair", py::arg("return_info") = false, py::arg("return_maps") = false, "Liepa hole filling of every hole within the limits; a loop that outlines its own connected component (an isolated triangle, a flat fragment) stays open. No existing vertex moves. Returns (vertices, faces, closed).\n\nA hole stays open when any limit that is set is exceeded: max_hole_edges boundary edges (None = no edge limit, 0 closes nothing), max_perimeter (rim length) or max_diameter (diagonal of the rim's bounding box), both in world units, None = no limit. exclude ([N] boolean): a loop with any rim vertex set stays open. only ([N] boolean): a loop is closed only if every rim vertex is set. fill: 'triangulate' adds no vertex, 'refine' remeshes the patch to the surrounding density, 'refine_fair' also fairs it.\n\nreturn_info=True returns (vertices, faces, info): info holds vertex_map and face_map (as return_maps) and, per closed hole i, its added faces fill_faces[fill_offsets[i]:fill_offsets[i+1]] and its rim rim_vertices[rim_offsets[i]:rim_offsets[i+1]], all int64 indices into the returned arrays. return_maps=True instead appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("decimate_piece", [](const OnGpu& v, const py::object& f, const py::object& vertexMaxError, const py::object& locked, bool lock_boundary, const py::object& lock_boundary_mask, const std::string& bound, float min_angle, float max_normal_change, float regularize, unsigned threads, bool close_holes, std::optional<unsigned> max_hole_edges, std::optional<float> max_perimeter, std::optional<float> max_diameter, const py::object& exclude, const py::object& only, const std::string& fill, unsigned min_component_faces, std::optional<float> min_component_area, const py::object& keep, const py::object& referenceVertices, const py::object& referenceFaces, const py::object& referenceMaxError, bool return_info, const std::string& device) -> py::object { return Returned(RunPieceOnGpu("decimate_piece", {.options = {.bound = bound, .lockBoundary = lock_boundary, .minAngle = min_angle, .maxNormalChange = max_normal_change, .maxStep = 0.f, .wholeFaces = false, .regularize = regularize, .threads = threads, .closeHoles = close_holes, .maxHoleEdges = max_hole_edges, .maxPerimeter = max_perimeter, .maxDiameter = max_diameter, .fill = fill, .minComponentFaces = min_component_faces, .minComponentArea = min_component_area, .device = ParseDevice(device)}, .vertices = v, .faces = f, .vertexMaxError = vertexMaxError, .locked = locked, .lockBoundaryMask = lock_boundary_mask, .exclude = exclude, .only = only, .keep = keep, .referenceVertices = referenceVertices, .referenceFaces = referenceFaces, .referenceMaxError = referenceMaxError}), return_info); }, py::arg("vertices"), py::arg("faces"), py::arg("vertex_max_error"), py::kw_only(), py::arg("locked") = py::none(), py::arg("lock_boundary") = false, py::arg("lock_boundary_mask") = py::none(), py::arg("bound") = "quadric", py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("close_holes") = true, py::arg("max_hole_edges") = kMaxHoleEdges, py::arg("max_perimeter") = py::none(), py::arg("max_diameter") = py::none(), py::arg("exclude") = py::none(), py::arg("only") = py::none(), py::arg("fill") = "refine_fair", py::arg("min_component_faces") = 0u, py::arg("min_component_area") = py::none(), py::arg("keep") = py::none(), py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("return_info") = false, py::arg("device") = "cpu", "The same for arrays that are on a GPU, with bound='distance' and device='gpu', as in simplify. Only the faces around the holes to close pass through the host.");
	m.def("decimate_piece", [](const VertArray& v, const FaceArray& f, const BoundArray& vertexMaxError, const py::object& locked, bool lock_boundary, const py::object& lock_boundary_mask, const std::string& bound, std::optional<BoundArray> vertexError, float min_angle, float max_normal_change, float max_step, bool whole_faces, float regularize, unsigned threads, bool close_holes, std::optional<unsigned> max_hole_edges, std::optional<float> max_perimeter, std::optional<float> max_diameter, const py::object& exclude, const py::object& only, const std::string& fill, unsigned min_component_faces, std::optional<float> min_component_area, const py::object& keep, std::optional<VertArray> referenceVertices, std::optional<FaceArray> referenceFaces, std::optional<BoundArray> referenceMaxError, bool return_info, const std::string& device) -> py::object { return RunPiece("decimate_piece", v, f, vertexMaxError, {.options = {.bound = bound, .lockBoundary = lock_boundary, .minAngle = min_angle, .maxNormalChange = max_normal_change, .maxStep = max_step, .wholeFaces = whole_faces, .regularize = regularize, .threads = threads, .closeHoles = close_holes, .maxHoleEdges = max_hole_edges, .maxPerimeter = max_perimeter, .maxDiameter = max_diameter, .fill = fill, .minComponentFaces = min_component_faces, .minComponentArea = min_component_area, .device = ParseDevice(device)}, .locked = locked, .lockBoundaryMask = lock_boundary_mask, .vertexError = vertexError, .exclude = MaskPerVertex(exclude, Rows(v), "exclude"), .only = MaskPerVertex(only, Rows(v), "only"), .keep = keep, .reference = {referenceVertices, referenceFaces, referenceMaxError}, .returnInfo = return_info}); }, py::arg("vertices"), py::arg("faces"), py::arg("vertex_max_error"), py::kw_only(), py::arg("locked") = py::none(), py::arg("lock_boundary") = false, py::arg("lock_boundary_mask") = py::none(), py::arg("bound") = "quadric", py::arg("vertex_error") = py::none(), py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("max_step") = 0.f, py::arg("whole_faces") = false, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("close_holes") = true, py::arg("max_hole_edges") = kMaxHoleEdges, py::arg("max_perimeter") = py::none(), py::arg("max_diameter") = py::none(), py::arg("exclude") = py::none(), py::arg("only") = py::none(), py::arg("fill") = "refine_fair", py::arg("min_component_faces") = 0u, py::arg("min_component_area") = py::none(), py::arg("keep") = py::none(), py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("return_info") = false, py::arg("device") = "cpu", "The post-process of one piece of a larger mesh (a tile) in one call: repair, close_holes, remove_small_components and the bounded simplify, in that order, with one connectivity build for the two middle stages. Returns (vertices, faces, vertex_max_error) like the bounded simplify.\n\nEvery per-vertex argument ([N], indexed by the input vertices) follows its vertices through the stages: vertex_max_error, vertex_error, locked and lock_boundary_mask as in simplify; exclude and only select the holes as in close_holes; keep holds a component as in remove_small_components. A vertex a hole fill adds takes the smallest positive bound of its hole's rim (locked when the rim has none) and no mask. The repair does not weld: coincident vertices stay separate, each with its own entries (weld a soup with repair() first). Holes: close_holes=False skips the stage; max_hole_edges (None = no edge limit, 0 closes nothing), max_perimeter, max_diameter and fill as in close_holes. Components: a component below every limit that is set (min_component_faces, min_component_area; 0 / None = not set) is removed; with none set the stage is skipped. bound, min_angle, max_normal_change, max_step, whole_faces, regularize and the reference arrays as in simplify (the fill of a hole closed here joins the reference); threads (0 = all) bounds the repair, the hole filling and the decimation. device='gpu' runs every stage on a GPU; only the faces around the holes to close come to the CPU.\n\nreturn_info=True returns (vertices, faces, info): info holds vertex_map and face_map (the input index of each output vertex and face as int64, -1 for an element a fill or the decimation created), vertex_max_error, vertex_error, max_error, holes_closed and components_removed.");

	m.def("finish_seam", [](const OnGpu& v, const py::object& f, const py::object& vertexMaxError, const py::object& held, const std::string& bound, std::optional<unsigned> max_hole_edges, std::optional<float> max_perimeter, std::optional<float> max_diameter, const std::string& fill, float min_angle, float max_normal_change, float regularize, unsigned threads, const py::object& referenceVertices, const py::object& referenceFaces, const py::object& referenceMaxError, bool return_info, const std::string& device) -> py::object {
		const py::none none;
		return Returned(RunPieceOnGpu("finish_seam", {.options = {.bound = bound, .minAngle = min_angle, .maxNormalChange = max_normal_change, .maxStep = 0.f, .wholeFaces = false, .regularize = regularize, .threads = threads, .maxHoleEdges = max_hole_edges, .maxPerimeter = max_perimeter, .maxDiameter = max_diameter, .fill = fill, .device = ParseDevice(device)}, .vertices = v, .faces = f, .vertexMaxError = vertexMaxError, .locked = held, .lockBoundaryMask = none, .exclude = held, .only = none, .keep = none, .referenceVertices = referenceVertices, .referenceFaces = referenceFaces, .referenceMaxError = referenceMaxError, .lockedName = "held"}), return_info); }, py::arg("vertices"), py::arg("faces"), py::arg("vertex_max_error"), py::kw_only(), py::arg("held") = py::none(), py::arg("bound") = "quadric", py::arg("max_hole_edges") = kMaxHoleEdges, py::arg("max_perimeter") = py::none(), py::arg("max_diameter") = py::none(), py::arg("fill") = "refine_fair", py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("return_info") = false, py::arg("device") = "cpu", "The same for arrays that are on a GPU, as in decimate_piece.");
	m.def("finish_seam", [](const VertArray& v, const FaceArray& f, const BoundArray& vertexMaxError, std::optional<BoundArray> vertexError, const py::object& held, const std::string& bound, std::optional<unsigned> max_hole_edges, std::optional<float> max_perimeter, std::optional<float> max_diameter, const std::string& fill, float min_angle, float max_normal_change, float max_step, bool whole_faces, float regularize, unsigned threads, std::optional<VertArray> referenceVertices, std::optional<FaceArray> referenceFaces, std::optional<BoundArray> referenceMaxError, bool return_info, const std::string& device) -> py::object {
		// the held vertices stay, and so does a hole with one on its rim
		std::vector<uint8_t> heldMask = MaskPerVertex(held, Rows(v), "held");
		return RunPiece("finish_seam", v, f, vertexMaxError, {.options = {.bound = bound, .minAngle = min_angle, .maxNormalChange = max_normal_change, .maxStep = max_step, .wholeFaces = whole_faces, .regularize = regularize, .threads = threads, .maxHoleEdges = max_hole_edges, .maxPerimeter = max_perimeter, .maxDiameter = max_diameter, .fill = fill, .device = ParseDevice(device)}, .locked = held, .lockBoundaryMask = py::none(), .vertexError = vertexError, .exclude = std::move(heldMask), .keep = py::none(), .reference = {referenceVertices, referenceFaces, referenceMaxError}, .returnInfo = return_info}); }, py::arg("vertices"), py::arg("faces"), py::arg("vertex_max_error"), py::kw_only(), py::arg("vertex_error") = py::none(), py::arg("held") = py::none(), py::arg("bound") = "quadric", py::arg("max_hole_edges") = kMaxHoleEdges, py::arg("max_perimeter") = py::none(), py::arg("max_diameter") = py::none(), py::arg("fill") = "refine_fair", py::arg("min_angle") = defaults.minAngle, py::arg("max_normal_change") = defaults.maxNormalChange, py::arg("max_step") = 0.f, py::arg("whole_faces") = false, py::arg("regularize") = defaults.regularize, py::arg("threads") = 0u, py::arg("reference_vertices") = py::none(), py::arg("reference_faces") = py::none(), py::arg("reference_max_error") = py::none(), py::arg("return_info") = false, py::arg("device") = "cpu", "Finish the seam of pieces that were decimated with their shared cut locked: pass the strip of faces around the cut, welded along it, and the cut is decimated too. held ([N] boolean) marks the vertices the rest of the mesh hangs on (the strip's outline away from the cut): they stay where they are, and a hole is closed only if no rim vertex is held. vertex_max_error is the bound of each strip vertex. With bound='distance' pass the pieces' input around the cut as reference_vertices, reference_faces and reference_max_error (as in simplify), reaching past the strip by a few of its faces: the strip is measured against it, and the fill of a hole closed here joins it. With bound='quadric' pass as vertex_error what the pieces' own passes spent (the vertex_error their simplify returned). It never needs more than the strip: with return_info=True the vertex_map and face_map say which strip vertices and faces survived, to splice the result back. Hole limits and fill as in close_holes; bound, min_angle, max_normal_change, max_step, whole_faces and regularize as in simplify, threads and device as in decimate_piece. The strip is not welded here. Returns (vertices, faces, vertex_max_error), or (vertices, faces, info) as decimate_piece.");

	m.def("subdivide_faces", [](const VertArray& v, const FaceArray& f, const py::array& selected, bool return_maps) {
		Mesh mesh = MeshFromArrays(v, f);
		// boolean only: forcecasting would read any nonzero number as a selection
		if (selected.dtype().kind() != 'b')
			throw py::value_error("selected must be a 1-D boolean array with one entry per face");
		const py::array_t<bool, py::array::c_style | py::array::forcecast> flags(selected);
		if (flags.ndim() != 1 || static_cast<size_t>(flags.shape(0)) != mesh.faces.size())
			throw py::value_error("selected must be a 1-D boolean array with one entry per face");
		std::vector<bool> mask(mesh.faces.size());
		for (size_t i = 0; i < mask.size(); ++i)
			mask[i] = flags.data()[i];
		RequireIndexStableBuild(mesh, "selected", "faces");
		return ArraysWithCount(mesh, [&mask](Mesh& self) { return self.SubdivideFaces(mask); }, return_maps); }, py::arg("vertices"), py::arg("faces"), py::arg("selected"), py::kw_only(), py::arg("return_maps") = false, "Split every selected face 1-to-4 at its edge midpoints and every neighbour sharing a split edge into 2 or 3 (red-green closure), so the mesh stays conforming. Returns (vertices, faces, added vertices).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for a vertex the call created; the pieces of a split face carry that face's index.");

	m.def("sample_points", [](const VertArray& v, const FaceArray& f, double density, uint32_t seed) {
		if (!(density >= 0) || !std::isfinite(density))
			throw py::value_error("density must be finite and >= 0");
		const Mesh mesh = MeshFromArrays(v, f);
		std::vector<Mesh::Vertex> points;
		{
			py::gil_scoped_release release;
			mesh.SamplePoints(density, seed, points);
		}
		py::array_t<float> out({static_cast<py::ssize_t>(points.size()), py::ssize_t(3)});
		if (!points.empty())
			std::memcpy(out.mutable_data(), points.data(), sizeof(Mesh::Vertex) * points.size());
		return out; }, py::arg("vertices"), py::arg("faces"), py::arg("density"), py::arg("seed") = 0u, "Area-uniform random points on the surface (Turk): each face gets floor(area*density) points plus one more with the probability of the fraction left. Deterministic for a given seed. Returns [N,3] float32 points.");

	m.def("is_watertight", [](const VertArray& v, const FaceArray& f) {
		const Mesh mesh = MeshFromArrays(v, f);
		py::gil_scoped_release release;
		return mesh.IsWatertight(); }, py::arg("vertices"), py::arg("faces"), "True if every edge is shared by exactly two faces traversing it in opposite directions: closed, edge-manifold and consistently oriented, so the surface bounds a volume. Two shells touching at a vertex qualify; unreferenced vertices are ignored; an empty mesh is not watertight.");

	m.def("compute_volume", [](const VertArray& v, const FaceArray& f, std::optional<py::array_t<double, py::array::c_style | py::array::forcecast>> plane) -> py::object {
		const Mesh mesh = MeshFromArrays(v, f);
		if (!plane) {
			double volume;
			{
				py::gil_scoped_release release;
				volume = mesh.ComputeVolume();
			}
			return py::float_(volume);
		}
		if (plane->ndim() != 1 || plane->shape(0) != 4)
			throw py::value_error("plane must be (a, b, c, d) with a*x + b*y + c*z + d = 0");
		const double* abcd = plane->data();
		const Eigen::Vector3d normal(abcd[0], abcd[1], abcd[2]);
		const double norm = normal.norm();
		if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(abcd[3]))
			throw py::value_error("plane needs a finite, non-zero normal (a, b, c) and a finite d");
		Mesh::PlaneVolume volume;
		{
			py::gil_scoped_release release;
			volume = mesh.ComputeVolume(Mesh::Plane(normal / norm, abcd[3] / norm));
		}
		return py::make_tuple(volume.above, volume.below); }, py::arg("vertices"), py::arg("faces"), py::arg("plane") = py::none(), "Volume by the divergence theorem, in double, exact for a watertight surface (positive when the faces wind counter-clockwise seen from outside), referenced to the bounding-box center so coordinates far from the origin lose no digits. Returns a float.\n\nplane: optional (a, b, c, d), a*x + b*y + c*z + d = 0 (normalized here). Every face then contributes the prism between it and its projection onto the plane, split where it crosses it; returns (above, below), the parts on the side the normal points to and on the other. For a watertight surface above + below is the enclosed volume; for an open one whose boundary lies on the plane (a stockpile on its ground) it is the volume it closes against the plane, above being the fill and -below the cut.");

	m.def("sub_mesh", [](const VertArray& v, const FaceArray& f, const py::array& face_indices) {
		const Int64Array indices = IntegerArray(face_indices, 1, "face_indices must be a 1-D integer array (for a boolean mask pass np.flatnonzero(mask))");
		const Mesh mesh = MeshFromArrays(v, f);
		const auto numFaces = static_cast<int64_t>(mesh.faces.size());
		std::vector<Mesh::FIndex> selection;
		selection.reserve(static_cast<size_t>(indices.shape(0)));
		for (const int64_t idx : std::span(indices.data(), static_cast<size_t>(indices.shape(0)))) {
			if (idx < 0 || idx >= numFaces)
				throw py::value_error("face index " + std::to_string(idx) + " is out of range for " + std::to_string(numFaces) + " faces");
			selection.push_back(static_cast<Mesh::FIndex>(idx));
		}
		Mesh sub;
		std::vector<Mesh::VIndex> vertexMap;
		{
			py::gil_scoped_release release;
			sub = mesh.SubMesh(selection, &vertexMap);
		}
		py::tuple vf = ArraysFromMesh(sub);
		py::array_t<uint32_t> map(static_cast<py::ssize_t>(vertexMap.size()));
		if (!vertexMap.empty())
			std::memcpy(map.mutable_data(), vertexMap.data(), sizeof(uint32_t) * vertexMap.size());
		return py::make_tuple(vf[0], vf[1], std::move(map)); }, py::arg("vertices"), py::arg("faces"), py::arg("face_indices"), "Copy the given faces, in that order, and the vertices they reference, in order of first reference. Returns (vertices, faces, vertex_map), vertex_map holding the source index of each new vertex.");

	m.def("remove_vertices_and_fill", [](const VertArray& v, const FaceArray& f, const py::array& vertex_indices, bool return_maps) {
		const Int64Array indices = IntegerArray(vertex_indices, 1, "vertex_indices must be a 1-D integer array (for a boolean mask pass np.flatnonzero(mask))");
		Mesh mesh = MeshFromArrays(v, f);
		const auto numVertices = static_cast<int64_t>(mesh.vertices.size());
		std::vector<Mesh::VIndex> removes;
		removes.reserve(static_cast<size_t>(indices.shape(0)));
		for (const int64_t idx : std::span(indices.data(), static_cast<size_t>(indices.shape(0)))) {
			// the C++ call drops an out-of-range index silently; a Python caller hears of it
			if (idx < 0 || idx >= numVertices)
				throw py::value_error("vertex index " + std::to_string(idx) + " is out of range for " + std::to_string(numVertices) + " vertices");
			removes.push_back(static_cast<Mesh::VIndex>(idx));
		}
		RequireIndexStableBuild(mesh, "vertex_indices");
		return ArraysWithCount(mesh, [&removes](Mesh& self) { return self.RemoveVerticesAndFill(std::move(removes)); }, return_maps); }, py::arg("vertices"), py::arg("faces"), py::arg("vertex_indices"), py::kw_only(), py::arg("return_maps") = false, "Remove the given vertices with their incident faces, then close only the holes that removal created (Liepa triangulation, no refinement, so the vertex count always shrinks). Pre-existing holes stay open, as does a removed region reaching an existing boundary or a created loop that outlines its own connected component. Returns (vertices, faces, filled).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for a vertex the call created; the pieces of a split face carry that face's index.");

	m.def("remove_small_components", [](const VertArray& v, const FaceArray& f, unsigned min_faces, std::optional<float> min_area, const py::object& keep, const std::string& on_non_manifold, bool return_maps) {
		if (min_area && (!(*min_area > 0.f) || !std::isfinite(*min_area)))
			throw py::value_error("min_area must be finite and > 0, or None for no limit");
		const std::vector<uint8_t> keepMask = MaskPerVertex(keep, Rows(v), "keep");
		Mesh::ComponentParams params;
		params.minFaces = min_faces;
		params.minArea = min_area.value_or(0.f);
		params.keep = keepMask;
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [&](Mesh& self) {
			const unsigned removed = self.RemoveSmallComponents(params);
			self.RemoveUnreferencedVertices();
			return removed;
		}, return_maps, on_non_manifold); }, py::arg("vertices"), py::arg("faces"), py::arg("min_faces") = 0u, py::kw_only(), py::arg("min_area") = py::none(), py::arg("keep") = py::none(), py::arg("on_non_manifold") = "repair", py::arg("return_maps") = false, "Remove the connected components below every limit that is set: fewer than min_faces faces (0 = not set) and less surface area than min_area, in squared world units (None = not set). With neither set nothing is removed, and a mesh of a single component is left as it is. keep ([N] boolean): a component touching a set vertex stays whatever its size. Returns (vertices, faces, removed components).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("remove_spurious_components", [](const VertArray& v, const FaceArray& f, float factor, const std::string& on_non_manifold, bool return_maps) {
		if (!std::isfinite(factor))
			throw py::value_error("remove_spurious_components factor must be finite");
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [=](Mesh& self) {
			const Mesh::FIndex removed = self.RemoveSpuriousComponents(factor);
			self.RemoveUnreferencedVertices();
			return removed;
		}, return_maps, on_non_manifold); }, py::arg("vertices"), py::arg("faces"), py::arg("factor") = 2.f, py::kw_only(), py::arg("on_non_manifold") = "repair", py::arg("return_maps") = false, "Remove connected components whose bounding-box diagonal is shorter than percentile55(edge length) * factor, a cutoff relative to the mesh's own sampling; factor <= 0 disables. Run remove_long_edge_faces first to detach debris hanging off the surface. Returns (vertices, faces, removed faces).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("remove_spikes", [](const VertArray& v, const FaceArray& f, unsigned max_iterations, bool return_maps) {
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [=](Mesh& self) { return self.RemoveSpikes(max_iterations); }, return_maps); }, py::arg("vertices"), py::arg("faces"), py::arg("max_iterations") = 100u, py::kw_only(), py::arg("return_maps") = false, "Remove vertices incident to at most one face (isolated vertices and dangling-triangle tips) with their face, repeating while a removal starves a neighbour down to one face, up to max_iterations rounds. Returns (vertices, faces, removed vertices).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, none is created, so no entry is -1. The input is used as indexed: it needs no manifold structure and is never repaired.");

	m.def("remove_long_edge_faces", [](const VertArray& v, const FaceArray& f, float factor, const std::string& on_non_manifold, bool return_maps) {
		if (!std::isfinite(factor))
			throw py::value_error("remove_long_edge_faces factor must be finite");
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [=](Mesh& self) {
			const Mesh::FIndex removed = self.RemoveLongEdgeFaces(factor);
			self.RemoveUnreferencedVertices();
			return removed;
		}, return_maps, on_non_manifold); }, py::arg("vertices"), py::arg("faces"), py::arg("factor"), py::kw_only(), py::arg("on_non_manifold") = "repair", py::arg("return_maps") = false, "Remove faces with an edge longer than percentile95(edge length) * factor, one global threshold over the mesh's own edge-length distribution; factor <= 0 disables. Returns (vertices, faces, removed).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("remove_long_edge_faces_local", [](const VertArray& v, const FaceArray& f, float factor, unsigned rings, const std::string& on_non_manifold, bool return_maps) {
		if (!std::isfinite(factor))
			throw py::value_error("remove_long_edge_faces_local factor must be finite");
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [=](Mesh& self) {
			const Mesh::FIndex removed = self.RemoveLongEdgeFacesLocal(factor, rings);
			self.RemoveUnreferencedVertices();
			return removed;
		}, return_maps, on_non_manifold); }, py::arg("vertices"), py::arg("faces"), py::arg("factor"), py::arg("rings") = 3u, py::kw_only(), py::arg("on_non_manifold") = "repair", py::arg("return_maps") = false, "Remove faces whose longest edge exceeds factor x the local edge scale: a vertex's scale is the median length of the edges inside its k-ring (BFS depth < rings), a face's scale the largest of its three vertex scales, so a uniformly sparse surface keeps its own scale and survives while a face spanning between denser regions does not; factor <= 0 disables. Returns (vertices, faces, removed).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("remove_long_edge_faces_capped", [](const VertArray& v, const FaceArray& f, float factor, float reach, float cone, const std::string& on_non_manifold, bool return_maps) {
		if (!std::isfinite(factor) || !std::isfinite(reach) || !std::isfinite(cone) || cone >= 1.f)
			throw py::value_error("remove_long_edge_faces_capped needs finite factor, reach and cone with cone < 1: the face's own plane sits at exactly one probe distance");
		Mesh mesh = MeshFromArrays(v, f);
		return ArraysWithCount(mesh, [=](Mesh& self) {
			const Mesh::FIndex removed = self.RemoveLongEdgeFacesCapped(factor, reach, cone);
			self.RemoveUnreferencedVertices();
			return removed;
		}, return_maps, on_non_manifold); }, py::arg("vertices"), py::arg("faces"), py::arg("factor") = 2.f, py::arg("reach") = 4.f, py::arg("cone") = 0.35f, py::kw_only(), py::arg("on_non_manifold") = "repair", py::arg("return_maps") = false, "Remove long-edged faces (longest edge > factor x the median longest edge) that cap a cavity: probes on both sides of the centroid along the normal, at 0.5, 1, 2, ..., reach x the longest edge, hit when the nearest surface lies within cone x the probe distance. A lid across an open box or a sheet under a chassis goes; a coarsely sampled real surface has nothing behind it and stays. factor, reach or cone <= 0 disables. Returns (vertices, faces, removed).\n\nreturn_maps=True appends a dict with vertex_map and face_map: the input index of each output vertex and face as int64, -1 for an element the call created. on_non_manifold='raise' refuses input that is not manifold as indexed instead of repairing it in place (the repair moves no vertex).");

	m.def("remesh", [](const VertArray& v, const FaceArray& f, float edge_length, int iterations, std::optional<BoundArray> vertexSizing, bool adapt, float approx_error, float min_adaptive_mult, float max_adaptive_mult) {
		if (!(edge_length > 0.f) || !std::isfinite(edge_length))
			throw py::value_error("remesh edge_length must be finite and > 0");
		if (iterations <= 0)
			throw py::value_error("remesh iterations must be > 0");
		// The struct defaults the multipliers to 1/1, which clamps the curvature field
		// flat; SetAdaptive is what supplies the usable 0.25/4 range, so route through it.
		if (approx_error < 0.f || !std::isfinite(approx_error))
			throw py::value_error("approx_error must be finite and >= 0 (0 derives it from edge_length)");
		if (adapt) {
			if (!(min_adaptive_mult > 0.f) || !(max_adaptive_mult >= min_adaptive_mult) || !std::isfinite(min_adaptive_mult) || !std::isfinite(max_adaptive_mult))
				throw py::value_error("need finite 0 < min_adaptive_mult <= max_adaptive_mult");
		}
		Mesh mesh = MeshFromArrays(v, f);
		Mesh::RemeshParams params;
		params.SetEdgeLength(edge_length);
		params.iterations = iterations;
		params.approxError = approx_error;
		if (adapt)
			params.SetAdaptive(approx_error, min_adaptive_mult, max_adaptive_mult);
		if (!vertexSizing) {
			{
				py::gil_scoped_release release;
				mesh.RemeshIsotropic(params);
			}
			return ArraysFromMesh(mesh);
		}
		const std::vector<float> sizing = CopyPerVertex(*vertexSizing, v.shape(0), "vertex_sizing");
		// RemeshIsotropic only warns and carries on without the field; raise instead, so a
		// silently ungraded result is never what a Python caller gets back.
		for (const float len : sizing)
			if (!(len > 0.f) || !std::isfinite(len))
				throw py::value_error("vertex_sizing entries must be finite and > 0");
		RequireIndexStableBuild(mesh, "vertex_sizing");
		params.vertexSizing = sizing;
		{
			py::gil_scoped_release release;
			mesh.RemeshIsotropic(params);
		}
		return ArraysFromMesh(mesh); }, py::arg("vertices"), py::arg("faces"), py::arg("edge_length"), py::arg("iterations") = 3, py::arg("vertex_sizing") = py::none(), py::arg("adapt") = false, py::arg("approx_error") = 0.f, py::arg("min_adaptive_mult") = 0.25f, py::arg("max_adaptive_mult") = 4.f, "Isotropic remeshing toward a uniform target edge length (world units).\n\nvertex_sizing: optional [N] float32 per-vertex TARGET edge length (world units, one entry per input vertex) replacing the uniform target, so the split, collapse and smoothing passes grade the mesh where the caller asks. Every entry must be finite and > 0. Unlike simplify's vertex_max_error it is read-only, so the return stays (vertices, faces). Being per vertex is what makes a target stated in image pixels expressible (target_edge_px / footprint_v). edge_length is still required (the passes that never consult the field read it); the field's own mean is the natural value.\n\nadapt: curvature-adaptive sizing -- high-curvature regions get shorter edges, flat ones longer, for the same fidelity at fewer triangles. approx_error is the geometric deviation the remesh may introduce (0 derives it from edge_length): with adapt it sets the sizing, and in every mode crease vertices crowded closer than the target merge when that moves the surface by no more than it (a larger value thins a rough scan further, at the cost of relief of that size). min/max_adaptive_mult clamp the per-vertex target to that multiple of the base length. Combined with vertex_sizing the two fields INTERSECT per vertex (the finer target wins), so a caller can ask for no face coarser than its own field allows and none so coarse it leaves the surface.");

	py::class_<Mesh>(m, "Mesh",
	                 "Triangle mesh facade over halfmesh::Mesh (PLY / glTF / GLB / OBJ I/O).")
	    .def(py::init<>())
	    .def_static("from_arrays", [](const VertArray& v, const FaceArray& f) { return MeshFromArrays(v, f); }, py::arg("vertices"), py::arg("faces"))
	    .def("to_arrays", [](Mesh& self) { return ArraysFromMesh(self); }, "Return (vertices float32 [N,3], faces uint32 [M,3]) copies.")
	    .def("load", [](Mesh& self, const std::string& path) {
		    bool ok;
		    {
			    py::gil_scoped_release release;
			    ok = self.Load(path);
		    }
		    if (!ok)
			    throw std::runtime_error("Mesh.load: failed to load '" + path + "'"); }, py::arg("path"), "Load a .ply / .gltf / .glb / .obj mesh (format from extension).")
	    .def("save", [](const Mesh& self, const std::string& path, bool binary) {
		    bool ok;
		    {
			    py::gil_scoped_release release;
			    ok = self.Save(path, binary);
		    }
		    if (!ok)
			    throw std::runtime_error("Mesh.save: failed to save '" + path + "'"); }, py::arg("path"), py::arg("binary") = true, "Save as .ply / .gltf / .glb / .obj (format from extension; binary applies to PLY only: .glb / .gltf choose the glTF container, OBJ is text).")
	    .def("join", [](Mesh& self, const Mesh& other) {
		    py::gil_scoped_release release;
		    self.Join(other); }, py::arg("other"), "Append a copy of other: its vertices and faces after this mesh's, indices shifted, nothing welded. When this mesh is empty, all of other's attributes are preserved; otherwise an attribute (colors, normals, texture) survives only when both meshes carry it; textures are concatenated and other's blob ids shifted.")
	    .def_property_readonly("n_vertices", [](const Mesh& self) { return self.vertices.size(); })
	    .def_property_readonly("n_faces", [](Mesh& self) { self.SyncFaces(); return self.faces.size(); })
	    .def_property_readonly("has_texcoords", &Mesh::HasTextureCoordinates)
	    .def_property_readonly("has_texture", &Mesh::HasTexture)
	    .def("__repr__", [](Mesh& self) { self.SyncFaces(); return "<halfmesh.Mesh: " + std::to_string(self.vertices.size()) + " vertices, " + std::to_string(self.faces.size()) + " faces>"; });

	m.def("unwrap", [](const std::string& input_path, const std::string& output_path, unsigned resolution, unsigned padding, bool allow_rotation, float max_cone_error, bool cut_to_disk, float max_uv_distortion, unsigned repair_carve_rings, unsigned fold_rescue_slits, float tiny_chart_side, unsigned debris_chart_faces, bool pack_footprints) {
		if (resolution == 0u)
			throw py::value_error("unwrap resolution must be > 0");
		if (static_cast<uint64_t>(2) * padding >= resolution)
			throw py::value_error("unwrap needs 2*padding < resolution, or no chart fits the page");
		if (!(max_cone_error > 0.f) || !std::isfinite(max_cone_error))
			throw py::value_error("max_cone_error must be finite and > 0 (default 0.05; larger = fewer, larger charts)");
		// tau = 4 is a perfectly isometric map, the FLOOR of the measure, so a budget
		// in (0,4] is unsatisfiable: every chart reads over-distorted and bisects until
		// the mesh is one chart per triangle. 0 is "use the internal ship-ability bar",
		// not "off" -- there is no way to disable the check.
		if (!std::isfinite(max_uv_distortion) || max_uv_distortion < 0.f
		    || (max_uv_distortion > 0.f && max_uv_distortion <= 4.f))
			throw py::value_error("max_uv_distortion must be 0 (internal ship-ability bar) or > 4.0; "
			                      "4.0 is perfect isometry and ~4.4 is a quality-first budget. A value in "
			                      "(0, 4] cannot be met by any chart and splits the mesh toward one chart per triangle");
		// Each slit re-flattens the whole chart and each carve ring widens a re-split;
		// past a handful the chart is shredded and the repair's own split is cheaper.
		if (fold_rescue_slits > 16u)
			throw py::value_error("fold_rescue_slits must be <= 16 (2 is the sane on-value; each attempt re-flattens the chart)");
		if (repair_carve_rings > 16u)
			throw py::value_error("repair_carve_rings must be <= 16 (2 is the sane on-value)");
		if (!std::isfinite(tiny_chart_side) || tiny_chart_side < 0.f)
			throw py::value_error("tiny_chart_side must be finite and >= 0 (0 = off)");
		Mesh mesh;
		unsigned charts = 0;
		halfmesh::AtlasResult result;
		{
			py::gil_scoped_release release;
			if (!mesh.Load(input_path))
				throw std::runtime_error("unwrap: failed to load '" + input_path + "'");
			// Weld + clean first (examples/Unwrap.cpp preamble): unwelded input
			// makes every edge a boundary and SegmentCharts fragments into one
			// chart per face. Lossless: the atlas regenerates the UVs anyway.
			mesh.RemoveDuplicateVertices(0);
			mesh.RemoveDegenerateFaces(0.f);
			mesh.RemoveUnreferencedVertices();

			halfmesh::ParametrizeParams pparams; // defaults tuned for MVS-like meshes
			pparams.developableMaxConeError = max_cone_error;
			pparams.cutToDisk = cut_to_disk;
			pparams.developableMaxUvDistortion = max_uv_distortion;
			pparams.repairCarveRings = repair_carve_rings;
			pparams.foldRescueSlits = fold_rescue_slits;
			halfmesh::AtlasParams aparams;
			aparams.resolution = resolution;
			aparams.padding = padding;
			aparams.allowRotation = allow_rotation;
			aparams.tinyChartSide = tiny_chart_side;
			aparams.debrisChartFaces = debris_chart_faces;
			aparams.packFootprints = pack_footprints;
			result = halfmesh::GenerateAtlas(mesh, pparams, aparams);
			charts = static_cast<unsigned>(result.chartPage.size());

			if (!mesh.Save(output_path))
				throw std::runtime_error("unwrap: failed to save '" + output_path + "'");
		}
		py::dict meta;
		meta["charts"] = charts;
		meta["pages"] = result.numPages;
		meta["width"] = result.width;
		meta["height"] = result.height;
		meta["occupancy"] = result.occupancy;
		meta["coverage"] = result.coverage;
		meta["fit_attempts"] = result.fitAttempts;
		meta["fit_scale"] = result.fitScale;
		meta["max_chart_extent"] = result.maxChartExtent;
		py::dict padding_applied;
		padding_applied["nominal"] = padding;
		padding_applied["min"] = result.minPadding;
		padding_applied["n_charts_reduced"] = result.chartsPaddingReduced;
		meta["padding_applied"] = padding_applied;
		meta["vertices"] = mesh.vertices.size();
		meta["faces"] = mesh.faces.size();
		return meta; }, py::arg("input_path"), py::arg("output_path"), py::arg("resolution") = 4096u, py::arg("padding") = 2u, py::arg("allow_rotation") = true, py::arg("max_cone_error") = 0.05f, py::arg("cut_to_disk") = false, py::arg("max_uv_distortion") = 0.f, py::arg("repair_carve_rings") = 0u, py::arg("fold_rescue_slits") = 0u, py::arg("tiny_chart_side") = 0.f, py::arg("debris_chart_faces") = 0u, py::arg("pack_footprints") = true, "Generate a packed UV atlas: load -> weld -> GenerateAtlas -> save. Returns {charts, pages, width, height, occupancy, coverage, fit_attempts, fit_scale, max_chart_extent, padding_applied{nominal,min,n_charts_reduced}, vertices, faces}.");

	m.def("pack_rectangles", [](const py::array& sizes, const PageSizeArg& page_size, const std::string& mode, const std::optional<PageSizeArg>& max_page_size, unsigned padding, bool allow_rotation, bool power_of_two, bool square) {
		halfmesh::RectPackParams params;
		if (mode == "grow")
			params.mode = halfmesh::RectPackMode::GrowSinglePage;
		else if (mode == "single")
			params.mode = halfmesh::RectPackMode::FixedSinglePage;
		else if (mode == "multi")
			params.mode = halfmesh::RectPackMode::FixedMultiPage;
		else
			throw py::value_error("pack_rectangles mode must be 'grow', 'single' or 'multi', got '" + mode + "'");
		params.pageSize = ToSize(page_size);
		if (params.pageSize.width <= 0 || params.pageSize.height <= 0)
			throw py::value_error("page_size must be > 0");
		if (max_page_size) {
			// the fixed modes never resize the page, so a cap there would be silently ignored
			if (params.mode != halfmesh::RectPackMode::GrowSinglePage)
				throw py::value_error("max_page_size only caps mode='grow'; the fixed modes never resize the page");
			params.maxPageSize = ToSize(*max_page_size);
			if (params.maxPageSize.width < 0 || params.maxPageSize.height < 0)
				throw py::value_error("max_page_size entries must be >= 0 (0 leaves that axis unbounded)");
		}
		params.padding = padding;
		params.allowRotation = allow_rotation;
		params.powerOfTwo = power_of_two;
		params.square = square;
		const std::vector<cv::Rect> rects = RectsFromSizes(sizes);
		std::vector<halfmesh::RectPlacement> placements;
		halfmesh::RectPackResult result;
		{
			py::gil_scoped_release release;
			result = halfmesh::PackRectangles(rects, params, placements);
		}
		const auto n = static_cast<py::ssize_t>(placements.size());
		py::array_t<int32_t> outRects({n, py::ssize_t(4)});
		py::array_t<uint32_t> outPage(n);
		py::array_t<bool> outRotated(n);
		py::array_t<bool> outPacked(n);
		auto r = outRects.mutable_unchecked<2>();
		auto pg = outPage.mutable_unchecked<1>();
		auto rot = outRotated.mutable_unchecked<1>();
		auto pk = outPacked.mutable_unchecked<1>();
		for (py::ssize_t i = 0; i < n; ++i) {
			const halfmesh::RectPlacement& p = placements[static_cast<size_t>(i)];
			r(i, 0) = p.rect.x;
			r(i, 1) = p.rect.y;
			r(i, 2) = p.rect.width;
			r(i, 3) = p.rect.height;
			pg(i) = p.page;
			rot(i) = p.rotated;
			pk(i) = p.packed;
		}
		const double pageArea = static_cast<double>(result.pageSize.width) * result.pageSize.height * result.numPages;
		py::dict out;
		out["rects"] = std::move(outRects);
		out["page"] = std::move(outPage);
		out["rotated"] = std::move(outRotated);
		out["packed"] = std::move(outPacked);
		out["pages"] = result.numPages;
		out["n_packed"] = result.numPacked;
		out["width"] = result.pageSize.width;
		out["height"] = result.pageSize.height;
		out["packed_area"] = result.packedArea;
		out["occupancy"] = pageArea > 0. ? static_cast<double>(result.packedArea) / pageArea : 0.;
		return out; }, py::arg("sizes"), py::arg("page_size") = PageSizeArg(1024), py::arg("mode") = "grow", py::arg("max_page_size") = py::none(), py::arg("padding") = 2u, py::arg("allow_rotation") = true, py::arg("power_of_two") = false, py::arg("square") = false, "Pack integer (width, height) rectangles into texture pages, no mesh involved (sprite sheets, lightmaps, texture repacking); the packer unwrap() uses for charts. mode: 'grow' doubles one page until everything fits (up to max_page_size), 'single' uses one fixed page and leaves what does not fit unpacked, 'multi' opens as many fixed pages as needed. Returns {rects [N,4] int32 (x, y, w, h), page [N], rotated [N], packed [N], pages, n_packed, width, height, packed_area, occupancy}, each per-rect array in input order.");

	m.def("pack_footprints", [](const std::vector<py::array>& masks, int max_page_size, int size_multiple, unsigned block_size, bool allow_rotation) {
		if (max_page_size < 0 || size_multiple < 0)
			throw py::value_error("max_page_size and size_multiple must be >= 0");
		if (block_size == 0 || block_size > halfmesh::FootprintPackParams::maxBlockSize)
			throw py::value_error("block_size must be in [1, " + std::to_string(halfmesh::FootprintPackParams::maxBlockSize) + "]");
		std::vector<cv::Mat> mats;
		mats.reserve(masks.size());
		for (const py::array& mask : masks) {
			// boolean or integer only: forcecasting a float mask would truncate 0.3 to 0
			const char kind = mask.dtype().kind();
			if (kind != 'b' && kind != 'i' && kind != 'u')
				throw py::value_error("every mask must be a boolean or integer array");
			// copied and normalized to {0, 1}: casting wider integers to uint8 truncates
			// modulo 256 (turning 256 into 0), whereas bool maps any non-zero to 1.
			const py::array_t<bool, py::array::c_style | py::array::forcecast> m(mask);
			if (m.ndim() != 2)
				throw py::value_error("every mask must be a 2-D array (rows, cols)");
			cv::Mat mat(static_cast<int>(m.shape(0)), static_cast<int>(m.shape(1)), CV_8UC1);
			if (m.size() != 0) // an empty array may hand out a null data pointer
				std::memcpy(mat.data, m.data(), static_cast<size_t>(m.size()));
			mats.push_back(mat);
		}
		halfmesh::FootprintPackParams params;
		params.maxPageSize = max_page_size;
		params.sizeMultiple = size_multiple;
		params.blockSize = block_size;
		params.allowRotation = allow_rotation;
		std::vector<halfmesh::FootprintPlacement> placements;
		halfmesh::FootprintPackResult result;
		{
			py::gil_scoped_release release;
			result = halfmesh::PackFootprints(mats, params, placements);
		}
		const auto n = static_cast<py::ssize_t>(placements.size());
		py::array_t<int32_t> outRects({n, py::ssize_t(4)});
		py::array_t<uint32_t> outPage(n);
		py::array_t<bool> outRotated(n);
		py::array_t<bool> outPacked(n);
		auto r = outRects.mutable_unchecked<2>();
		auto pg = outPage.mutable_unchecked<1>();
		auto rot = outRotated.mutable_unchecked<1>();
		auto pk = outPacked.mutable_unchecked<1>();
		for (py::ssize_t i = 0; i < n; ++i) {
			const halfmesh::FootprintPlacement& p = placements[static_cast<size_t>(i)];
			r(i, 0) = p.rect.x;
			r(i, 1) = p.rect.y;
			r(i, 2) = p.rect.width;
			r(i, 3) = p.rect.height;
			pg(i) = p.page;
			rot(i) = p.rotated;
			pk(i) = p.packed;
		}
		py::list sizes;
		double pageArea = 0;
		for (const cv::Size& size : result.pageSizes) {
			sizes.append(py::make_tuple(size.width, size.height));
			pageArea += static_cast<double>(size.width) * static_cast<double>(size.height);
		}
		py::dict out;
		out["rects"] = std::move(outRects);
		out["page"] = std::move(outPage);
		out["rotated"] = std::move(outRotated);
		out["packed"] = std::move(outPacked);
		out["page_sizes"] = sizes;
		out["n_packed"] = result.numPacked;
		out["footprint_area"] = result.footprintArea;
		out["occupancy"] = pageArea > 0. ? static_cast<double>(result.footprintArea) / pageArea : 0.;
		return out; }, py::arg("masks"), py::arg("max_page_size") = 0, py::arg("size_multiple") = 0, py::arg("block_size") = 4u, py::arg("allow_rotation") = true, "Pack binary masks (2-D boolean or integer arrays, non-zero = footprint) into texture pages by their footprints, not their bounding rectangles, so irregular shapes nest into each other's empty corners; any gutter must be part of the masks. max_page_size bounds the page side (0: unbounded), each page is cropped to its content and rounded up to size_multiple (0: a power of two). A rotated mask is placed as np.rot90(mask) (counter-clockwise). Returns {rects [N,4] int32 (x, y, w, h), page [N], rotated [N], packed [N], page_sizes [(w, h)], n_packed, footprint_area, occupancy}, each per-mask array in input order.");

	m.def("estimate_square_texture_size", [](const py::array& sizes, int multiple, float target_occupancy) {
		if (multiple < 0)
			throw py::value_error("multiple must be >= 0 (0 rounds up to a power of two)");
		if (!(target_occupancy > 0.f && target_occupancy <= 1.f))
			throw py::value_error("target_occupancy must lie in (0, 1]");
		const std::vector<cv::Rect> rects = RectsFromSizes(sizes);
		py::gil_scoped_release release;
		return halfmesh::EstimateSquareTextureSize(rects, multiple, target_occupancy); }, py::arg("sizes"), py::arg("multiple") = 0, py::arg("target_occupancy") = 0.9f, "Approximate the smallest square page side holding these (width, height) rectangles at target_occupancy, rounded up to a multiple of `multiple`, or to a power of two when it is 0. A starting page_size for pack_rectangles.");
}
