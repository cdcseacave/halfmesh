/*
* SimplifyParts.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The partition of a large mesh, the first round over its parts and the stitch
// of what they leave into one mesh for the second round, BorderRound.cpp.

#include "SimplifyParts.h"
#include "BorderRound.h"
#include "DecimatePart.h"
#include "IndexUtils.h"
#include "ParallelFor.h"
#ifdef HALFMESH_TEST_HOOKS
	#include "EdgeRecordsCheck.h"
#endif

#include <halfmesh/Util/Log.h>

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace halfmesh {
namespace detail {

using math::NO_ID;

namespace {

typedef DecimatorPart::Quadric Quadric;

// cells per axis of the grid the partition is cut from, as a bit count
constexpr unsigned kCellBits = 7;

struct Partition
{
	static constexpr VIndex kBorder = NO_ID - 1;

	// the faces by part, in input order within: those of part p are
	// faces[start[p]] to faces[start[p + 1] - 1]
	std::vector<FIndex> start, faces;
	// per vertex: the part all its faces are in, kBorder, or NO_ID without a face
	std::vector<VIndex> partOf;
	// per vertex: its index inside its part, or in `border`
	std::vector<VIndex> slot;
	std::vector<VIndex> numInterior; // per part: the vertices all its own
	std::vector<VIndex> border;

	size_t NumParts() const { return start.size() - 1; }
	bool OnBorder(VIndex v) const { return partOf[v] == kBorder; }
};

// Spread the low kCellBits bits of x so that two zero bits follow each.
uint32_t SpreadBits(uint32_t x)
{
	uint32_t code = 0;
	for (unsigned bit = 0; bit < kCellBits; ++bit)
		code |= ((x >> bit) & 1u) << (3 * bit);
	return code;
}

// per face, the cell of its centroid, numbered along a Z curve
std::vector<uint32_t> CellsOfFaces(const SimplifyInput& input, BS::light_thread_pool& pool)
{
	Eigen::AlignedBox<Type, 3> box;
	for (const Vertex& v : input.vertices)
		box.extend(v);
	const Vertex extent = box.max() - box.min();
	const Type cells = static_cast<Type>(1u << kCellBits);
	const Vertex scale(extent.x() > 0 ? cells / extent.x() : 0, extent.y() > 0 ? cells / extent.y() : 0, extent.z() > 0 ? cells / extent.z() : 0);
	std::vector<uint32_t> cellOf(input.faces.size());
	ParallelForPool(pool, cellOf.size(), [&](size_t f) {
		const Face& face = input.faces[f];
		const Vertex centroid = (input.vertices[face[0]] + input.vertices[face[1]] + input.vertices[face[2]]) / Type(3);
		const Vertex at = (centroid - box.min()).cwiseProduct(scale);
		uint32_t code = 0;
		for (int axis = 0; axis < 3; ++axis) {
			// a comparison that is false for NaN, which then lands in cell 0
			const uint32_t cell = at[axis] >= 1 ? static_cast<uint32_t>(std::min(at[axis], cells - 1)) : 0u;
			code |= SpreadBits(cell) << axis;
		}
		cellOf[f] = code;
	});
	return cellOf;
}

// Runs of cells of about `partFaces` faces. They depend on the input alone, so
// the result is the same for any thread count.
Partition CutInParts(const SimplifyInput& input, unsigned partFaces, BS::light_thread_pool& pool)
{
	const size_t numFaces = input.faces.size(), numVertices = input.vertices.size();
	Partition cut;
	std::vector<VIndex> facePart = CellsOfFaces(input, pool); // the cell first, then the part
	{
		std::vector<VIndex> cellPart(size_t(1) << (3 * kCellBits), 0); // the count first
		for (const VIndex cell : facePart)
			++cellPart[cell];
		cut.start.push_back(0);
		FIndex total = 0;
		for (VIndex& cell : cellPart) {
			total += cell;
			cell = static_cast<VIndex>(cut.start.size() - 1);
			if (total - cut.start.back() >= partFaces)
				cut.start.push_back(total);
		}
		if (cut.start.back() != numFaces)
			cut.start.push_back(total);
		cut.faces.resize(numFaces);
		std::vector<FIndex> next(cut.start.begin(), cut.start.end() - 1);
		for (size_t f = 0; f < numFaces; ++f) {
			facePart[f] = cellPart[facePart[f]];
			cut.faces[next[facePart[f]]++] = static_cast<FIndex>(f);
		}
	}
	cut.partOf.assign(numVertices, NO_ID);
	for (size_t f = 0; f < numFaces; ++f)
		for (int c = 0; c < 3; ++c) {
			VIndex& part = cut.partOf[input.faces[f][c]];
			if (part == NO_ID)
				part = facePart[f];
			else if (part != facePart[f])
				part = Partition::kBorder;
		}
	facePart = std::vector<VIndex>();
	cut.slot.assign(numVertices, 0);
	cut.numInterior.assign(cut.NumParts(), 0);
	for (VIndex v = 0; v < numVertices; ++v) {
		if (cut.OnBorder(v)) {
			cut.slot[v] = static_cast<VIndex>(cut.border.size());
			cut.border.push_back(v);
		} else if (cut.partOf[v] != NO_ID) {
			cut.slot[v] = cut.numInterior[cut.partOf[v]]++;
		}
	}
	return cut;
}

// Part `p`: its own vertices, then the frozen ones on its border.
void BuildPart(const SimplifyInput& input, const Partition& cut, size_t p, DecimatorPart& part)
{
	const size_t numInterior = cut.numInterior[p];
	part.faceId.assign(cut.faces.begin() + cut.start[p], cut.faces.begin() + cut.start[p + 1]);
	part.faces.resize(part.faceId.size());
	part.vertexId.resize(numInterior);
	std::unordered_map<VIndex, VIndex> borderLocal;
	for (size_t i = 0; i < part.faces.size(); ++i)
		for (int c = 0; c < 3; ++c) {
			const VIndex v = input.faces[part.faceId[i]][c];
			VIndex local = cut.slot[v];
			if (cut.OnBorder(v)) {
				const auto [it, added] = borderLocal.try_emplace(v, static_cast<VIndex>(part.vertexId.size()));
				if (added)
					part.vertexId.push_back(v);
				local = it->second;
			} else {
				part.vertexId[local] = v;
			}
			part.faces[i][c] = local;
		}
	part.frozen.assign(numInterior, 0);
	part.frozen.resize(part.vertexId.size(), 1);
	input.SetVertices(part);
}

// The quadrics of the border vertices over the whole mesh, which no part sees:
// the planes of their faces, and in `lines` what the kernel keeps beside them,
// the planes of the open edges and the regularizer.
void SetBorderQuadrics(const SimplifyInput& input, const Partition& cut, Stage& stage)
{
	typedef Eigen::Matrix<real, 3, 1> Vector;
	const std::span<const Vertex> vertices = input.vertices;
	const std::span<const Face> faces = input.faces;
	const auto Plane = [&](const Face& face, Vector& normal) { return PlaneQuadric(vertices[face[0]], vertices[face[1]], vertices[face[2]], normal); };
	const float regularize = input.params.regularize;
	std::vector<Vector> normals(regularize > 0 ? cut.border.size() : 0, Vector::Zero());
	std::vector<uint32_t> degrees(normals.size(), 0);
	std::vector<Side> sides;
	for (size_t f = 0; f < faces.size(); ++f) {
		const Face& face = faces[f];
		const bool marked[3] = {cut.OnBorder(face[0]), cut.OnBorder(face[1]), cut.OnBorder(face[2])};
		if (!marked[0] && !marked[1] && !marked[2])
			continue;
		Vector normal;
		const Quadric plane = Plane(face, normal);
		for (uint32_t c = 0; c < 3; ++c) {
			if (marked[c]) {
				const VIndex b = cut.slot[face[c]];
				stage.quadrics[b] += plane;
				if (!normals.empty()) {
					normals[b] += normal;
					++degrees[b];
				}
			}
			if (marked[c] || marked[(c + 1) % 3])
				sides.push_back({EdgeKey(face[c], face[(c + 1) % 3]), static_cast<FIndex>(f), c});
		}
	}
	std::sort(sides.begin(), sides.end());
	for (size_t i = 0, end; i < sides.size(); i = end) {
		for (end = i + 1; end < sides.size() && sides[end].key == sides[i].key;)
			++end;
		if (end - i > 1)
			continue;
		const Face& face = faces[sides[i].face];
		const VIndex v0 = face[sides[i].corner], v1 = face[(sides[i].corner + 1) % 3];
		Vector normal;
		Plane(face, normal);
		const Quadric open = OpenEdgeQuadric(vertices[v0], vertices[v1], normal);
		for (const VIndex v : {v0, v1})
			if (cut.OnBorder(v))
				stage.lines[cut.slot[v]] += open;
	}
	for (size_t b = 0; b < normals.size(); ++b) {
		const real length = normals[b].norm();
		if (length > 0)
			stage.lines[b] += LineQuadric(vertices[cut.border[b]], normals[b] / length, real(regularize) * degrees[b]);
	}
}

// One mesh of what the parts leave: the border vertices first, then the
// survivors of each part. The parts are freed on the way.
void Stitch(const SimplifyInput& input, const Partition& cut, std::vector<DecimatorPart>& parts, const std::vector<PartRun>& runs, BS::light_thread_pool& pool, Stage& stage)
{
	const size_t numParts = parts.size(), numBorder = cut.border.size();
	std::vector<size_t> vertexBase(numParts + 1, numBorder), faceBase(numParts + 1, 0);
	for (size_t p = 0; p < numParts; ++p) {
		const std::vector<uint32_t>& ids = parts[p].vertexId;
		vertexBase[p + 1] = vertexBase[p] + std::count_if(ids.begin(), ids.end(), [&cut](VIndex v) { return !cut.OnBorder(v); });
		faceBase[p + 1] = faceBase[p] + parts[p].faces.size();
	}
	const size_t numVertices = vertexBase.back();
	if (!input.distance) {
		stage.quadrics.resize(numVertices);
		stage.lines.resize(numVertices);
		SetBorderQuadrics(input, cut, stage);
		stage.error.resize(numVertices);
		if (!input.spent.empty()) {
			stage.tolerance.resize(numVertices);
			stage.spent.resize(numVertices);
		}
	} else {
		stage.ownedNext.assign(input.vertices.size(), NO_ID);
	}
	stage.vertices.resize(numVertices);
	stage.bound.resize(numVertices);
	stage.origin.resize(numVertices);
	stage.seed.resize(numVertices);
	stage.ResizeFaces(faceBase.back(), input.distance);
	for (size_t b = 0; b < numBorder; ++b) {
		const VIndex v = cut.border[b];
		stage.vertices[b] = input.vertices[v];
		stage.bound[b] = input.KernelBound(v);
		stage.origin[b] = v;
		stage.seed[b] = stage.bound[b] > 0;
		if (!stage.spent.empty()) {
			stage.error[b] = stage.spent[b] = input.spent[v];
			stage.tolerance[b] = std::max(input.tolerance[v], 0.f);
		}
	}
	// what goes in lists the parts share, by part for the order to be theirs
	struct Lists
	{
		std::vector<std::pair<VIndex, Stage::Chain>> chains;
		struct Through
		{
			FIndex face;
			uint32_t ra, rb;
		};
		std::vector<Through> throughs;
	};
	std::vector<Lists> lists(numParts);
	ParallelForPool(pool, numParts, [&](size_t p) {
		DecimatorPart& part = parts[p];
		std::vector<VIndex> stageIndex(part.vertexId.size());
		size_t next = vertexBase[p];
		for (size_t i = 0; i < stageIndex.size(); ++i) {
			const VIndex id = part.vertexId[i];
			if (cut.OnBorder(id)) {
				stageIndex[i] = cut.slot[id];
				continue;
			}
			stageIndex[i] = static_cast<VIndex>(next);
			stage.vertices[next] = part.vertices[i];
			stage.origin[next] = part.moved[i] ? NO_ID : id;
			// a part the structure refused has no quadrics: its vertices stay
			if (runs[p].decimated) {
				stage.bound[next] = part.bound[i];
				if (!input.distance) {
					stage.quadrics[next] = part.quadrics[i];
					stage.lines[next] = part.lines[i];
					stage.error[next] = part.error[i];
				}
			}
			if (!stage.spent.empty()) {
				stage.tolerance[next] = part.tolerance[i];
				stage.spent[next] = part.spent[i];
			}
			++next;
		}
		for (size_t i = 0; i < part.faces.size(); ++i) {
			const Face& face = part.faces[i];
			const FIndex f = static_cast<FIndex>(faceBase[p] + i);
			StageFace row{Face(stageIndex[face[0]], stageIndex[face[1]], stageIndex[face[2]]), part.faceId[i], static_cast<uint32_t>(p)};
			if (!part.ownedHead.empty()) {
				row.error = part.faceError[i];
				// (a part links the vertices of its own faces only)
				for (uint32_t r = part.ownedHead[i]; r != NO_ID; r = part.ownedNext[r]) {
					stage.ownedNext[part.refId[r]] = row.owned;
					row.owned = part.refId[r];
				}
				for (uint32_t t = part.throughHead[i]; t != NO_ID; t = part.throughPool[t].next)
					lists[p].throughs.push_back({f, part.refId[part.throughPool[t].ra], part.refId[part.throughPool[t].rb]});
			}
			stage.SetFace(f, row);
		}
		for (size_t i = 0; i < part.chainHead.size(); ++i)
			if (part.chainHead[i] != NO_ID)
				lists[p].chains.emplace_back(stageIndex[i], Stage::ChainOf(part, i));
		part = DecimatorPart();
	});
	for (Lists& list : lists) {
		// an open edge has its face in one part, so no two parts name the same vertex
		for (auto& [vertex, chain] : list.chains)
			stage.chains.emplace(vertex, std::move(chain));
		for (const auto& [face, ra, rb] : list.throughs) {
			stage.throughPool.push_back({ra, rb, stage.throughHead[face]});
			stage.throughHead[face] = static_cast<uint32_t>(stage.throughPool.size() - 1);
		}
		list = Lists();
	}
}

} // namespace

SimplifiedMesh SimplifyInParts(const SimplifyInput& input, unsigned partFaces, std::chrono::steady_clock::time_point start, SimplifyArraysResult& result, PartsReport& report)
{
	// the seconds since the last call
	auto Lap = [since = start]() mutable {
		const auto now = std::chrono::steady_clock::now();
		return std::chrono::duration<double>(now - std::exchange(since, now)).count();
	};
	BS::light_thread_pool pool(input.params.threads);
	Stage stage;
	{
		Partition cut = CutInParts(input, partFaces, pool);
		const size_t numParts = report.numParts = cut.NumParts();
		report.partition = Lap();

		std::vector<DecimatorPart> parts(numParts);
		std::vector<PartRun> runs(numParts);
		ParallelForEach(pool, numParts, [&](size_t p) {
			BuildPart(input, cut, p, parts[p]);
			runs[p] = DecimatePart(parts[p], input.distance);
		});
		cut.faces = std::vector<FIndex>();
		for (size_t p = 0; p < numParts; ++p)
			CountRun(parts[p], runs[p], result);
		const auto numRefused = std::count_if(runs.begin(), runs.end(), [](const PartRun& run) { return !run.decimated; });
		if (numRefused > 0)
			REPORT_WARNING("Simplify: the half-edge structure refused {} of {} parts; they are not decimated", numRefused, numParts);
		report.parts = Lap();

		Stitch(input, cut, parts, runs, pool, stage);
	}
	report.numBorderFaces = DecimateBorders(input, partFaces, pool, stage, result);
#ifdef HALFMESH_TEST_HOOKS
	if (input.distance && input.params.checkEdgeRecordsForTest)
		result.numEdgePointsAdrift = EdgePointsAdrift({.refVertices = input.vertices, .refFaces = input.faces, .refTolerance = input.tolerance, .vertices = stage.vertices, .faces = stage.faces, .on = stage.origin, .ownedHead = stage.ownedHead, .ownedNext = stage.ownedNext, .throughHead = stage.throughHead, .throughPool = stage.throughPool});
#endif
	report.borders = Lap();
	SimplifiedMesh& mesh = stage; // the rest goes with the stage
	return std::move(mesh);
}

} // namespace detail
} // namespace halfmesh
