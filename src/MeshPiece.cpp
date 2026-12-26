/*
* MeshPiece.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Mesh::DecimatePiece: repair, hole closing, component removal and the bounded
// decimation of one piece of a larger mesh, as one call.

#include <halfmesh/Mesh.h>
#include <halfmesh/Util/Log.h>

#include <algorithm>
#include <limits>

namespace halfmesh {

using math::NO_ID;

void Mesh::DecimatePiece(const PieceParams& params, PieceResult* result)
{
	if (result)
		*result = PieceResult();
	const size_t numInput = vertices.size();
	const SimplifyParams& simplify = params.simplify;
	const auto Fits = [numInput](size_t size) { return size == 0 || size == numInput; };
	if (!Fits(params.holes.exclude.size()) || !Fits(params.holes.only.size()) || !Fits(params.components.keep.size()) || !Fits(simplify.vertexMaxError.size()) || !Fits(simplify.vertexError.size()) || !Fits(simplify.locked.size()) || !Fits(simplify.lockBoundaryMask.size())) {
		REPORT_WARNING("DecimatePiece: a per-vertex argument does not have one entry for each of the {} vertices; nothing done", numInput);
		return;
	}
	if (!(simplify.target > 0)) {
		REPORT_WARNING("DecimatePiece: target {} is not a face count or a fraction; nothing done", simplify.target);
		return;
	}
	if ((simplify.bound == ErrorBound::Distance || !simplify.vertexError.empty()) && simplify.vertexMaxError.empty()) {
		REPORT_WARNING("DecimatePiece: the distance bound and vertexError need vertexMaxError; nothing done");
		return;
	}
	if (!ReferenceFits(simplify, "DecimatePiece"))
		return;
	// The origin maps, restarted here, say which input vertex each vertex is at
	// every stage; the caller's own maps are put back, composed, at the end.
	const bool tracked = TracksOrigins();
	const std::vector<VIndex> callerVertexOrigins = std::move(vertexOrigins);
	const std::vector<FIndex> callerFaceOrigins = std::move(faceOrigins);
	TrackOrigins();
	Repair(params.repair);
	const auto Mask = [this, numInput](std::span<const uint8_t> input) {
		std::vector<uint8_t> mask;
		if (input.empty())
			return mask;
		mask.resize(vertices.size());
		for (size_t v = 0; v < mask.size(); ++v)
			mask[v] = vertexOrigins[v] < numInput ? input[vertexOrigins[v]] : uint8_t(0);
		return mask;
	};
	unsigned holesClosed = 0, componentsRemoved = 0;
	// per closed hole, the bound of the vertices its fill added: until Simplify
	// they carry an origin past the input's vertices that names their hole
	std::vector<float> fillBounds;
	const bool removeComponents = params.components.minFaces > 0 || params.components.minArea > 0;
	// a half-edge build nothing uses is wasted, and there is none without faces
	const bool pipeline = !faces.empty() && (params.closeHoles || removeComponents);
	if (pipeline)
		BeginHalfEdgePipeline();
	if (pipeline && params.closeHoles) {
		CloseHolesParams holes = params.holes;
		const std::vector<uint8_t> exclude = Mask(params.holes.exclude), only = Mask(params.holes.only);
		holes.exclude = exclude;
		holes.only = only;
		CloseHolesResult closed;
		holesClosed = CloseHoles(holes, &closed);
		fillBounds.assign(closed.faces.size(), 0.f);
		for (size_t hole = 0; hole < closed.faces.size(); ++hole) {
			float smallest = std::numeric_limits<float>::max();
			if (!simplify.vertexMaxError.empty())
				for (const VIndex v : closed.rims[hole])
					if (vertexOrigins[v] < numInput && simplify.vertexMaxError[vertexOrigins[v]] > 0)
						smallest = std::min(smallest, simplify.vertexMaxError[vertexOrigins[v]]);
			fillBounds[hole] = smallest < std::numeric_limits<float>::max() ? smallest : 0.f;
			for (const FIndex f : closed.faces[hole]) {
				const Face face = halfMesh.F(f);
				for (int c = 0; c < 3; ++c)
					if (vertexOrigins[face[c]] == NO_ID)
						vertexOrigins[face[c]] = static_cast<VIndex>(numInput + hole);
			}
		}
	}
	if (pipeline && removeComponents) {
		ComponentParams components = params.components;
		const std::vector<uint8_t> keep = Mask(params.components.keep);
		components.keep = keep;
		componentsRemoved = RemoveSmallComponents(components);
	}
	if (pipeline)
		EndHalfEdgePipeline();
	SimplifyParams staged = simplify;
	const auto Values = [this, numInput, &fillBounds](std::span<const float> input, bool bound) {
		std::vector<float> values;
		if (input.empty())
			return values;
		values.resize(vertices.size());
		for (size_t v = 0; v < values.size(); ++v) {
			const VIndex origin = vertexOrigins[v];
			values[v] = origin < numInput ? input[origin] : bound && origin != NO_ID ? fillBounds[origin - numInput]
			                                                                         : 0.f;
		}
		return values;
	};
	const std::vector<float> bounds = Values(simplify.vertexMaxError, true), spent = Values(simplify.vertexError, false);
	const std::vector<uint8_t> locked = Mask(simplify.locked), lockBoundaryMask = Mask(simplify.lockBoundaryMask);
	staged.vertexMaxError = bounds;
	staged.vertexError = spent;
	staged.locked = locked;
	staged.lockBoundaryMask = lockBoundaryMask;
	for (VIndex& origin : vertexOrigins)
		if (origin != NO_ID && origin >= numInput)
			origin = NO_ID; // a fill vertex stands for no input vertex
	// The reference has the holes that were closed here: their fills join it,
	// each vertex with the bound it has.
	std::vector<Vertex> refVertices;
	std::vector<Face> refFaces;
	std::vector<float> refBounds;
	if (!simplify.referenceFaces.empty() && holesClosed > 0) {
		refVertices.assign(simplify.referenceVertices.begin(), simplify.referenceVertices.end());
		refFaces.assign(simplify.referenceFaces.begin(), simplify.referenceFaces.end());
		refBounds.assign(simplify.referenceMaxError.begin(), simplify.referenceMaxError.end());
		std::vector<VIndex> index(vertices.size(), NO_ID);
		for (size_t f = 0; f < faces.size(); ++f) {
			if (faceOrigins[f] != NO_ID)
				continue;
			Face face = faces[f];
			for (int c = 0; c < 3; ++c) {
				VIndex& slot = index[face[c]];
				if (slot == NO_ID) {
					slot = static_cast<VIndex>(refVertices.size());
					refVertices.push_back(vertices[face[c]]);
					refBounds.push_back(bounds[face[c]]);
				}
				face[c] = slot;
			}
			refFaces.push_back(face);
		}
		staged.referenceVertices = refVertices;
		staged.referenceFaces = refFaces;
		staged.referenceMaxError = refBounds;
	}
	SimplifyResult simplified;
	Simplify(staged, &simplified);
	if (result) {
		static_cast<SimplifyResult&>(*result) = std::move(simplified);
		result->holesClosed = holesClosed;
		result->componentsRemoved = componentsRemoved;
	}
	if (!tracked) {
		ClearOrigins();
		return;
	}
	for (VIndex& origin : vertexOrigins)
		if (origin != NO_ID)
			origin = callerVertexOrigins[origin];
	for (FIndex& origin : faceOrigins)
		if (origin != NO_ID)
			origin = callerFaceOrigins[origin];
}

} // namespace halfmesh
