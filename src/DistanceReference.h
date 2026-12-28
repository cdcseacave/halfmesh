/*
* DistanceReference.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The surface the distance bound tests against, with what is asked of it alone:
// the part's own input or a surface it was given, or one that several parts
// share. Library-internal header.
#pragma once

#include "IndexUtils.h"

#include <halfmesh/Mesh.h>
#include <halfmesh/TriangleBVH.h>
#include <halfmesh/Util/Geometry.h>

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

namespace halfmesh {
namespace detail {

struct DecimatorPart;

// A surface with what the tests ask of it, all set up when it is made. "r" is a
// vertex of it, "face" one of its faces.
struct ReferenceSurface
{
	// `tolerance`, a squared distance per vertex, and `facesAt` have to outlive
	// this. `wholeFaces`: for parts with DecimatorPart::Options::wholeFaces.
	ReferenceSurface(Mesh surface, const std::vector<float>& tolerance, const FacesAtVertices& facesAt, bool wholeFaces);
	ReferenceSurface(const ReferenceSurface&) = delete;
	ReferenceSurface& operator=(const ReferenceSurface&) = delete;

	const Mesh mesh;
	const std::vector<float>& tolerance;
	const FacesAtVertices& facesAt;
	const TriangleBVH tree;
	// with `wholeFaces`, else empty: the face across each side of each face,
	// NO_ID where the side has no single face running the other way
	std::vector<uint32_t> across;
	// a piece of an edge this short is not cut further; the reach of a query; the
	// smallest tolerance above zero, squared
	float shortest{0}, reach{0}, smallest{0};
};

// One that several parts are run against at a time, each naming its vertices by
// their index here. Nothing of it changes during a run but `ownedNext`, the links
// of DecimatorPart::ownedHead, where a part writes only at the vertices its own
// faces hold.
struct SharedReference : ReferenceSurface
{
	SharedReference(Mesh surface, const std::vector<float>& tolerance, const FacesAtVertices& facesAt, bool wholeFaces, std::vector<uint32_t>& ownedNext) :
	    ReferenceSurface(std::move(surface), tolerance, facesAt, wholeFaces), ownedNext(ownedNext) {}

	std::vector<uint32_t>& ownedNext;
};

// The reference of one part: the shared one, or a surface of its own.
class DistanceReference
{
	public:
	typedef HalfMesh::Vertex Vertex;
	typedef HalfMesh::Face Face;

	// Takes the reference out of the part. One that comes without is its own:
	// `refId` and `refIndex` are then set to say so.
	explicit DistanceReference(DecimatorPart& part);
	DistanceReference(const DistanceReference&) = delete;
	DistanceReference& operator=(const DistanceReference&) = delete;

	// the part's own input; set first, as taking the surface empties the part
	const bool isInput;

	// the tolerance over a face, squared: the smallest of its three corners
	float ToleranceSq(uint32_t face) const
	{
		const Face& corners = mesh.faces[face];
		return std::min({tolerance[corners[0]], tolerance[corners[1]], tolerance[corners[2]]});
	}
	float DistanceSq(uint32_t face, const Vertex& at) const
	{
		const Face& corners = mesh.faces[face];
		return math::DistanceBetweenTriangleAndPointSquared<HalfMesh::Type>(mesh.vertices[corners[0]], mesh.vertices[corners[1]], mesh.vertices[corners[2]], at, nullptr);
	}
	// twice as long as the face is large
	Vertex Normal(uint32_t face) const
	{
		const Face& corners = mesh.faces[face];
		return (mesh.vertices[corners[1]] - mesh.vertices[corners[0]]).cross(mesh.vertices[corners[2]] - mesh.vertices[corners[0]]);
	}
	bool HasCorner(uint32_t face, uint32_t r) const
	{
		const Face& corners = mesh.faces[face];
		return corners[0] == r || corners[1] == r || corners[2] == r;
	}
	// a face with side `c` of `face`, from corner c to the next, the other way
	// round; NO_ID: none
	uint32_t Opposite(uint32_t face, int c) const;
	// Whether an edge is taken at this side of it, once for all its faces: at the
	// side that runs from its lower end, or that is the only one.
	bool IsFirstSide(uint32_t face, int c) const { return mesh.faces[face][c] <= mesh.faces[face][(c + 1) % 3] || Opposite(face, c) == math::NO_ID; }
	// whether a vertex is on an open edge: one of its neighbours shares a single
	// face with it
	bool OnOpenEdge(uint32_t r) const;
	// Whether the surface goes on under a point that is nearest to this face: the
	// point lies over the face, or beyond a side of it neither end of which is on
	// an open edge.
	bool GoesOnUnder(const Vertex& q, uint32_t face) const;
	// the nearest face within the largest tolerance, looked for from `face` on
	TriangleBVH::NearestNeighbor Nearest(const Vertex& q, uint32_t face) const { return surface.tree.NearestPoint(q, reach, face); }
	// the nearest face of all
	TriangleBVH::NearestNeighbor Nearest(const Vertex& q) const { return surface.tree.NearestPoint(q); }

	private:
	// the surface of a part that shares none, taken out of the part
	const ReferenceSurface& Own(DecimatorPart& part);

	FacesAtVertices ownFacesAt;
	std::optional<ReferenceSurface> own;
	const ReferenceSurface& surface;
	mutable std::vector<uint32_t> around; // the neighbours of a vertex, OnOpenEdge()

	public:
	const Mesh& mesh{surface.mesh};
	const std::vector<float>& tolerance{surface.tolerance};
	const FacesAtVertices& facesAt{surface.facesAt};
	const std::vector<uint32_t>& across{surface.across};
	const float shortest{surface.shortest}, reach{surface.reach}, smallest{surface.smallest};
};

} // namespace detail
} // namespace halfmesh
