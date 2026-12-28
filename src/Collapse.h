/*
* Collapse.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// One edge collapse, as the tests of the bounded kernel take it, and the faces
// it changes. Library-internal header.
#pragma once

#include <halfmesh/HalfMesh.h>

#include <array>

namespace halfmesh {
namespace detail {

// the name of a survivor that is on neither endpoint
constexpr HalfMesh::VIndex kNewVertex = math::NO_ID - 2;

// The edge v0-v1 collapsed into `at`: one end stays in place and takes the
// other, or both move.
struct Collapse
{
	typedef HalfMesh::VIndex VIndex;

	VIndex v0, v1;
	VIndex keep{math::NO_ID}; // the end that stays, NO_ID: both move
	VIndex removed{math::NO_ID}; // the other end, when one stays
	HalfMesh::Vertex at;
	VIndex source{math::NO_ID}; // the end the survivor stands exactly on, if any

	bool BothMove() const { return keep == math::NO_ID; }
	// the ends that move, NO_ID for none
	std::array<VIndex, 2> Movers() const
	{
		if (BothMove())
			return {v0, v1};
		return {removed, math::NO_ID};
	}
	// what the vertex that results is called while it is not there yet
	VIndex Survivor() const { return keep != math::NO_ID ? keep : source != math::NO_ID ? source
		                                                                                : kNewVertex; }
	// whether a face has the edge, and goes with it
	bool Removes(const HalfMesh::Face& face) const
	{
		return (face[0] == v0 || face[1] == v0 || face[2] == v0) && (face[0] == v1 || face[1] == v1 || face[2] == v1);
	}
};

// Calls visit(iF, face, mover, removed) for each face at an end that moves,
// those of the edge once. Stops and returns false when `visit` returns false.
template <typename Visit>
bool EachChangedFace(const HalfMesh& halfMesh, const Collapse& collapse, Visit&& visit)
{
	const std::array<HalfMesh::VIndex, 2> movers = collapse.Movers();
	for (const HalfMesh::VIndex mover : movers) {
		if (mover == math::NO_ID)
			continue;
		for (const HalfMesh::FIndex iF : halfMesh.VAdjacentFaces(mover)) {
			const HalfMesh::Face face = halfMesh.F(iF);
			const bool removed = collapse.Removes(face);
			if (removed && mover != movers[0])
				continue;
			if (!visit(iF, face, mover, removed))
				return false;
		}
	}
	return true;
}

} // namespace detail
} // namespace halfmesh
