/*
* Mesh.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

#pragma once

#include <halfmesh/Arrays.h>
#include <halfmesh/HalfMesh.h>
#include <halfmesh/OrientedBoundingBox.h>
#include <halfmesh/Util/Maths.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace halfmesh {

namespace detail {
struct GpuRun;
} // namespace detail

// Defines a mesh represented as a list of vertices and triangles (faces).
class Mesh
{
	public:
	typedef HalfMesh::Type Type;
	typedef HalfMesh::Vertex Vertex;
	typedef HalfMesh::VIndex VIndex;
	typedef HalfMesh::Face Face;
	typedef HalfMesh::FIndex FIndex;
	typedef HalfMesh::EIndex EIndex;
	typedef HalfMesh::HIndex HIndex;

	typedef Eigen::Matrix<Type, 2, 1> Vertex2D;

	typedef Eigen::Matrix<Type, 3, 1> Normal;
	typedef Eigen::Matrix<Type, 2, 1> TexCoord;
	// Per-face texture-blob id. uint8 to match openMVS's MVS::Mesh::TexIndex
	// byte for byte, so ConvertMesh is a straight copy in both directions.
	typedef uint8_t TexIndex;

	typedef std::vector<FIndex> VertexFaces;
	typedef Eigen::Matrix<FIndex, 3, 1> FaceFaces;

	typedef cv::Mat_<FIndex> FaceMap;

	using real = halfmesh::real;
	using Pixel = halfmesh::Pixel;
	using Image3u = halfmesh::Image3u;

	public:
	std::vector<Vertex> vertices;
	// Derived topology snapshot. After editing faces directly, call
	// InvalidateHalfMesh() before invoking any half-edge consumer.
	std::vector<Face> faces;

	// optional data
	// Per-vertex attribute: either empty, or exactly parallel to `vertices`.
	// A mutator that grows or renumbers `vertices` must do the same here --
	// duplicating the source entry on a vertex split, mirroring the swap-pop on
	// a removal, interpolating on an edge split -- or clear the array outright
	// when it has no mapping to offer (Simplify's arbitrary pair collapses).
	// ValidateInvariants() enforces this.
	std::vector<Pixel> vertexColors; // color for each vertex
	// Authored normal for each vertex, carried but never maintained: it survives
	// the operations that merely renumber vertices (duplicate/unreferenced vertex
	// removal, non-manifold repair) and is cleared by every operation that moves
	// one -- hole filling included, for the interior vertices it appends -- since
	// a normal that no longer matches its surface is worse than no normal at all.
	// Unlike faceNormals this is not a cache: nothing recomputes it, so empty
	// means "derive them yourself", not "not built yet".
	std::vector<Normal> vertexNormals;
	std::vector<Normal> faceNormals; // normal for each face
	// Absolute texture-coordinates, one per face corner (no.faces*3); the
	// per-vertex layout of ToTexCoordPerVertex() holds one per vertex instead.
	std::vector<TexCoord> faceTexcoords;
	// The texture ID of each face (of each vertex in the per-vertex layout), or
	// empty if only one blob. Capped at MAX_TEXBLOBS -- see the note on TexIndex.
	std::vector<TexIndex> faceTexblobs;
	std::vector<Image3u> texturesDiffuse; // diffuse color images, one for each texture blob (no.blobs)

	// Origin maps: either both empty (not tracked), or exactly parallel to
	// `vertices` and to the faces. TrackOrigins() starts them as the identity; from
	// then on every operation keeps them, so after any sequence of calls entry i
	// names the element of the mesh as it was at TrackOrigins() that element i is,
	// or NO_ID for an element that did not exist then.
	//  - a vertex an operation creates (a hole-fill or midpoint vertex, the vertex
	//    a decimating collapse places at a new position, a joined mesh's vertex) is
	//    NO_ID; a vertex a collapse keeps where it was keeps its origin, and so
	//    does a vertex a smoother moves;
	//  - the copy of a split vertex carries its source's origin, so an origin can
	//    appear more than once;
	//  - a face keeps its origin through the collapse of its neighbors, and the
	//    pieces of a split face carry that face's origin; a fill face is NO_ID.
	// RemeshIsotropic rebuilds the surface and stops the tracking (both cleared).
	std::vector<VIndex> vertexOrigins;
	std::vector<FIndex> faceOrigins;

	// Largest texture-blob count a mesh may carry. openMVS holds its texture
	// array as cList<Image8U3,...,TexIndex>, whose size field is that same
	// uint8, so 255 is the largest count both sides can address faithfully
	// (a 256th entry would wrap its size to 0). Valid ids are 0..254.
	static constexpr size_t MAX_TEXBLOBS = 255;
	static constexpr TexIndex MAX_TEXBLOB_ID = (TexIndex)(MAX_TEXBLOBS - 1);

	// optional tools
	std::vector<VertexFaces> vertexFaces; // list of incident faces for each vertex (in increasing order)
	HalfMesh halfMesh; // represent mesh connectivity in half-edge format for fast adjacency queries

	private:
	// suppresses SyncFacesOnPublicExit between Begin/EndHalfEdgePipeline
	bool deferFaceSync{false};

	public:
	// SyncFaces() from a const array consumer: `faces` is a snapshot derived from
	// `halfMesh`, so refreshing it does not change the mesh's logical value. The
	// single place that const_casts for it, and NOT thread-safe -- a `const Mesh&`
	// shared across threads must already be face-synced (every public method syncs
	// on exit, so this only bites inside a BeginHalfEdgePipeline scope).
	void SyncFacesConst() const { const_cast<Mesh*>(this)->SyncFaces(); }
	// drop every optional array, the origin maps included (tracking stops)
	void ReleaseOptional();
	// start (or restart) the origin maps as the identity over the current mesh
	void TrackOrigins();
	// the vertex map is the flag: a tracked mesh may have no face left
	bool TracksOrigins() const { return !vertexOrigins.empty(); }
	void ClearOrigins();
	// Per-vertex attribute bookkeeping, so every vertex remover/splitter keeps the
	// whole set parallel to `vertices` instead of naming one array at a time.
	// Positions stay with the caller: the removers need the vacated slot for their
	// own bookkeeping, and the order they do it in differs.
	// Layout of faceTexcoords / faceTexblobs, keyed by face or by vertex
	// (ToTexCoordPerVertex). A remover classifies it once, before shrinking
	// anything, and carries it through: sizes probed mid-loop misread an array
	// once a shrinking count happens to match the other layout. A tie at entry
	// goes to the primary per-face layout (V == 3F for UVs; V == F for blobs,
	// unless the UVs are per vertex, which the blobs then follow).
	enum class TexKeying : uint8_t {
		None,
		Face, // per corner for the UVs, per face for the blobs
		Vertex,
	};
	struct TexLayout
	{
		// no member initializers: `{}` value-initializes both to None, and an
		// initializer would bar `TexLayout{}` as a default argument in this class
		TexKeying uvs;
		TexKeying blobs;
	};
	TexLayout ClassifyTexLayout() const;
	// Mirror the vertices' swap-pop: move the last entry into `idx` and shrink
	// (the texture arrays too, where `tex` says they are per vertex). A half-edge
	// native op passes `{}`: it drops the texture arrays in InvalidateFaces().
	void VertexAttributesSwapPop(VIndex idx, TexLayout tex);
	// Append a copy of `source`'s entries, for a vertex split.
	void VertexAttributesAppendFrom(VIndex source);
	// Append the origin of a vertex no source vertex stands for (a fill or
	// midpoint vertex); the caller appends the attributes it interpolates.
	void VertexAttributesAppendNew();
	// point the half-edge structure's face mirror at faceOrigins while the
	// origins are tracked
	void ArmFaceMirror();
	// Drop the attributes that moving a vertex invalidates; call this from any
	// operation that relocates vertices rather than only renumbering them.
	void InvalidateVertexNormals() { vertexNormals.clear(); }
	// drop the derived face snapshot together with every face-keyed attribute;
	// called by half-edge mutators once they stop reading `faces`
	void InvalidateFaces();
	// regenerate the face snapshot from the half-edge when it is missing
	void SyncFaces();
	// Internal multi-stage processing scope: build connectivity once, defer
	// native-stage face snapshots, then harvest exactly once at End.
	void BeginHalfEdgePipeline();
	void EndHalfEdgePipeline();
	void InvalidateHalfMesh();
	bool ValidateInvariants() const;
#ifdef HALFMESH_TEST_HOOKS
	// test builds only: O(F log F) rebuild-and-compare of the live half-edge
	// structure and the face snapshot (tests/AGENTS.md)
	bool ValidateHalfMesh() const;
#endif
	// Public native methods use this at exit; it is suppressed only between
	// BeginHalfEdgePipeline and EndHalfEdgePipeline.
	void SyncFacesOnPublicExit();
	bool Empty() const
	{
		// vertices without faces are a valid mesh (every face removed), faces without vertices are not
		ASSERT(!vertices.empty() || (faces.empty() && halfMesh.Empty()));
		return vertices.empty();
	}
	bool HasTextureCoordinates() const
	{
		if (faceTexcoords.empty())
			return false; // the untextured fast path costs no face harvest
		SyncFacesConst();
		return faceTexcoords.size() == faces.size() * 3 || faceTexcoords.size() == vertices.size();
	}
	bool HasTexture() const { return HasTextureCoordinates() && !texturesDiffuse.empty(); }

	// convert a textured mesh from storing the texture coordinates per face,
	// to a new equivalent mesh storing them per vertex, duplicating any
	// vertex on the edge between texture patches
	Mesh ToTexCoordPerVertex() const;
	// UV-only variant: converts per-face-corner UVs to per-vertex layout
	// without requiring a texture image (for atlas/unwrap meshes)
	Mesh ToTexCoordPerVertexUVOnly() const;
	// split a textured mesh in multiple meshes, one per texture
	std::vector<Mesh> ToOneMeshPerTexblob() const;

	// append a copy of `other`: its vertices after this mesh's and its faces after
	// this mesh's, their indices shifted (nothing is welded: RemoveDuplicateVertices
	// merges a shared seam). An attribute survives when both meshes carry it, or
	// when this mesh is empty, and is dropped otherwise, so no array is ever left
	// partial. Texture coordinates (per corner) survive when both meshes have them
	// and both or neither have textures: the textures are concatenated and
	// `other`'s blob ids shifted past this mesh's, unless together they exceed
	// MAX_TEXBLOBS, which drops the texture. When both meshes hold a live half-edge
	// structure it is appended in place (O(V+F), no rebuild); otherwise it is
	// dropped, as are the vertex-face lists.
	void Join(const Mesh& other);
	// copy of the given faces, in that order, and of the vertices they reference,
	// in order of first reference, with every attribute: vertex colors and normals,
	// face normals, per-corner texture coordinates and the textures those faces use
	// (blob ids renumbered in order of first use; one texture left needs no ids).
	// The vertex renumbering is a dense table when the faces reference a fair share
	// of the vertices and a hash table sized to the selection otherwise, so cutting
	// many small pieces out of a large mesh does not cost O(V) each. The result holds
	// arrays only and may be non-manifold where the selection pinches a vertex.
	//  - vertexMap: if given, receives the source index of each new vertex
	Mesh SubMesh(std::span<const FIndex> faceIndices, std::vector<VIndex>* vertexMap = nullptr) const;

	// Image encoding SaveGLTF uses for the diffuse textures. tinygltf selects
	// its encoder from the image's file extension, which it derives from the
	// glTF mimeType -- so this maps directly onto that mimeType.
	enum class ImageFormat : uint8_t {
		JPG, // lossy but compact; what a textured mesh normally wants
		PNG, // lossless, several times larger
	};

	// import/export PLY/GLTF/OBJ mesh
	// Load and Save dispatch on the file extension: .ply -> PLY, .glb/.gltf ->
	// glTF, .obj -> OBJ (Load reads any other extension as PLY)
	//
	// Coordinate frame. halfmesh is z-up in memory, everywhere, always. glTF is
	// y-up by specification, so the conversion happens at the glTF boundary and
	// nowhere else: SaveGLTF writes z-up vertices and declares the z-up -> y-up
	// rotation as a matrix on the root node; LoadGLTF flattens the node
	// hierarchy and then undoes it. Save -> Load is bit-exact (both matrices
	// are signed permutations, so the product is exactly the identity), and
	// viewers still show the model upright because the rotation is in the file.
	// PLY has no such convention and is read and written raw, in halfmesh's
	// frame. The conversion is fixed, not a parameter -- a knob would let the
	// two sides be configured into disagreement, which is the defect this
	// contract replaced. A y-up glTF from any exporter therefore lands in the
	// library's frame correctly; a glTF carrying z-up data under an identity
	// node (non-conformant, but some writers emit it) loads rotated.
	bool Load(const std::string& fileName);
	bool LoadPLY(const std::string& fileName);
	bool LoadGLTF(const std::string& fileName);
	bool Save(const std::string& fileName, bool binary = true) const;
	bool SavePLY(const std::string& fileName, bool binary = true) const;
	// imageFormat and embedImages apply only to the diffuse textures. Embedded
	// images ride inside the file as base64 data URIs, which is the only
	// self-contained option; otherwise they are written beside `fileName` as
	// <stem>_diffuse<NN>.<ext> and referenced by relative URI.
	bool SaveGLTF(const std::string& fileName, bool binary = true,
	              ImageFormat imageFormat = ImageFormat::JPG, bool embedImages = true) const;
	// Wavefront OBJ, read in streamed blocks parsed in parallel, with exact
	// (correctly rounded) float parsing. Reads v (with the x y z r g b color
	// extension, in 0..1 or 0..255), vt, vn and f in every index form (v, v/vt,
	// v//vn, v/vt/vn; negative = relative), polygons (a quad is split along the
	// diagonal that keeps both halves facing the polygon's way, the shorter one
	// when both do; larger polygons are ear-clipped in their best-fit plane), line
	// continuations, usemtl, and mtllib with Kd and map_Kd (options skipped, paths
	// may hold spaces). Once any material the faces use has a map, each of those
	// materials becomes one texture blob: its image, or a 1x1 image of its Kd when
	// it has no map or the image does not load, so every face keeps its color; a
	// face without vt then samples the middle of its texture. Without any map the
	// UVs load alone (normalized, as an atlas has them) when every face has them.
	// A vertex whose corners reference different vn takes their normalized mean;
	// colors and normals load only when every vertex / corner carries them.
	// Points, lines, groups and smoothing groups are ignored; a malformed line or
	// an index out of range fails the load.
	bool LoadOBJ(const std::string& fileName);
	// OBJ in the shortest decimal text that reads back to the same float, so
	// positions, normals and normalized UVs round-trip bit-exact; colors as
	// x y z r g b; one vt per distinct UV of a vertex; one usemtl group per texture
	// blob, the textures written beside the file as <stem>_material_NN_map_Kd.<ext>
	// and listed in <stem>.mtl. Formatted in parallel blocks.
	bool SaveOBJ(const std::string& fileName, ImageFormat imageFormat = ImageFormat::JPG) const;
	bool ExportSeamEdges(std::vector<std::pair<VIndex, VIndex>> seamEdges, const std::string& fileName, bool binary = true) const;
	bool ExportSeamEdges(const std::string& fileName, bool binary = true) const;

	// compute normal for the given face (not normalized)
	static Normal ComputeTriangleNormal(const Vertex& x0, const Vertex& x1, const Vertex& x2)
	{
		return (x1 - x0).cross(x2 - x0);
	}
	Normal ComputeFaceNormal(const Face& face) const
	{
		return ComputeTriangleNormal(vertices[face[0]], vertices[face[1]], vertices[face[2]]);
	}
	Normal ComputeFaceNormal(FIndex idxFace) const
	{
		SyncFacesConst();
		return ComputeFaceNormal(faces[idxFace]);
	}
	// compute normal for all faces
	void ComputeFaceNormals();
	// smoothen the face normals
	//  - maxAngle: maximum angle between neighbor normals that is allowed to be take into consideration (in degrees)
	//  - currentNormalWeight: weight to use for current normal value when averaging with neighbor normals (0..1]
	//  - iterations: number of times to repeat the smoothening process
	void ComputeSmoothFaceNormals(float maxAngle = 25.f, float currentNormalWeight = 0.3f, unsigned iterations = 5);
	// compute normal for all vertices from the face normals
	std::vector<Normal> ComputeVertexNormals();
	// compute area for a triangle defined by three 2D points
	static Type ComputeTriangleDoubleArea2D(const Vertex2D& x0, const Vertex2D& x1, const Vertex2D& x2)
	{
		const Vertex2D x01(x1 - x0);
		const Vertex2D x02(x2 - x0);
		return x02.x() * x01.y() - x02.y() * x01.x();
	}
	// compute the double area for the given face
	static Type ComputeTriangleDoubleArea(const Vertex& x0, const Vertex& x1, const Vertex& x2)
	{
		return ((x1 - x0).cross(x2 - x0)).norm();
	}
	Type ComputeFaceDoubleArea(const Face& face) const
	{
		return ComputeTriangleDoubleArea(vertices[face[0]], vertices[face[1]], vertices[face[2]]);
	}
	Type ComputeFaceDoubleArea(FIndex idxFace) const
	{
		SyncFacesConst();
		return ComputeFaceDoubleArea(faces[idxFace]);
	}
	// compute area for all faces
	real ComputeArea() const;
	// compute area for the given face indices
	real ComputeArea(const std::vector<FIndex>&) const;
	// mean length over the mesh's undirected edges, each counted once (0 if the
	// mesh has no edge); builds the half-edge structure if it is not current,
	// which repairs non-manifold input (see ListHalfEdges)
	Type ComputeMeanEdgeLength();
	// compute the axis-aligned bounding box of the mesh vertices
	Eigen::AlignedBox<Type, 3> ComputeAABBox() const;
	// true if every edge is shared by exactly two faces that traverse it in
	// opposite directions: the surface is closed, edge-manifold and consistently
	// oriented, so it bounds a volume (ComputeVolume is exact, inside and outside
	// are defined). Two shells touching at a vertex qualify; a boundary edge, an
	// edge shared by three or more faces, two faces winding an edge the same way or
	// a face repeating a vertex do not. Unreferenced vertices are ignored and an
	// empty mesh is not watertight. Read-only: on the arrays it buckets the directed
	// edges by their smaller endpoint (O(F), no hashing), on a live half-edge
	// structure it looks for a border half-edge.
	bool IsWatertight() const;
	// signed volume enclosed by the surface, by the divergence theorem: the sum of
	// the tetrahedra the faces span with a reference point. Exact for a watertight
	// surface, where the reference point drops out: positive when the faces wind
	// counter-clockwise seen from outside, and a region a self-intersecting or
	// nested surface winds around k times counts k times. The reference point is
	// the bounding-box center and the sum runs in double over fixed blocks, so a
	// mesh far from the origin (geo-referenced coordinates) loses no digits to
	// cancellation and the result does not depend on the thread count. On an open
	// surface the result depends on that point: measure against a plane instead.
	real ComputeVolume() const;
	// volume between the surface and a plane (unit normal), measured along the
	// normal: every face contributes the prism between it and its projection onto
	// the plane, signed by the side it faces, and a face crossing the plane is split
	// on it. `above` sums the parts on the side the normal points to, `below` the
	// rest. For a watertight surface above + below is the enclosed volume whatever
	// the plane, each term the part on its side. For an open surface whose boundary
	// lies on the plane (a stockpile on its ground, a terrain over a datum) it is
	// the volume the surface closes against the plane, or with a boundary off the
	// plane, the volume closed by walls dropped along the normal; there `above` is
	// the fill and -`below` the cut, a pit below the plane counting negative.
	typedef Eigen::Hyperplane<real, 3> Plane;
	struct PlaneVolume
	{
		real above{0};
		real below{0};
	};
	PlaneVolume ComputeVolume(const Plane& plane) const;
	// area-uniform random sampling of the surface (Turk, "Generating random points
	// in triangles", Graphics Gems 1990): each face gets floor(area*density) points
	// plus one more with the probability of the fraction left, each uniform in the
	// triangle; `colors`, if given and the mesh is textured, receives each point's
	// bilinear texture color. Deterministic for a given seed (std::mt19937).
	void SamplePoints(double density, uint32_t seed, std::vector<Vertex>& points, std::vector<Pixel>* colors = nullptr) const;

	// enumerate the array of triangles incident to each vertex;
	// the list of faces per vertex is stored in increasing index order
	void ListVertexFaces();
#ifdef HALFMESH_TEST_HOOKS
	// check that vertex-faces are correct (test builds only)
	bool ValidateVertexFaces();
#endif
	// initialize the half-edge structure to represent the mesh surface.
	// Non-manifold input is detected (the manifold-only build fails cleanly)
	// and auto-repaired via ListHalfEdgesSafe with a logged warning — a
	// MUTATION of the mesh that moves no vertex and keeps the order of what
	// stays: faces that repeat an index and duplicate faces are dropped, every
	// further fan of a non-manifold vertex gets a copy of it at the same
	// position, appended after the existing vertices, and unreferenced vertices
	// are dropped (the build cannot hold them). Without unreferenced vertices,
	// input vertex i is still vertex i. Every half-edge consumer (Simplify,
	// RemeshIsotropic, CloseHoles, SegmentCharts, ...) therefore operates on,
	// and returns, the manifoldized mesh: identity/clamped calls on
	// non-manifold input return that repaired mesh, not the raw input. Call
	// BuildHalfEdges() first to refuse such input instead; TrackOrigins() first
	// to learn what the repair did.
	void ListHalfEdges();
	// build the half-edge structure only if the mesh is manifold as indexed:
	// returns false, with the mesh untouched and no structure, when it would
	// need the repair above. True also when the structure already exists.
	bool BuildHalfEdges();
	// initialize the half-edge structure to represent the mesh surface
	// for the general case in which the mesh might be non-manifold: runs
	// Repair without its weld (so coincident copies of an earlier split stay
	// apart), then builds the half-edge structure
	void ListHalfEdgesSafe();
	// cheap O(faces) test for EDGE-manifoldness (no self-edge faces,
	// no directed-edge duplicated, no edge shared by more than two faces).
	// Necessary but NOT sufficient for the manifold-only half-edge build:
	// HalfMesh::Build additionally rejects non-manifold VERTICES (bow-ties —
	// two face fans glued at one vertex; see the single-fan walk in
	// src/HalfMesh.cpp). E.g. {(0,1,2),(0,3,4)} passes this test yet fails
	// Build. NOT called by ListHalfEdges (which detects non-manifoldness
	// inline) so it never penalizes building a known-manifold mesh
	bool IsManifold() const;
	// extract the list of faces per texture patch from the texture coordinates array;
	// return the number of texture patches
	uint32_t ListTexPatchFaces(std::vector<uint32_t>& facePatchIds) const;

	// find the adjacent vertices to the given vertex (first ring)
	std::vector<VIndex> VAdjacentVertices(VIndex) const;
	// find the vertex position in the given face, or
	// negative if face does not contain the vertex
	VIndex FVertexIdx(FIndex, VIndex) const;
	// fetch the requested face vertex by value
	VIndex FVertex(FIndex iF, VIndex iV) const
	{
		SyncFacesConst();
		const uint32_t idx(FVertexIdx(iF, iV));
		ASSERT(idx != math::NO_ID);
		return faces[iF][idx];
	}
	VIndex& FVertex(FIndex iF, VIndex iV)
	{
		SyncFaces();
		const uint32_t idx(FVertexIdx(iF, iV));
		ASSERT(idx != math::NO_ID);
		return faces[iF][idx];
	}
	// check if the two faces have the same exactly the same vertices
	bool FSameVertices(FIndex, FIndex) const;
	// get the edge orientation in the given face:
	// false - backward, true - forward
	bool FEdgeOrientation(FIndex, VIndex, VIndex) const;
	// find the adjacent face to given face edge, or
	// NO_ID if no adjacent faces exist OR more than one adjacent face exist OR have opposite orientations
	FIndex FEdgeAdjacentFace(FIndex, VIndex, VIndex) const;
	// normalize texture coordinates
	std::vector<TexCoord> FTexcoordsNormalize() const;
	// normalize and flip Y axis texture coordinates
	std::vector<TexCoord> FTexcoordsNormalizeFlipY() const;
	// unnormalize texture coordinates
	std::vector<TexCoord> FTexcoordsUnNormalize() const;
	// unnormalize and flip Y axis texture coordinates
	std::vector<TexCoord> FTexcoordsUnNormalizeFlipY() const;
	// get the texture blob of the given face (of the given vertex in the per-vertex layout)
	TexIndex FTexblob(FIndex i) const
	{
		ASSERT(HasTextureCoordinates());
		return faceTexblobs.empty() ? 0 : faceTexblobs[i];
	}
	// collapse the given edge, remove it, remove one of its vertices, and remove both adjacent faces
	void ECollapse(EIndex);

	// remove unreferenced vertices; the public name dispatches by representation
	VIndex RemoveUnreferencedVertices();
	VIndex RemoveUnreferencedVerticesArrays();
	VIndex RemoveUnreferencedVerticesHalfEdge();
	// merge spatially-coincident vertices into one and remap the faces to the
	// surviving representative (per-corner faceTexcoords are unaffected;
	// per-vertex colors are remapped).  This recovers shared connectivity from
	// formats that split/duplicate vertices at seams (e.g. glTF stores textured
	// meshes unwelded, one disconnected sub-mesh per texture).
	//  - epsilon == 0: exact bit-match, -0 == +0 (glTF/seam duplicates are bit-identical)
	//  - epsilon  > 0: snap to a grid of this cell size before matching
	// faces that collapse to a repeated vertex are NOT removed here; follow with
	// RemoveDegenerateFaces().  returns the number of vertices removed.
	VIndex RemoveDuplicateVertices(Type epsilon = 0);
	// remove specified vertices along with all faces referencing them
	// (require vertexFaces). Pass updateLists=false to SKIP the face
	// removal: only the swapped-in last vertex's faces are re-indexed, and
	// faces referencing the REMOVED vertices are left untouched -- a fast
	// path for callers that remove those faces themselves.
	void RemoveVertices(std::vector<VIndex>&, bool updateLists = true);
	// remove the selected vertices and their incident faces, then fill only the
	// closed boundary loops created by that removal using Liepa triangulation.
	// The patch is not refined, so no vertex is added: this path decimates, and
	// the vertex count is guaranteed to shrink. Pre-existing holes are never
	// filled; a removed region touching an existing boundary remains open, and
	// so does a created loop that outlines its own connected component (the
	// CloseHoles rule: removing a tetrahedron's apex leaves its base triangle).
	// Regions meeting at a single vertex are filled as in CloseHoles, with the
	// split vertex welded back. Returns the number of newly created holes filled.
	unsigned RemoveVerticesAndFill(std::vector<VIndex>);
	// remove duplicate faces (referencing the same vertices)
	//  - removeBothFaces: it is recommended that the input mesh to be manifold
	//                       and so the duplicated faces can only be isolated from
	//                       the rest of the mesh and can be both removed
	// unreferenced vertices can be created,
	// so should be followed by RemoveUnreferencedVertices()
	FIndex RemoveDuplicateFaces(bool removeBothFaces = true);
	// remove degenerate faces (with one or more identical vertices,
	// or very close vertices - disabled if thArea == 0)
	// The public name dispatches by representation. The array arm keeps the
	// ingest-compatible welding behavior and can create unreferenced or
	// non-manifold topology; the half-edge arm applies only validity-preserving
	// cap flips/collapses, so its removed count can differ.
	FIndex RemoveDegenerateFaces(Type thArea = 1e-5f);
	FIndex RemoveDegenerateFacesArrays(Type thArea = 1e-5f);
	FIndex RemoveDegenerateFacesHalfEdge(Type thArea = 1e-5f);
	// removing zero-area-faces can generate some new zero-area-faces,
	// so iterate till no zero-area faces are encountered or max number of iterations is reached
	FIndex RemoveDegenerateFaces(unsigned maxIterations, Type thArea = 1e-5f);
	// remove specified faces
	// (require vertexFaces if updateLists)
	void RemoveFaces(std::vector<FIndex>&, bool updateLists = false);
	// remove specified faces through the live half-edge representation while
	// preserving manifold connectivity
	void RemoveFacesHalfEdge(std::vector<FIndex>&);

	private:
	bool RemoveFacesHalfEdgeImpl(std::vector<FIndex>&, std::vector<VIndex>& removedVerts, std::vector<VIndex>& splitSrcVerts);
	// Repair that also hands out, per vertex of the repaired mesh, the vertex of
	// the mesh before the call it is or copies (left empty when nothing changed)
	unsigned RepairImpl(const RepairParams&, RepairStats*, std::vector<VIndex>* vertexSources);
	// ListHalfEdges for an operation taking a per-vertex argument: the same build
	// and implicit repair, which also reports the sources (see RepairImpl)
	void ListHalfEdges(std::vector<VIndex>& vertexSources);
	// RemoveFaces with the texture layout its caller classified before shrinking
	void RemoveFacesImpl(std::vector<FIndex>&, bool updateLists, TexLayout tex);

	public:
	// removes all faces outside the given oriented bounding-box
	unsigned RemoveFacesOutside(const halfmesh::OBB&);

	typedef halfmesh::RepairParams RepairParams;
	typedef halfmesh::RepairStats RepairStats;
	// make the mesh fit for the half-edge build without moving a vertex: weld
	// coincident vertices, drop faces that repeat an index and duplicate faces,
	// give every fan of a non-manifold vertex its own copy AT THE SAME POSITION and
	// drop unreferenced vertices; every step can be switched off (RepairParams).
	// Surviving vertices and faces keep their relative order, the copies are
	// appended after all surviving vertices, and nothing moves unless
	// params.displace asks for it. Every attribute follows, and so do the origin
	// maps. Runs on the arrays, in parallel, and gives the same result for any
	// thread count; the half-edge structure is dropped when anything changed.
	// Coincident copies are separate vertices: welding the result by position
	// (RemoveDuplicateVertices, a file format that welds) makes it non-manifold
	// again.
	// return the number of copies appended
	unsigned Repair(const RepairParams& params = {}, RepairStats* stats = nullptr);

	// find all non-manifold edges and vertices and fix topology to manifold
	// by duplicating the non-manifold vertices; assigning the new vertex to
	// the smallest connected set of faces; the mesh should be free of
	// duplicate vertices and degenerate faces;
	//  - thMoveDuplicate: displace duplicate vertices with a percentage of
	//      the average vector from the non manifold vertex to the barycenter
	//      of the incident faces (0 - duplicate only)
	//  - duplicatedVertices: return the indices of the duplicated vertices
	// split copies inherit the source's per-vertex attributes; moving vertices
	// (thMoveDuplicate > 0) clears faceNormals and vertexNormals
	// return number of fixes performed
	unsigned FixNonManifold(float thMoveDuplicate = 0.01f, std::vector<VIndex>* duplicatedVertices = NULL);

	// clean the mesh by removing small components
	//  - minComponentSize: remove components with less number of faces
	unsigned RemoveSmallComponents(unsigned minComponentSize);

	// Which components RemoveSmallComponents takes: those below EVERY limit that
	// is set (a limit of 0 is not set, and with none set nothing is removed).
	struct ComponentParams
	{
		unsigned minFaces{0}; // fewer faces than this
		real minArea{0}; // less surface area than this, in squared world units
		// per-vertex mask, empty or one entry per vertex of the mesh as passed in:
		// a component touching a set vertex stays whatever its size
		std::span<const uint8_t> keep;
	};
	// same removal under the limits of `params`; a wrong-sized mask is refused with
	// a warning and the mesh is left untouched
	// return the number of components removed
	unsigned RemoveSmallComponents(const ComponentParams& params);

	// remove faces containing an edge longer than percentile95(edgeLength)*factor
	// (factor <= 0 disables); return number of faces removed
	FIndex RemoveLongEdgeFaces(float factor);

	// remove faces whose longest edge exceeds factor x the local edge scale:
	// a vertex's scale is the median length of the edges inside its k-ring
	// (every edge with at least one endpoint at BFS depth < rings from the vertex),
	// a face's scale is the largest of its three vertex scales, so a surface that
	// merely gets sparser survives while a face that spans between denser regions
	// does not (factor <= 0 disables, rings 0 counts as 1; the per-vertex cost grows
	// with the k-ring size, so keep rings small; the default of 3 is measured on
	// Delaunay graph-cut surfaces, where the 1-ring median is inflated by the very
	// long edges the filter should catch); return number of faces removed
	FIndex RemoveLongEdgeFacesLocal(float factor, unsigned rings = 3);

	// remove faces that cap a cavity: a long-edged face (longest edge > factor x the
	// median longest edge over all faces) with mesh surface close behind or in front
	// of it along its normal spans occluded space (a lid across an open box, a sheet
	// under a chassis), whereas a real surface that is merely sampled coarsely has
	// nothing behind it. Probe points are placed on both sides of the centroid at
	// 0.5, 1, 2, ..., reach x the longest edge (farther out, once a probe's radius
	// passes 4 edges, every half radius); the face is capped when the surface
	// nearest to some probe lies within cone x that probe's distance (a cone around
	// the normal, so a hole in the surface behind does not hide it). Edge length alone
	// cannot tell the two apart; this test does (factor, reach or cone <= 0 disables;
	// cone must stay below 1, as the face's own plane is exactly one probe distance
	// away, and a cone >= 1 or a non-finite parameter is refused with a warning; the
	// defaults are measured on Delaunay graph-cut surfaces); return number of faces
	// removed
	FIndex RemoveLongEdgeFacesCapped(float factor = 2.f, float reach = 4.f, float cone = 0.35f);

	// remove connected components whose bounding-box diagonal is shorter than
	// percentile55(edgeLength)*factor (factor <= 0 disables); return number of faces removed
	FIndex RemoveSpuriousComponents(float factor = 2.f);

	// remove spike/needle vertices: a vertex incident to at most one face is not
	// part of a surface, it is either isolated or the tip of a dangling triangle.
	// Dropping such a vertex takes its incident face with it, which can starve a
	// neighbour down to a single face, so the sweep repeats until the mesh is
	// stable or maxIterations rounds have run.
	// The public name dispatches by representation. RemoveSpikesArrays keeps the
	// soup-compatible array behavior and happens to preserve face attributes;
	// RemoveSpikesHalfEdge keeps live connectivity and drops face attributes by
	// the processing policy.
	// return number of vertices removed
	unsigned RemoveSpikes(unsigned maxIterations = 100);
	unsigned RemoveSpikesArrays(unsigned maxIterations = 100);
	unsigned RemoveSpikesHalfEdge(unsigned maxIterations = 100);

	// implement edge collapse mesh simplification approximating the error
	// locally for each vertex using a quadric representation;
	// the fast implementation iterates over all faces and removing
	// those with a low error, increasing the threshold for each iteration
	// until the desired face number is reached;
	//  - decimateRatio : desired face count of the simplified mesh, interpreted
	//      by magnitude: a value in (0,1) is a fraction of the input face count
	//      (0.5 -> keep half); a value > 1 is an absolute target face count
	//      (e.g. 300000 -> ~300k faces, clamped to the input count); exactly 1
	//      disables ratio/count decimation (identity), as used with minEdgeLength
	//  - minEdgeLength : desired minimum edge length of the simplified mesh (0 - disabled);
	//      decimateRatio and minEdgeLength are exclusive, only one can be defined
	//  - aggressiveness : multiplier used to increase the threshold between
	//      consecutive iterations; use smaller rate for higher quality;
	//      recommended value in [5..8] range (default 7, 0 - disabled).
	//      0 (the default) runs the exact priority-queue variant instead; on
	//      adversarial input the threshold variant can stop FARTHER from the
	//      target than the exact one (measured on a needle-fused CAD assembly)
	//  - vertexMaxError : optional per-vertex bound on the collapse error, a SQUARED
	//      distance, IN/OUT over any contiguous float buffer (a std::vector or
	//      std::array binds directly, a raw, Eigen or numpy buffer as {data, size};
	//      empty = no bound). Exact mode only (aggressiveness 0).
	//      In: one entry per vertex of the mesh as passed in (a wrong-sized buffer,
	//      or one combined with minEdgeLength/aggressiveness, is refused with a
	//      warning and the decimation runs unbounded). Out: the first vertices.size()
	//      entries hold each survivor's bound (the smaller bound of everything merged
	//      into it); when the implicit repair left more vertices than the buffer
	//      holds, the bounds past its end are not returned (warning). This is
	//      Simplify(SimplifyParams) with the bound and the target, see there.
	//      An edge collapses only while the mean squared distance of its new point
	//      to the planes its merged quadric accumulated (the QEM error over the
	//      quadric's plane weight) is at most the smaller bound of its two endpoints;
	//      the queue still orders by the raw QEM error. A bound of zero or less LOCKS
	//      its vertex; NaN locks it too. With
	//      decimateRatio == 1 the decimation runs until no edge passes its bound; with
	//      a face target it stops at whichever comes first (no shortfall warning then).
	//      Being per vertex is what makes a tolerance stated in image pixels
	//      expressible: (tolerance * footprint_v)^2, far vertices tolerating a larger
	//      world error than near ones.
	// An empty mesh and the identity call (decimateRatio == 1, no minEdgeLength)
	// are no-ops. Non-manifold input is first auto-repaired to manifold by the
	// half-edge build (geometry-preserving, warning logged — see
	// ListHalfEdges), so identity-equivalent and clamped absolute targets
	// return the manifoldized mesh. Decimation preserves manifold topology:
	// edges whose collapse would break it are skipped, so meshes fused by
	// needle/T-junction triangles have a reachable floor above the requested
	// target (a warning is logged); genus and boundary loops bound that floor
	// from below at extreme targets.
	// For such input run RemoveDegenerateFaces(1e-5f) + RemoveUnreferencedVertices()
	// + FixNonManifold() first — it dissolves the phantom 3-cycles that block
	// collapses (measured: target reached at +3% area vs +50% at the raw floor).
	void Simplify(float decimateRatio, float minEdgeLength = 0.f, float aggressiveness = 0.f);
	void Simplify(float decimateRatio, float minEdgeLength, float aggressiveness, std::span<float> vertexMaxError);

	// Bounded and locked decimation. Every per-vertex argument is either empty or
	// holds one entry per vertex of the mesh AS PASSED IN: when the mesh needs the
	// implicit repair (see ListHalfEdges), the copies it appends take the entries
	// of their sources. A wrong-sized argument is refused with a warning and the
	// mesh is left untouched.
	typedef halfmesh::SimplifyParams SimplifyParams; // see Arrays.h
	struct SimplifyResult
	{
		// each surviving vertex's bound: the smallest among its own and those of
		// the vertices that merged onto it, also for a vertex a mask locked. Empty
		// when the call ran without a bound.
		std::vector<float> vertexMaxError;
		// with a bound: the error spent at each surviving vertex, a squared
		// distance. Under the quadric bound, pass it as
		// SimplifyParams::vertexError to a later pass; under the distance bound it
		// is no input to one, and may exceed vertexMaxError of its vertex. See
		// SimplifyArraysResult.
		std::vector<float> vertexError;
		// ErrorBound::Distance: the largest ratio of a distance, measured or
		// bounded from above, to the tolerance at its place, never above 1
		float maxError{0};
	};
	// Array-native (SimplifyArrays): the faces are harvested, decimated over
	// arrays and the half-edge structure is left empty. Vertex colors and normals
	// and the face attributes are dropped; the origin maps follow.
	// With no bound and no lock this is Simplify(params.target); with locks alone
	// the target is the stopping rule, and target == 1 is then the identity.
	// ErrorBound::Distance and vertexError need a bound, and exclude each other.
	// A reference needs all three of its arrays, one finite bound per reference
	// vertex with one of them positive, every face index inside the vertices and
	// the distance bound. Anything else is refused with a warning.
	void Simplify(const SimplifyParams& params, SimplifyResult* result = nullptr);

	// fill every hole (boundary loop) spanned by at most maxHoleEdges edges,
	// smallest first, by Liepa minimum-weight triangulation followed by refining
	// and fairing the patch, which appends interior vertices to match the
	// surrounding density. Loops that repeat a vertex are not triangulable and
	// are skipped, and so is a loop that outlines its own connected component
	// (vector area >= 3/4 of the component's area: an isolated triangle, a flat
	// fragment), whose fill would lay a copy of the component back to back on it;
	// by the same rule a large hole in a thin washer and the missing side of a
	// shallow shell stay open, whatever maxHoleEdges. A loop that passes twice
	// through one point (holes meeting at a vertex that a native removal split
	// into coincident copies) is filled lobe by lobe and the copies are welded
	// back into one vertex; each weld moves the last vertex into the freed slot.
	// Copies are matched by position, so vertices left unwelded there weld too.
	// Filling invalidates the texture attributes (the new faces have no authored
	// UVs), so they are cleared.
	//  - maxHoleEdges: largest hole to fill, in boundary edges (0 is a no-op)
	//  - holesFaces: optionally receives the new face indices, per successfully
	//      filled hole; each list is the contiguous FAdd append range and remains
	//      valid after the public-exit SyncFaces
	// return the number of holes closed
	unsigned CloseHoles(unsigned maxHoleEdges = 30, std::vector<std::vector<FIndex>>* holesFaces = NULL);

	// Which holes CloseHoles fills, and how. A hole stays open when ANY limit
	// that is set is exceeded; a limit of 0 is not set, so the default fills every
	// hole the rules above do not leave open.
	struct CloseHolesParams
	{
		unsigned maxHoleEdges{0}; // boundary edges of the loop
		Type maxPerimeter{0}; // length of the rim, in world units
		Type maxDiameter{0}; // distance of the two rim vertices furthest apart, in world units
		// per-vertex masks, empty or one entry per vertex of the mesh as passed in
		// (when the mesh needs the implicit repair, see ListHalfEdges, a copy of a
		// split vertex takes its source's entry):
		// a loop with any rim vertex set in `exclude` stays open
		std::span<const uint8_t> exclude;
		// a loop is filled only if every rim vertex is set in `only`
		std::span<const uint8_t> only;
		enum class Fill : uint8_t {
			Triangulate, // minimum-weight triangulation of the rim: no vertex added
			Refine, // and remeshed to the surrounding density
			RefineAndFair // and the added vertices faired
		};
		Fill fill{Fill::RefineAndFair};
		// worker threads, 0 = all; the result does not depend on it
		unsigned threads{0};
	};
	// what each closed hole became, entry i of both lists being the same hole
	struct CloseHolesResult
	{
		std::vector<std::vector<FIndex>> faces; // the faces added
		// the rim, as vertex indices of the returned mesh, in loop order: a fill
		// face on the rim traverses rim[k] -> rim[k + 1]. A point the loop passes
		// twice (see above) is listed at each pass.
		std::vector<std::vector<VIndex>> rims;
	};
	// CloseHoles under `params`; a wrong-sized mask is refused with a warning and
	// the mesh is left untouched
	// return the number of holes closed
	unsigned CloseHoles(const CloseHolesParams& params, CloseHolesResult* result = nullptr);

	// The post-process of one piece of a larger mesh (a tile, or the strip around
	// a cut) in one call: Repair, CloseHoles, RemoveSmallComponents and the
	// bounded Simplify, in that order, with one half-edge build for the two
	// stages that need it. Every per-vertex argument of every stage is empty or
	// holds one entry per vertex of the mesh AS PASSED IN and follows the vertices
	// through the stages. A vertex a hole fill adds takes the smallest positive
	// bound of its hole's rim (none: it is locked) and no mask.
	struct PieceParams
	{
		// Not welding by default (the constructor): vertices that a weld merges
		// keep the per-vertex entries of the first of them only, which can drop
		// a lock or a mask. Weld first, with Repair, where the input needs it.
		PieceParams() { repair.weldVertices = false; }
		RepairParams repair;
		bool closeHoles{true};
		CloseHolesParams holes;
		ComponentParams components; // no limit set: no component is removed
		SimplifyParams simplify;
	};
	struct PieceResult : SimplifyResult
	{
		unsigned holesClosed{0};
		unsigned componentsRemoved{0};
	};
	// The origin maps, when tracked, follow as through the four calls. Arguments
	// that Simplify(params) refuses, or a wrong-sized one of the other steps,
	// are refused with a warning and the mesh is left untouched.
	// To finish a seam (a strip of decimated pieces welded along their cut):
	// holes.only = the vertices that are not held by the rest of the mesh,
	// simplify.locked = the held ones. Under the distance bound the reference is
	// the pieces' input around the cut, which the fill of a hole closed here
	// joins; under the quadric bound simplify.vertexError is what the pieces'
	// own passes spent (SimplifyResult::vertexError).
	void DecimatePiece(const PieceParams& params, PieceResult* result = nullptr);

	// What DecimatePieceOnGpu leaves, as in SimplifyResult: rows in the memory of
	// the GPU, each freed with its last owner. NO_ID in an origin map: a vertex at a
	// new place, a face that closes a hole.
	struct GpuPieceResult
	{
		std::size_t numVertices{0}, numFaces{0};
		std::shared_ptr<Vertex> vertices;
		std::shared_ptr<Face> faces;
		std::shared_ptr<VIndex> vertexOrigins;
		std::shared_ptr<FIndex> faceOrigins;
		std::shared_ptr<float> vertexMaxError;
		std::shared_ptr<float> vertexError;
		float maxError{0};
		unsigned holesClosed{0};
		unsigned componentsRemoved{0};
	};
	// DecimatePiece with SimplifyDevice::Gpu for a mesh that is in the memory of a GPU:
	// neither it nor the result passes through the host. Every span, those in `params`
	// included, is device memory of one GPU, which runs the call. They are read on its
	// default stream: work that still writes them must be on it too, or done. Throws
	// std::invalid_argument where DecimatePiece refuses, and std::runtime_error when
	// the GPU fails or has no memory left. DecimatePiece repairs whatever
	// params.simplify.repair says; here false refuses a mesh that needs a repair.
	static GpuPieceResult DecimatePieceOnGpu(std::span<const Vertex> vertices, std::span<const Face> faces, const PieceParams& params);

	private:
	// whether `params` can be used on this mesh; warns otherwise
	bool Accepts(const SimplifyParams& params, const char* caller) const;
	// puts what the decimation of this mesh left in its place
	void TakeDecimated(SimplifyArraysResult& decimated, SimplifyResult* result);
	// `componentAreas`: per vertex on a rim, where the faces here are not all
	unsigned CloseHolesImpl(const CloseHolesParams&, std::vector<std::vector<FIndex>>* holesFaces,
	                        std::vector<std::vector<VIndex>>* rims, std::span<const double> componentAreas = {});
	friend struct detail::GpuRun; // DecimatePiece on the GPU (src/GpuRun.h)

	public:
	// smooth the vertex positions in place using HC Laplacian smoothing:
	// "Improved Laplacian Smoothing of Noisy Surface Meshes", Vollmer, Mencl
	// and Mueller, EUROGRAPHICS 1999 — a uniform-Laplacian step followed by a
	// correction pass that pushes each vertex back toward its previous
	// position, largely avoiding the shrinkage of plain Laplacian smoothing.
	// Builds/refreshes the half-edge structure (like RemeshIsotropic, including
	// its repair of non-manifold input, which may weld/remove/add and remap
	// vertices — e.g. unreferenced vertices are removed, bow-tie vertices are
	// split); lockedVertices must index the POST-repair mesh (on manifold-clean
	// input, indices are unchanged). On manifold-clean input, faces, texture
	// coordinates and all other attributes are left untouched. Cached face
	// normals are invalidated by smoothing (vertex motion alone can't be
	// detected by their size-based freshness check).
	//  - iterations: number of smoothing steps (<= 0 is a no-op)
	//  - lockedVertices: optional per-vertex mask (size == vertices.size());
	//      true = the vertex position is held fixed, though it still
	//      contributes to its neighbors' averages
	void SmoothHCLaplacian(int iterations = 1, const std::vector<bool>* lockedVertices = NULL);

	// smooth the vertex positions in place using Taubin lambda|mu smoothing:
	// "A Signal Processing Approach To Fair Surface Design", Taubin, SIGGRAPH
	// 1995 — each iteration applies a uniform-Laplacian shrink step (lambda > 0)
	// followed by a slightly stronger inflate step (mu < -lambda), acting as a
	// band-pass filter: high-frequency noise is removed while the low-frequency
	// shape (and thus volume) is preserved. Compared to SmoothHCLaplacian it
	// smooths far more aggressively at ~zero shrinkage for the same
	// per-iteration cost, but needs more iterations (typically 10-100; its
	// low-frequency gain is slightly above 1 by design, so very long runs
	// slowly inflate — ~1%/100 iterations measured).
	// Border vertices are smoothed along the boundary curve only: their average
	// is seeded with the vertex itself and uses just the border-edge neighbors.
	// SmoothHCLaplacian instead uses the plain uniform ring on borders, so the
	// two methods deliberately differ there.
	// Build/repair, locked-vertex and face-normal-cache semantics are identical
	// to SmoothHCLaplacian above.
	//  - iterations: number of lambda+mu step pairs (<= 0 is a no-op)
	//  - lambda: positive smoothing step scale, in (0, 1)
	//  - mu: negative inflate step scale, |mu| > lambda; stable pairs satisfy
	//      |(1 - 2*lambda)*(1 - 2*mu)| <= 1 — the defaults 0.65/-0.69 are the
	//      strongest such pair
	//  - lockedVertices: optional per-vertex mask (size == vertices.size());
	//      true = the vertex position is held fixed, though it still
	//      contributes to its neighbors' averages
	void SmoothTaubin(int iterations = 1, Type lambda = Type(0.65f), Type mu = Type(-0.69f), const std::vector<bool>* lockedVertices = NULL);

	// algorithm selector for the unified Smooth() entry point below
	enum class SmoothMethod {
		Taubin, // Taubin lambda|mu band-pass (SmoothTaubin); the default
		HCLaplacian, // HC (anti-shrink) Laplacian (SmoothHCLaplacian)
	};

	// unified smoothing entry point: run `iterations` passes of the chosen
	// method, each with its own per-function default parameters (Taubin's
	// lambda/mu, no locked vertices). A convenience wrapper over SmoothTaubin /
	// SmoothHCLaplacian for callers that only need to pick an algorithm and a
	// pass count; call those directly to tune lambda/mu or lock vertices. Note
	// Taubin typically wants more iterations than HC (see SmoothTaubin).
	//  - iterations: number of smoothing steps (<= 0 is a no-op)
	//  - method: which algorithm to run (default: Taubin, the strongest
	//      smoother at ~zero shrinkage)
	void Smooth(int iterations = 1, SmoothMethod method = SmoothMethod::Taubin);

	struct RemeshParams
	{
		float edgeMinLength{0}; // no edge should be shorter than this value (used when collapsing)
		float edgeMaxLength{0}; // no edge should be longer than this value (used when refining);
		// 0 is deliberately INVALID — RemeshIsotropic validates and no-ops
		// (a non-positive threshold would split every edge forever)

		float minAdaptiveMult{1};
		float maxAdaptiveMult{1};

		// min angle to be considered crease: two INPUT faces with normals diverging more
		// than th share a crease edge (tested on the input, never on the coarser mesh
		// being built, whose dihedrals grow on any curved surface)
		float thCreaseCosAngle{std::cos(D2R(20.f))};

		bool checkSurfDist{false};
		float maxSurfDist{0.f};

		int iterations{3};

		// Curvature-adaptive sizing. When adapt=false (default) a single uniform
		// target edge length is used everywhere. When adapt=true, a per-vertex
		// target is derived from local curvature: high-curvature regions get
		// shorter edges, flat regions longer ones, so the same surface fidelity is
		// reached with fewer triangles. min/maxAdaptiveMult clamp the per-vertex
		// target to [mult*L] of the base length L (both 1 => uniform).
		bool adapt{false};
		// The geometric deviation the remesh may introduce (0 => a tenth of
		// edgeMinLength). It sets the adaptive sizing, and in every mode two crease
		// vertices closer than the collapse threshold, neither free to move, merge
		// when the kept one lies within it of every face around the other: relief
		// below it is noise, above it a feature. Raising it thins a rough scan, whose
		// crowded creases hold the input resolution, and costs relief of that size.
		float approxError{0.f};

		// Caller-supplied sizing field: a per-vertex target edge length over any
		// contiguous float buffer (a std::vector/std::array binds directly, a raw, Eigen
		// or numpy buffer as {data, size}; empty = none). One entry per vertex as the
		// half-edge build leaves them — a non-manifold mesh is manifoldized on entry and
		// can gain vertices, so build or repair first.
		// A sizing field CONSTRAINS edge length, so the two sources combine as
		// constraints do, by keeping the more restrictive: with adapt=false this field is
		// the whole grading; with adapt=true it is intersected per vertex with the
		// curvature field, giving no face coarser than this field allows and none so
		// coarse it leaves the surface by more than approxError. Either way the split,
		// collapse and tangential-smoothing passes grade against the result.
		// SetEdgeLength is still required — the validation and the passes that never
		// consult the field read edgeMinLength/edgeMaxLength; the field's own mean is the
		// natural value. One such pass is the degenerate-face guard, which collapses any
		// face under 1 % of edgeMinLength^2 whatever the field asks, so targets below
		// ~edgeMinLength/6 are not honoured (with the mean as base length, that is a
		// field spanning more than 6x below its own mean).
		// A wrong-sized field, or one holding a non-positive or non-finite target, is
		// refused whole with a warning, and the remesh then runs exactly as if the field
		// had not been supplied: uniform, or still curvature-graded under adapt. Refusing
		// this field says nothing about the validity of that one, and dropping it too
		// would let one bad input void a separate valid request AND leave the surface by
		// more than approxError while doing it.
		// Being per vertex is what makes a target stated in image pixels expressible
		// (targetEdgePx / footprint_v), so a surface a camera sees from varying distance
		// comes out uniform where it is measured rather than where it is stored.
		std::span<const float> vertexSizing{};

		// Smoothing controls. Default is PMP-style tangential smoothing (vertex-
		// normal tangent-plane projection + area-weighted centroid, ~5 passes),
		// which markedly improves edge-length uniformity and triangle angles. Set
		// smoothTangential=false to use a single uniform-Laplacian pass instead.
		int smoothIterations{5};
		bool smoothTangential{true};
		float smoothDelta{0.2f};

		// Per-pass toggles; all on by default. Useful for ablation
		// and for callers that want only some operations.
		bool doSplit{true};
		bool doCollapse{true};
		bool doFlip{true};
		bool doSmooth{true};
		bool doProject{true};

		// Feature handling (used by tangential smoothing). Default on (PMP-style):
		// corners/junctions (a vertex with !=2 incident feature edges) are locked
		// while smooth crease vertices (exactly 2 feature edges) slide ALONG the
		// feature curve — preserving sharp edges without freezing them. Set false
		// to fully lock every crease/boundary vertex. On smooth meshes (no creases)
		// this has no effect.
		bool featureCorners{true};

		void SetEdgeLength(float length)
		{
			edgeMinLength = length * 4.f / 5.f;
			edgeMaxLength = length * 4.f / 3.f;
		}
		void SetCreaseAngle(float angleDegree)
		{
			thCreaseCosAngle = std::cos(D2R(angleDegree));
		}
		void SetMaxSurfaceDistance(float edgeLength, float lengthMul = 0.1f)
		{
			maxSurfDist = edgeLength * lengthMul;
		}
		// Enable curvature-adaptive sizing with the given geometric error tolerance
		// and per-vertex length range [minMult, maxMult] * base length.
		void SetAdaptive(float error, float minMult = 0.25f, float maxMult = 4.f)
		{
			adapt = true;
			approxError = error;
			minAdaptiveMult = minMult;
			maxAdaptiveMult = maxMult;
		}
	};
#ifdef HALFMESH_TEST_HOOKS
	// Operation counts + per-pass wall-time accumulated over a RemeshIsotropic
	// run (test and benchmark builds only).
	struct RemeshStats
	{
		unsigned splitCount{0};
		unsigned collapseCount{0};
		unsigned flipCount{0};
		// non-boundary vertices smoothing does not move freely after the last pass: on
		// a crease (sliding or locked) or a locked cone point
		unsigned featureVertices{0};
		double splitSeconds{0};
		double collapseSeconds{0};
		double tagSeconds{0};
		double flipSeconds{0};
		double smoothSeconds{0};
		double projectSeconds{0};
	};
#endif

	// explicit remeshing of a triangular mesh, by repeatedly applying edge-flip, edge-collapse,
	// vertex-relax and vertex-refine operations to regularize triangles size and aspect ratio;
	// the input mesh should be manifold and have no duplicate or zero area faces.
#ifdef HALFMESH_TEST_HOOKS
	// If stats is non-null it receives per-operation counts and pass times.
	void RemeshIsotropic(RemeshParams params, RemeshStats* stats = nullptr);
#else
	void RemeshIsotropic(RemeshParams params);
#endif

	// selective 1-to-4 subdivision: every face flagged in `selected` (one flag
	// per face) is split at its edge midpoints into four, and every unflagged
	// face that shares a split edge into two or three (red-green closure), so
	// the mesh stays conforming. Midpoint vertices are appended (colors
	// interpolated, authored normals cleared); the split faces are replaced in
	// place by swap-pop with the new ones, and face-keyed attributes are dropped.
	// Returns the number of vertices added.
	VIndex SubdivideFaces(const std::vector<bool>& selected);
};

} // namespace halfmesh
