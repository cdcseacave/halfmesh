# halfmesh — Feature Guide

A tour of every feature the library implements: what it does, the exact entry
points, the knobs that matter, and where to read further. All types and
functions live in `namespace halfmesh`; headers are under
[`include/halfmesh/`](../include/halfmesh). The example CLIs under
[`examples/`](../examples) demonstrate the canonical call sequence for each
major feature.

The full pipeline below — repair and debris filters, smooth, simplify, close
holes, remesh, and UV-atlas generation — is also available from Python via the pip-installable
`halfmesh` package; see [`docs/PYTHON.md`](PYTHON.md).

Quick index:

| Feature | Entry point | Header | Example |
|---|---|---|---|
| [Half-edge core](#half-edge-core) | `HalfMesh` | `HalfMesh.h` | — |
| [Mesh container](#mesh-container) | `Mesh` | `Mesh.h` | all |
| [Volume, watertightness, join, extraction](#volume-watertightness-join-and-extraction) | `Mesh::ComputeVolume`, `IsWatertight`, `Join`, `SubMesh` | `Mesh.h` | — |
| [PLY / glTF / OBJ I/O](#ply--gltf--obj-io) | `Mesh::Load` / `Mesh::Save` | `Mesh.h` | all |
| [Repair & cleaning](#repair--cleaning) | `Mesh::Repair`, `RepairArrays`, `RemoveDuplicateVertices`, … | `Mesh.h`, `Arrays.h` | `Decimate.cpp` preamble |
| [QEM decimation](#qem-decimation) | `Mesh::Simplify`, `SimplifyArrays`, `Mesh::DecimatePiece` | `Mesh.h`, `Arrays.h` | `Decimate.cpp` |
| [Isotropic remeshing](#isotropic-remeshing) | `Mesh::RemeshIsotropic` | `Mesh.h` | `Remesh.cpp` |
| [Smoothing](#smoothing) | `Mesh::Smooth`, `SmoothTaubin`, `SmoothHCLaplacian` | `Mesh.h` | `Smooth.cpp` |
| [Hole filling](#hole-filling) | `Mesh::CloseHoles`, `Mesh::RemoveVerticesAndFill` | `Mesh.h` | — |
| [Spatial indices](#spatial-indices) | `TriangleBVH`, `TriangleKdTree` | `TriangleBVH.h`, `TriangleKDTree.h` | `TextureBakeTool.cpp` |
| [UV parametrization](#uv-parametrization) | `Parametrize`, `SegmentCharts`, `ParametrizeCharts` | `Parametrize.h` | `Unwrap.cpp` |
| [Atlas packing](#atlas-packing) | `GenerateAtlas`, `PackAtlas`, `NormalizeChartDensity` | `AtlasCharting.h`, `AtlasPacking.h` | `Unwrap.cpp` |
| [Rectangle packing](#rectangle-packing-mesh-independent) | `PackRectangles`, `EstimateSquareTextureSize` | `RectPacking.h` | — |
| [Texture bake / rebake / defrag](#texture-bake--rebake--defrag) | `BakeAtlas`, `RebakeTexture`, `BakeOntoAtlas`, `DefragmentTexture` | `TextureBake.h` | `TextureBakeTool.cpp` |
| [openMVS interop](#openmvs-interop) | `ConvertMesh` | `InteropOpenMVS.h` | — |
| [Utilities](#utilities) | `OBB`, raster/sampler/geometry helpers | `OrientedBoundingBox.h`, `Util/` | — |

See also: [Threading & determinism](#threading--determinism) and
[Performance](#performance) at the end.

---

## Half-edge core

`class HalfMesh` — manifold triangle-mesh connectivity in a compact five-array
SoA layout (`vHalfedges`, `fHalfedges`, `heNexts`, `heVertices`, `heFaces`).
The twin of half-edge `h` is `h ^ 1` and its edge is `h / 2`, so twin/edge
lookups cost no memory; a boundary is `heFaces[h|1] == NO_ID`.

- **Build**: `Build(const Mesh&)` or `Build(numVertices, faces)`. Rejects
  non-manifold *edges and vertices* (bow-ties included) by returning `false` —
  use `Mesh::ListHalfEdgesSafe()` to auto-repair first.
- **O(1) navigation**: `HeTwin/HeNext/HePrev`, `HeVertex/HeHeadVertex/HeTailVertex`,
  `HeFace`, `VHalfedge`, `FHalfedge`, `HeEdge`/`EHalfedge`, plus boundary
  predicates (`HeIsBoundary`, `EIsBoundary`, `VIsBoundary`).
- **Range-for circulators**: `VIncomingHalfedges`, `VOutgoingHalfedges`,
  `VAdjacentVertices`, `VAdjacentFaces`, `VAdjacentEdges`,
  `VBoundaryLoopVertices`, `FAdjacentHalfedges/Vertices/Faces/Edges`, and the
  edge-centric variants.
- **Euler operators** (triangle build, `HALFMESH_TRIS=1`): validated edge
  collapse (`EIsCollapseValidTopologically` — Hoppe'93 link condition —
  `EIsCollapseValidGeometrically`, `ERemove`), edge flip (`EIsFlipValid`,
  `EFlip`), and in-place edge split (`ESplit`).
- **In-place face editing**: `FAdd` (one face, isolated corners allowed, and a
  rejected add leaves every array byte-identical), `FAddDisk` (a whole
  pre-triangulated patch, attached in dependency order), and `FRemoveBulk` (an
  arbitrary face set in one pass, splitting pinch vertices and reporting the
  vertex swap-pops so positions can follow in lockstep). None of them rebuilds.
- **Holes and components**: `EnumerateHoles`, `TriangulateHole`,
  `ConnectedComponents` (optionally with a custom edge validator),
  `ConnectBorders`.

`Build` is the one cost the architecture cannot delete, so it pairs twin
half-edges through a flat open-addressing table keyed by a packed
`(min,max)` vertex pair rather than a node-based hash map: measured 0.608 s
vs. 1.969 s (**3.24×**) on a 5,003,552-face mesh, at 495.8 MiB vs. 904.2 MiB
peak working set. `tests/perf` pins the ≥5 M-face workload.

Header: [`HalfMesh.h`](../include/halfmesh/HalfMesh.h) ·
implementation: `src/HalfMesh.cpp`.

## Mesh container

`class Mesh` — a plain aggregate; every member is public and directly
readable/writable:

```cpp
std::vector<Vertex>   vertices;       // Eigen::Vector3f
std::vector<Face>     faces;          // Eigen::Matrix<uint32_t,3,1>
std::vector<Pixel>    vertexColors;   // BGR uint8, per vertex (optional, see below)
std::vector<Normal>   vertexNormals;  // authored, per vertex (optional, see below)
std::vector<Normal>   faceNormals;    // per-face cache (optional)
std::vector<TexCoord> faceTexcoords;  // per corner (faces*3) or per vertex
std::vector<TexIndex> faceTexblobs;   // per-face texture id, uint8 (optional)
std::vector<Image3u>  texturesDiffuse;// one cv::Mat_<Pixel> per texture blob
HalfMesh halfMesh;                    // optional connectivity (built on demand)
```

Vertices, faces and UVs are contiguous and memcpy-compatible
(`static_assert`ed in `src/MeshIO.cpp`) — bulk import/export from external
buffers is a single copy in each direction. Geometry helpers include
`ComputeFaceNormals`, `ComputeSmoothFaceNormals`, `ComputeVertexNormals`,
`ComputeArea`, `ComputeAABBox`, and per-face/per-edge queries.
`SamplePoints(density, seed, points, colors)` draws area-uniform random
points on the surface (Turk), one more per face with the probability of its
fractional count, colored from the texture when asked (openMVS samples meshes
for view selection and `DensifyPointCloud --sample-mesh` with it). Texture-layout
conversions: `ToTexCoordPerVertex()`, `ToTexCoordPerVertexUVOnly()`,
`ToOneMeshPerTexblob()`.

`vertexColors` is a *parallel* array: either empty, or exactly as long as
`vertices`, indexed identically. Any mutator that grows or renumbers the vertex
set maintains it — duplicating the source entry on a vertex split, mirroring
the swap-pop on a removal, interpolating at an edge split — or clears it
outright when it has no mapping to offer (`Simplify`'s arbitrary pair
collapses). `Mesh::ValidateInvariants()` enforces the length relation, so a
desync trips the assertions the mutators already carry.

`vertexNormals` is parallel under the same contract, but it is *authored data,
not a cache*: nothing in the library ever recomputes it, so an empty array means
"derive them yourself" rather than "not built yet" (`ComputeVertexNormals()`
returns a fresh array and never writes this one). It survives every operation
that merely renumbers vertices — duplicate/unreferenced-vertex removal,
non-manifold repair with `thMoveDuplicate == 0`, face removal — and is dropped outright by every operation
that *moves* a vertex, since a normal that no longer matches its surface is
worse than no normal at all: `Simplify`, `SmoothHCLaplacian`, `SmoothTaubin`,
`RemeshIsotropic`, `FixNonManifold` with `thMoveDuplicate > 0`, degenerate-face collapse, and hole filling (which appends
interior vertices no authored normal covers). `Mesh::InvalidateVertexNormals()`
is the single call any new vertex-moving pass must make;
`VertexAttributesSwapPop()` / `VertexAttributesAppendFrom()` keep the whole
per-vertex attribute set in lockstep so a remover names the set, not the array.

`faceTexcoords` / `faceTexblobs` are keyed per face (per corner for the UVs) or,
after `ToTexCoordPerVertex()`, per vertex; their sizes are the only tag.
`ClassifyTexLayout()` reads it once, before a remover shrinks anything, and the
removers carry that answer through (per-vertex arrays then swap-pop with the
vertices): a count shrinking mid-loop can match the other layout's size. A tie
at entry is per face (`V == 3F` for UVs; `V == F` for blobs, unless the UVs are
per vertex, which the blobs then follow).

Topology has three valid representation states: arrays-only, half-edge-only,
or both-and-consistent. Once `halfMesh` has been built it is authoritative and
`faces` is a derived snapshot. Native topology mutators keep `halfMesh` live,
call `InvalidateFaces()`, and regenerate the snapshot at public return;
array-native mutators clear connectivity. Call `Mesh::InvalidateHalfMesh()`
after editing `faces` directly because half-edge consumers deliberately trust
a non-empty `halfMesh` and cannot detect direct array edits.

An internal multi-stage consumer can call `BeginHalfEdgePipeline()` to build
connectivity once and defer public-exit snapshots, then
`EndHalfEdgePipeline()` to restore ordinary behavior and perform the single
final face harvest. Direct calls to `SyncFaces()` always force a snapshot, so
I/O/export and other array consumers remain safe. Do not expose a mesh to
ordinary callers between Begin/End: `faces.empty()` is intentional there.

Header: [`Mesh.h`](../include/halfmesh/Mesh.h).

### Volume, watertightness, join and extraction

```cpp
bool        Mesh::IsWatertight() const;
real        Mesh::ComputeVolume() const;
PlaneVolume Mesh::ComputeVolume(const Plane& plane) const; // {above, below}
void        Mesh::Join(const Mesh& other);
Mesh        Mesh::SubMesh(std::span<const FIndex> faces, std::vector<VIndex>* vertexMap = nullptr) const;
```

- **`IsWatertight`** — every edge shared by exactly two faces that traverse it
  in opposite directions: closed, edge-manifold and consistently oriented, the
  condition under which the surface bounds a volume. Two shells touching at a
  vertex qualify (they still bound a volume); a boundary edge, a third face on
  an edge, two faces winding an edge the same way or a face repeating a vertex
  do not. Read-only and repair-free: on the arrays it buckets the directed
  edges under their smaller endpoint (counting sort, 32-bit entries packing the
  other endpoint and the direction; buckets checked in parallel), O(F) with no
  hashing; on a live half-edge structure, which is oriented by construction, it
  looks for a border half-edge.
- **`ComputeVolume()`** — the signed enclosed volume by the divergence theorem,
  exact for a watertight surface: positive for faces wound counter-clockwise
  seen from outside, and a region a nested or self-intersecting surface winds
  around k times counts k times. The tetrahedra are spanned with the bounding-
  box center rather than the origin and summed in double over fixed blocks of
  faces: the terms stay at the mesh's own scale (a sphere 4·10⁶ units from the
  origin: under 10⁻¹⁴ relative error, against 10⁻⁹ origin-referenced), and the result
  does not depend on the thread count.
- **`ComputeVolume(plane)`** — the volume between the surface and a plane
  (unit normal), along the normal: each face contributes the prism between it
  and its projection, signed by the side it faces, a face crossing the plane
  split on it in closed form (the height is linear over the face). `above` and
  `below` are the parts on either side. For a watertight surface their sum is
  the enclosed volume whatever the plane; for an open surface whose boundary
  lies on the plane — a stockpile on its ground, a terrain over a datum — it is
  the volume the surface closes against the plane, `above` the fill and
  `-below` the cut (a pit counts negative). openMVS's `TransformScene
  --compute-volume` measures open meshes this way against their estimated
  ground plane.
- **`Join`** — appends another mesh, indices shifted, nothing welded
  (`RemoveDuplicateVertices` merges a shared seam). An attribute survives only
  when both meshes carry it, so no array is left partial; textures are
  concatenated with the other mesh's blob ids shifted (dropped past
  `MAX_TEXBLOBS`). When both meshes hold a live half-edge structure it is
  appended in place, O(V+F), instead of being rebuilt.
- **`SubMesh`** — copies the given faces in order and the vertices they
  reference in order of first reference, with every attribute and only the
  textures those faces use (renumbered in order of first use). The renumbering
  is a dense table when the faces reference a fair share of the vertices and an
  open-addressing table sized to the selection otherwise, so cutting many small
  pieces out of a large mesh does not pay O(V) each. `vertexMap` returns each
  new vertex's source index, for callers carrying attributes of their own. The
  result is array-only and may be non-manifold where the selection pinches a
  vertex.

Implementation: `src/Mesh.cpp`.

## PLY / glTF / OBJ I/O

`Mesh::Load(path)` / `Mesh::Save(path, binary = true)` dispatch on the file
extension: `.glb`/`.gltf` → glTF 2.0 (via tinygltf), `.obj` → Wavefront OBJ,
everything else → PLY (via tinyply). PLY and glTF come in binary and ASCII
variants; OBJ is text only.

- **PLY** reads positions (any scalar type, narrowed with a warning), vertex
  colors, per-face texture coordinates (`face/texcoord`, 6 floats) and texture
  ids (`face/texnumber`), plus sidecar textures declared by
  `comment TextureFile <name>` headers (decoded in parallel). On save,
  textures are written as `<stem>_diffuseNN.jpg` and `texnumber` is written as
  INT32 for MeshLab compatibility.
- **glTF** flattens the node hierarchy into world space on load (`POSITION`,
  `TEXCOORD_0`, `COLOR_0`, base-color textures); on save it writes one
  primitive per texture blob, `KHR_materials_unlit`, and a z-up → y-up root
  rotation. `SaveGLTF`'s `imageFormat` / `embedImages` choose JPEG or PNG and
  whether textures ride inside the file or sit beside it.
- **OBJ** is read the way the fastest parser measured, rapidobj, reads it: the
  file streams in 32 MB blocks, the next one read while the current one parses,
  and every block is parsed in parallel over 1 MB newline-aligned chunks. Each
  block takes two passes so every element lands straight in its final slot: a
  counting pass sizes each chunk, a prefix sum places it, and the parsing pass
  resolves relative indices against the exact global counts. Floats are parsed
  correctly rounded by fast_float and written by `std::to_chars` in their
  shortest round-trip form, so positions, normals and normalized UVs survive a
  save → load cycle bit-exact. It reads `v` (with the `x y z r g b` color
  extension, 0..1 or 0..255), `vt`, `vn`, `f` in every index form (`v`,
  `v/vt`, `v//vn`, `v/vt/vn`, negative = relative), line continuations,
  `usemtl`, and `mtllib` with `Kd` and `map_Kd` (options skipped, paths with
  spaces, Windows separators). Polygons are triangulated: a quad along the
  diagonal that keeps both halves facing the polygon's Newell normal (the
  shorter one when both do), larger polygons by ear clipping in their best-fit
  plane. Each material the faces use becomes a texture blob as soon as any of
  them has a map — its image, or a one-texel image of its `Kd` when it has none
  or the file does not load, so no face loses its color; without any map the
  UVs load alone, as an untextured atlas. A vertex whose corners reference
  different `vn` takes their normalized mean. A malformed line or an index out
  of range fails the load with its line number. On save, a vertex writes one
  `vt` per distinct UV among its corners, the faces are grouped by blob under
  one `usemtl` each, the textures go beside the file as
  `<stem>_material_NN_map_Kd.<jpg|png>` listed in `<stem>.mtl`, and the text
  is formatted in parallel blocks.

  | OBJ, vs openMVS's previous codec (i7-13700KF) | save | load | file |
  |---|---:|---:|---:|
  | 2.68 M faces, untextured | 2.98 s → 0.086 s | 3.05 s → 0.13 s | 112 → 109 MB |
  | 465 k faces, textured, one 8 K texture | 1.85 s → 0.83 s (PNG, was JPEG) | 1.88 s → 0.18 s | 59 → 34 MB |
  | 26.0 M faces, untextured | 29.8 s → 0.82 s | 30.2 s → 0.99 s | 1154 → 1055 MB |

  The previous codec printed six decimals, which lost up to 10⁻⁶ of every
  coordinate, and could not read back its own untextured output.
- **Coordinate frame** — **halfmesh is z-up in memory; glTF files are y-up**,
  and the conversion happens at this boundary and nowhere else. `SaveGLTF`
  writes the vertex buffer in halfmesh's own frame and declares the
  z-up → y-up rotation as a matrix on the root node; `LoadGLTF` flattens the
  hierarchy and undoes exactly that. So save → load is an identity (bit-exact:
  both matrices are signed permutations, so their product is exactly the
  identity), while viewers still show the model upright because the rotation
  is in the file. PLY has no such convention and is read and written raw, in
  halfmesh's frame — which means a PLY and a glTF exported from the same mesh
  hold *different coordinates on disc*, and agree only once the glTF's node
  transform is applied.

  The conversion is fixed, not a parameter: a knob would let the two sides be
  configured into disagreement, which is the defect this contract replaced.
  A y-up glTF from any exporter therefore lands in halfmesh's frame correctly.
  The corollary is that a glTF storing z-up data under an identity node — which
  the format does not permit, but some writers emit anyway — loads rotated;
  nothing in such a file distinguishes it from a conformant one, so it has to
  be fixed by its producer.
- **UV conventions** (worth reading twice): in-memory textured meshes store
  *absolute pixel* UVs with no Y flip; PLY and OBJ on disk store
  normalized+Y-flipped; glTF stores `(pixel + 0.5)/size`. The `FTexcoords{Normalize,UnNormalize}[FlipY]`
  helpers convert, and `UVBlobsAreNormalized()` (in `TextureBake.h`) classifies
  a loaded mesh at runtime.
- glTF (and some PLY) input arrives *unwelded* — one vertex per corner. Run
  the standard cleanup preamble (`RemoveDuplicateVertices(0)` →
  `RemoveDegenerateFaces(0.f)` → `RemoveUnreferencedVertices()`) before any
  half-edge algorithm, or every edge counts as a boundary.

Implementation: `src/MeshIO.cpp` (PLY, glTF), `src/MeshIOOBJ.cpp` (OBJ).

## Repair & cleaning

Everything needed to turn scanner/photogrammetry output into a mesh the
half-edge core accepts:

- `Mesh::Repair(const RepairParams& = {}, RepairStats* = nullptr)` — the whole
  repair in one order-stable pass; returns the number of copies appended.
  `RepairParams` switches each step, run in this order: `weldVertices` (with
  `weldEpsilon`; 0 = bit-equal, -0 == +0), `dropDegenerateFaces` (repeated
  index), `dropDuplicateFaces` (any winding, the first stays),
  `splitNonManifold` (one copy per further fan, at the same position) and
  `dropUnreferencedVertices`. `displace` (default 0) moves split vertices and
  their copies toward the mean of their neighbours, so a later weld by position
  does not merge them again. `threads` (0 = all) does not change the result.
  `RepairStats` counts what each step did. Survivors keep their relative order,
  copies are appended, and attributes and origin maps follow.
- `RepairArrays(vertices, faces, params)` (`Arrays.h`) — the same over spans,
  for data held outside a `Mesh`. `RepairResult` holds the new `vertices` and
  `faces`, `vertexOrigins`, `faceOrigins` and `stats`; when `unchanged` is set
  the arrays are empty and the input is its own repair. Every face index must
  address a vertex.
- `BuildHalfEdges()` — build connectivity only if no repair is needed; returns
  false and leaves the mesh untouched otherwise.
- `RemoveDuplicateVertices(epsilon)` — weld coincident vertices; `0` = exact
  bit match, `>0` = grid snap.
- `RemoveDegenerateFaces(thArea)` (+ iterated overload) — drop faces with
  repeated or near-coincident vertices.
- `RemoveDuplicateFaces()`, `RemoveUnreferencedVertices()`, `RemoveVertices()`,
  `RemoveFaces()`, `RemoveFacesHalfEdge()`, `RemoveFacesOutside(const OBB&)`.
- `FixNonManifold(thMoveDuplicate)` — finds non-manifold edges/vertices and
  restores manifoldness by duplicating the offending vertices (optionally
  displaced toward the incident-face barycenter). A no-op once `halfMesh`
  exists: the structure cannot represent what it fixes.
- `RemoveSmallComponents(minComponentSize)` — floater removal by face count.
  `RemoveSmallComponents(const ComponentParams&)` takes `minFaces`, `minArea`
  and a per-vertex `keep` mask: a component is removed when it is below every
  limit that is set (0 is not set) and touches no `keep` vertex. A mesh of a
  single component is left as it is.
- `RemoveLongEdgeFaces(factor)` — drop faces with an edge longer than
  `percentile95(edgeLength) * factor`, a global threshold over the mesh's own
  edge-length distribution.
- `RemoveLongEdgeFacesLocal(factor, rings = 3)` — drop faces whose longest edge
  exceeds `factor` × the local edge scale: a vertex's scale is the median
  length of the edges inside its k-ring (every edge with an endpoint at BFS
  depth `< rings`), a face's scale is the largest of its three vertex scales.
  A surface that merely gets sparser keeps its own scale and survives; a face
  spanning between denser regions does not. Vertex scales are computed in
  parallel.
- `RemoveLongEdgeFacesCapped(factor = 2, reach = 4, cone = 0.35)` — drop
  long-edged faces (longest edge > `factor` × the median longest edge) that have
  mesh surface close behind or in front of them along their normal: probes at
  0.5, 1, 2, …, `reach` × the longest edge on both sides of the centroid (past a
  4-edge probe radius the step grows to half that radius), hit
  when the nearest surface lies within `cone` × the probe distance (`cone` < 1,
  or the face's own plane would count). A face's probes end once they are too
  far to reach the mesh, and the growing step keeps their count logarithmic. A lid across an open box or a sheet
  under a chassis is capped; a coarsely sampled real surface has nothing behind
  it and survives, which no edge-length statistic can tell apart. Probes run in
  parallel on a `TriangleBVH`.
- `RemoveSpuriousComponents(factor)` — reconstruction-debris removal relative
  to the mesh's own edge-length distribution: drop connected components whose
  bounding-box diagonal is shorter than `percentile55(edgeLength) * factor`.
  Pair it with `RemoveLongEdgeFaces` for the classic "long edges first, then
  floaters" cleanup.
- `RemoveSpikes(maxIterations)` — drop vertices incident to at most one face
  (an isolated vertex or a dangling triangle's tip) together with that face,
  repeating until stable.
- `ListHalfEdgesSafe()` — `Repair` without the weld, followed by the half-edge
  build.

`RemoveUnreferencedVertices`, `RemoveDegenerateFaces` and `RemoveSpikes`
**dispatch by representation** and never force a transition in either
direction: on an arrays-only mesh they run the array arm (works on
non-manifold soup, no build, attributes preserved as a bonus); with a live
`halfMesh` they run the half-edge arm (keeps connectivity valid, no rebuild for
the next stage). Both arms are public as `…Arrays` / `…HalfEdge` when a caller
needs to force one. Removed counts can differ for degenerate faces — the
half-edge arm applies only validity-preserving collapses and cap flips.

Note that every half-edge consumer (`Simplify`, `RemeshIsotropic`,
`CloseHoles`, `SegmentCharts`, the smoothers) builds connectivity via
`ListHalfEdges()`, which detects non-manifold input and auto-repairs it with a
logged warning — a *mutation* that moves no vertex and does not weld: it drops
self-edge and duplicate faces, splits non-manifold vertices into copies at the
same position and prunes unreferenced vertices, keeping the order of what stays.
Call `BuildHalfEdges()` first to refuse such input, or `TrackOrigins()` to
follow it.

**Origin maps.** `TrackOrigins()` starts `vertexOrigins` and `faceOrigins` as
the identity; from then on entry `i` names the element, as it was at that call,
that element `i` is. Elements created later are `math::NO_ID`, the copy of a
split vertex carries its source's origin, and the pieces of a split face carry
that face's origin. `TracksOrigins()` tests for tracking, `ClearOrigins()` stops
it.

What each operation does to its input (half-edge operations on non-manifold
input run the implicit repair first):

| Operation | Moves existing vertices | Renumbers | Keeps relative order | Origin maps |
|---|---|---|---|---|
| `Repair` | only with `displace > 0` | closes gaps, appends copies | yes | kept |
| implicit repair (`ListHalfEdges`, `ListHalfEdgesSafe`) | no | closes gaps, appends copies | yes | kept |
| `BuildHalfEdges` | no | no | yes | unchanged |
| `RemoveDuplicateVertices` | no | closes gaps | yes | kept |
| `RemoveFaces`, `RemoveFacesOutside`, `RemoveDuplicateFaces`, `RemoveDegenerateFacesArrays` | no | faces, swap-with-last | vertices yes, faces no | kept |
| `RemoveVertices`, `RemoveUnreferencedVertices`, `RemoveSpikes` | no | swap-with-last | no | kept |
| `RemoveDegenerateFacesHalfEdge` | with `thArea > 0` | swap-with-last | no | kept, a moved survivor `NO_ID` |
| `FixNonManifold` | only with `thMoveDuplicate > 0` (default 0.01) | appends copies | yes | kept |
| `RemoveFacesHalfEdge`, `RemoveSmallComponents`, `RemoveSpuriousComponents`, `RemoveLongEdgeFaces*` | no | swap-with-last, appends pinch copies | no | kept |
| `CloseHoles`, `RemoveVerticesAndFill` | no | appends fill elements, swap-with-last on removal or weld | no | kept, new elements `NO_ID` |
| `SubdivideFaces` | no | appends, replaces split faces | vertices yes, faces no | kept, pieces inherit |
| `Simplify` | yes | yes (closes gaps, reorders) | no | kept, a vertex at a new position is `NO_ID` |
| `DecimatePiece` | yes | yes | no | kept, a fill vertex or a vertex at a new position is `NO_ID` |
| `Smooth`, `SmoothHCLaplacian`, `SmoothTaubin` | yes | no | yes | kept |
| `RemeshIsotropic` | rebuilds the surface | yes | no | cleared |
| `Join` | no | appends | yes | appended elements `NO_ID`; cleared when joining onto an empty mesh |

Implementation: `src/MeshRepair.cpp`.

### Processing texture policy

Mesh processing targets **untextured geometry**. A method marked
`attribute-preserving (bonus)` currently keeps the listed arrays aligned, but
that behavior is not a cross-stage texture contract. Rebuild or rebake UVs
after an `untextured-only` operation.

| Public processing method | Policy |
|---|---|
| `Repair` | attribute-preserving (bonus; `displace > 0` clears normals) |
| `RemoveDuplicateVertices`, `RemoveDuplicateFaces`, `RemoveFaces`, `RemoveVertices`, `RemoveFacesOutside` | attribute-preserving (bonus; vertex colors and face-keyed arrays remap in lockstep) |
| `RemoveUnreferencedVerticesArrays`, `RemoveDegenerateFacesArrays`, `RemoveSpikesArrays` | attribute-preserving (bonus) |
| `RemoveUnreferencedVertices`, `RemoveDegenerateFaces`, `RemoveSpikes` | representation-dependent: array arm preserves as a bonus; native arm is untextured-only |
| `ECollapse`, `RemoveFacesHalfEdge`, `RemoveUnreferencedVerticesHalfEdge`, `RemoveDegenerateFacesHalfEdge`, `RemoveSpikesHalfEdge` | untextured-only |
| `RemoveSmallComponents`, `RemoveLongEdgeFaces`, `RemoveLongEdgeFacesLocal`, `RemoveLongEdgeFacesCapped`, `RemoveSpuriousComponents`, `RemoveVerticesAndFill`, `CloseHoles` | untextured-only |
| `FixNonManifold`, `ListHalfEdgesSafe` | untextured-only ingest repair |
| `Simplify`, `DecimatePiece`, `RemeshIsotropic` | untextured-only |
| `Smooth`, `SmoothHCLaplacian`, `SmoothTaubin` | attribute-preserving (bonus; positions move, topology/UVs/colors stay, cached face normals clear) |

## QEM decimation

```cpp
void Mesh::Simplify(float decimateRatio, float minEdgeLength = 0.f, float aggressiveness = 0.f);
void Mesh::Simplify(float decimateRatio, float minEdgeLength, float aggressiveness, std::span<float> vertexMaxError);
void Mesh::Simplify(const SimplifyParams& params, SimplifyResult* result = nullptr);
```

Garland–Heckbert quadric-error-metric edge collapse with boundary/silhouette
preservation (discontinuity quadrics at ×3 weight).

- `decimateRatio` is dual-purpose by magnitude: `(0,1)` = keep that fraction
  of faces; `>1` = absolute target face count (clamped to the input); exactly
  `1` = identity.
- `minEdgeLength` collapses all edges below a length instead (exclusive with
  the ratio).
- `aggressiveness = 0` runs the **exact** variant (global mutable priority
  queue — best quality); `>0` (recommended 5–8) runs the **fast threshold
  sweep**, multiplying the error threshold by this factor per pass — the right
  choice for very large reductions.
- `vertexMaxError` (exact mode only): a per-vertex squared-distance bound on
  the collapse error, in/out over any contiguous `float` buffer: on return its
  first `vertices.size()` entries are the surviving vertices' bounds. It runs as
  `Simplify(const SimplifyParams&)` below; with a face target the decimation
  stops at whichever comes first. A wrong-sized buffer, or one passed with
  `minEdgeLength`/`aggressiveness`, is refused with a warning and the
  decimation runs unbounded.
- Topology is preserved: collapses that would break manifoldness are skipped,
  so adversarial input has a reachable floor above the target (the unbounded
  path logs a warning). The header documents the repair pre-pass that dissolves
  the phantom triangles causing this.
- Destroys optional attributes: decimation is geometry-only; regenerate UVs
  afterwards with the atlas pipeline.

### Bounded and locked decimation

`Mesh::Simplify(params, result)` with a bound or a lock harvests the faces, runs
`SimplifyArrays` (`Arrays.h`) over the arrays and leaves the half-edge structure
empty; vertex colors and normals and the face attributes are dropped, the origin
maps follow. With neither it is `Simplify(params.target)`. `SimplifyArrays`
takes the caller's spans directly, returns new arrays with `vertexOrigins` and
`faceOrigins`, and reads the input in place unless it has to repair it (no weld,
no vertex moved; `repair = false` refuses such input instead).

`SimplifyParams`:

- `target`: as `decimateRatio`; the default 1 leaves the bound as the only
  stopping rule.
- `vertexMaxError`: one squared distance per vertex, read-only. A collapse is
  held to the smaller bound of its endpoints; zero, a negative value or NaN
  locks a vertex. A tolerance stated in image pixels is
  `(tolerance * footprint_v)^2`.
- `bound`: `ErrorBound::Quadric` (default, fast) holds the mean squared distance
  of the new point to the planes of the input faces merged at it within the
  bound. The planes that hold an open edge in place order and place the
  collapses and are not part of that mean. It is not a distance guarantee: a
  thin fold can vanish within it.
  `ErrorBound::Distance` holds the distance between the input and the output,
  both ways, within the bound: see [below](#the-distance-bound). It keeps more
  faces and takes several times longer.
- `vertexError` (quadric bound only): the error an earlier pass spent at each
  vertex (squared, as `SimplifyResult::vertexError` returned it). The pass then
  works with what is left. Needs `vertexMaxError`.
- `reference`, `wholeFaces`: distance bound only, see
  [below](#the-distance-bound). `Mesh::Simplify` refuses an option of the other
  bound: it warns and leaves the mesh as it is.
- `locked`: nonzero locks. The vertex stays at its exact position and an edge
  between two locked vertices is never removed. An unlocked neighbour may
  collapse onto it unless that would join two locked vertices by a new edge.
- `lockBoundary` (every vertex on an open edge) and `lockBoundaryMask` (only the
  selected open-edge vertices, such as a cut shared with another piece). With
  locks alone the target is the stopping rule, and `target == 1` is the
  identity.
- Guards, 0 disables each: `maxNormalChange` (75 degrees) rejects a collapse
  that turns a surviving face by more; `minAngle` (5 degrees) rejects one whose
  smallest new angle is below the limit and below the smallest angle of the
  faces it replaces. `regularize` (1e-3) places a merged vertex near its edge
  where the planes leave it free; the bound is tested without it.
- `maxStep` (0 = no limit), quadric bound only: the furthest one collapse may
  move the surface, in tolerances (the square root of the smaller bound of its
  two vertices). The quadric bound holds a mean, so a single collapse can move
  the surface well past the tolerance; with a limit the faces after a collapse
  are compared with the faces it replaces, both ways. A collapse whose faces
  fold over each other cannot be compared and is rejected; one that moves a
  vertex on an open edge is left to the rule for open edges. It trims the largest
  errors, for some more faces and time, and does not bound them. At about 1 the
  distance bound keeps fewer faces and is a limit; `maxStep` is for a mesh where
  that takes too long.
- `partFaces`, `threads`: see below.
- `device`: `SimplifyDevice::Cpu` (default) or `Gpu`, see [below](#on-a-gpu).

A vertex on an open edge never moves. It leaves only by a collapse along the
boundary, while the input vertices its new open edge replaces stay within their
bound of it. A closed tetrahedron is left as it is.

Each per-vertex argument is empty or has one entry per vertex of the mesh as
passed in; on non-manifold input the copies take their sources' entries.
`Mesh::Simplify` refuses a wrong size with a warning and leaves the mesh
untouched. `SimplifyResult::vertexMaxError` returns each surviving vertex's
bound, the smallest among its own and those of the vertices that merged onto it
(also for a vertex a mask locked, which a later pass may free), empty without a
bound.

A run without a face target on a mesh of at least three parts of `partFaces`
faces (0 = the default) is cut into spatial parts. They are decimated in
parallel with their borders frozen, and a second round, cut into pieces in turn,
continues across the borders. The cuts depend on the input and `partFaces`
alone, so `threads` (0 = all) changes the time, never the result. A smaller mesh
is decimated in one part, on one thread, and so is a run with a face target.

#### The distance bound

What `ErrorBound::Distance` measures, for each collapse:

- every input vertex and every input edge, along its whole length, against the
  new faces that stand for it;
- every new edge, along its whole length, against the input;
- a new face at an open edge, whole, where it is turned against the input and
  the input ends under it.

What it does not measure: the inside of an input face, and the inside of any
other new face. On a body a few tolerances thick a new face can therefore cut
through the inside, further from the input than the bound while its edges are
within it. `wholeFaces` (off by default) holds every new face within the bound
all over: the input is followed under the face from triangle to triangle, and
where that does not show it, the face is cut in pieces that are measured. It
takes longer and keeps a few more faces.

Each vertex is held to the smallest bound among its own and its neighbours'.
`SimplifyResult::maxError` returns the largest ratio of a distance to the
tolerance at its place, never above 1, and `vertexError` the largest squared
distance on the faces around each vertex; both are measured or bounded from
above. `vertexError <= vertexMaxError` is not an invariant: `vertexMaxError` is
the smallest bound of what merged onto the vertex, and the faces around it reach
places with a larger one. Nor is `vertexError` an input to a later pass, as it is
under the quadric bound.

**A later pass.** A pass over a mesh that an earlier pass decimated is measured
against that mesh, so the errors of the two add up. Give it the first input as
its `reference` instead: `reference.vertices`, `reference.faces` and
`reference.maxError` (one squared bound per reference vertex, all finite and at
least one positive; one that is not positive takes the smallest next to it), all
three or none. Both passes together then stay within the bound.

- The reference may be larger than the mesh and need not be manifold.
- A place is held to the smaller of the two bounds there, that of the reference
  and `vertexMaxError`, which still locks where it is not positive.
- A part of the mesh further from the reference than that stays as it is.
- `maxError` and `vertexError` are those of the whole output against the
  reference, also where no collapse touched it: every vertex of either, every
  edge of the reference, and every edge a collapse made. What stays because it is
  out of reach of the reference is not in them. An edge a collapse made is bounded
  only as closely as it takes to show it within the tolerance, so `maxError` can
  come out near 1 where the surfaces lie on each other.
- Weld the mesh first where its open edges coincide: along two that lie on each
  other many more faces stay, since the nearest face does not say which of the two
  a vertex of the reference belongs to.
- A locked vertex on an open edge is taken for the outline of a piece cut from a
  larger mesh, where the reference goes on: no vertex merges onto it. The GPU
  does not refuse such a merge.
- `Mesh::Simplify` refuses one that is not `Valid()`; `SimplifyArrays` needs it
  to be.

#### On a GPU

`SimplifyParams::device = SimplifyDevice::Gpu` runs the distance bound on an NVIDIA
GPU, in a build with `HALFMESH_CUDA`: the repair, the collapses, every distance and
the measurement at the end. `GpuAvailable()` says whether the build and the machine
can.

Each round takes the edges that come next among all that share a face with them, as
many as do not touch each other, and collapses at once all that stay within the
bound. The rounds end when they find next to nothing more.
Every edge of the input, or of the `reference`, is kept as a chain of stretches,
each with the output face that holds all of it, so a collapse measures only the
stretches on its own faces.

- It takes `ErrorBound::Distance`, with or without a `reference`, and no face
  target or `wholeFaces`; `Conflict()` names anything else, and `Mesh::Simplify`
  then leaves the mesh as it is. It does not fall back to the CPU.
- The bound, the locks, the rule for open edges, the guards and the origin maps are
  those of the CPU. The order of the collapses is not, so the faces differ.
  `partFaces` and `threads` do not matter. The result is the same each time.
- `maxError` and `vertexError` are upper bounds: a place is measured to the face
  that holds it, which need not be the nearest one. `maxError` is still never
  above 1, or 1.0003 against a `reference`. It is measured in `float`: where a
  tolerance is not well above what that can tell apart, at the size of a
  coordinate or of a face, it can be more.
- A new face at an open edge is measured along its edges only, also where the input
  ends under it.
- Against a `reference`, each of its edges is held over the stretches that are
  within the tolerance of the input mesh; the rest is out of reach. A vertex of
  the mesh further than its tolerance from the nearest face of the reference stays
  where it is, and nothing merges onto it.
  Its open edges are held like any other edge: what an open edge holds is the
  outline of the input mesh, as without a reference. Up to 0.03 % more than the
  tolerance passes, and is reported, for a mesh that an earlier pass left all of it away.
- With `maxNormalChange = 0` a face still does not turn by more than a right angle.
- An edge whose two ends have more than 48 faces together stays.
- A run takes device memory from a pool of its own and gives it back when it ends.
  `std::runtime_error` from `SimplifyArrays` when there is no device, and from any
  run when it fails or has no memory left.

### Pieces of a larger mesh

`Mesh::DecimatePiece(params, result)` is the post-process of one piece (a tile,
or the strip around a cut): `Repair`, `CloseHoles`, `RemoveSmallComponents` and
the bounded `Simplify`, in that order, with one half-edge build for the two
middle stages. `PieceParams` holds `repair`, `closeHoles`, `holes`,
`components` and `simplify`. Every per-vertex argument of every stage is indexed
by the mesh as passed in and follows the vertices through the stages; a vertex a
hole fill adds takes the smallest positive bound of its hole's rim (locked when
the rim has none) and no mask selects it. `PieceResult` adds `holesClosed` and
`componentsRemoved` to `SimplifyResult`. Arguments that do not fit are refused
with a warning and the mesh is left untouched.

With `simplify.device = SimplifyDevice::Gpu` and the default `repair`, every stage runs
on the GPU. Only the faces around the holes to close come to the CPU, which
triangulates the holes as `CloseHoles` does. With another `repair` the stages before
the decimation run on the CPU. Where an edge of three or more faces is next to a
hole, the repair there can make one cut more than `Repair`, and the holes then differ
too. `Mesh::DecimatePieceOnGpu(vertices, faces, params)` is
the same for a mesh that is in the memory of the GPU: every span is device memory, and
so is the `GpuPieceResult` it returns. It throws where `DecimatePiece` refuses.

To decimate pieces that share a cut, lock the cut in each piece's own pass
(`lockBoundaryMask`), weld the pieces, and run `DecimatePiece` on the strip of
faces around the cut, with `holes.only` = the vertices the rest of the mesh does
not hang on and `simplify.locked` = the ones it does. What the pieces spent
enters by the bound:

- distance bound: `simplify.reference` = the pieces' input around the cut,
  reaching past the vertices that may move by the largest tolerance and two input
  faces, welded or not. The strip is then decimated as if the mesh had never
  been cut. The fill of a hole closed by the seam pass joins the reference.
- quadric bound: `simplify.vertexError` = what the pieces' passes returned.

The weld, the choice of the strip and the bound of each strip vertex are the
caller's; the finish never needs more than the strip, and its origin maps
(`TrackOrigins()`) say which elements survived.

Supporting machinery: `TQuadric` ([`Quadric.h`](../include/halfmesh/Quadric.h))
and the indexed mutable heap `TPriorityQueue`
([`PriorityQueue.h`](../include/halfmesh/PriorityQueue.h)).
Implementation: `src/MeshSimplify.cpp` (unbounded), `src/MeshSimplifyDriver.cpp`
(bounded and locked; `src/AGENTS.md` maps the files behind it), `src/MeshPiece.cpp` ·
example: `examples/Decimate.cpp`.

## Isotropic remeshing

```cpp
struct Mesh::RemeshParams { /* see Mesh.h */ };
void Mesh::RemeshIsotropic(RemeshParams params);
```

Botsch–Kobbelt split / collapse / flip / tangential-smooth / project loop that
regularizes edge lengths and triangle aspect ratios. Key knobs:

- `SetEdgeLength(L)` — sets the min/max band to `L·4/5 … L·4/3`.
- `SetAdaptive(error, minMult, maxMult)` — curvature-adaptive target sizing.
- `vertexSizing` — an optional caller-supplied per-vertex target edge length
  (`std::span<const float>`, empty = none). Intersected with the curvature
  field when `adapt` is on (the finer target wins), used alone when it is off;
  refused whole with a warning if wrong-sized or non-finite.
- `SetCreaseAngle(degrees)` — dihedral threshold for feature/crease tagging;
  `featureCorners` pins corner vertices. Features are found once, on the input:
  its creases, and its cone points (a tip whose edges are each too shallow to
  be creases but whose angle defect survives at the target scale). The passes
  carry them through split/collapse; a crease pins its vertices only while it
  is still sharp on the current surface, and its vertices project back onto
  the input crease. A crease vertex moves only along a straight crease, so
  where creases crowd into a network (a rough scan at the default angle) they
  hold each other in place. Two such vertices joined by a crease edge shorter
  than the collapse threshold merge when the kept one lies within `approxError`
  (default a tenth of `edgeMinLength`) of the plane of every face around the
  other, the cheaper end going: relief below the tolerance is noise, relief
  above it a feature that stays, so a corner outlives a shallow junction beside
  it. The default keeps real features and thins a rough scan modestly; a larger
  `approxError` thins it further and takes relief of that size with it, and
  raising the crease angle trades the rest of that detail for regular
  triangles. A current edge sharper than the
  crease angle with no input crease under it is one only if the input turns
  that sharply within a band narrower than the target length (a fillet or a
  rounded ridge), sampled L/4 and L/2 to either side; a coarse approximation of
  a smooth curved region, whose turn grows with the span, never becomes one.
- `SetMaxSurfaceDistance(...)` / `checkSurfDist` — bounds drift from the input
  surface; projection runs against a `TriangleBVH` of the original geometry.
- Per-pass toggles (`doSplit/doCollapse/doFlip/doSmooth/doProject`),
  `iterations`, and tangential-smoothing controls.
- Test and benchmark builds (`HALFMESH_TEST_HOOKS`) add a `RemeshStats* stats`
  argument returning per-phase op counts and timings.

Changes vertex/face counts; UVs are not preserved (rebake afterwards).
Implementation: `src/MeshRemesh.cpp` · example: `examples/Remesh.cpp`.

### Selective subdivision

```cpp
VIndex Mesh::SubdivideFaces(const std::vector<bool>& selected);
```

Splits every selected face 1-to-4 at its edge midpoints and closes the
neighbours that share a split edge with 2- or 3-way splits (red-green), so the
result stays conforming (no T-junction). The midpoints are appended (vertex
colors interpolated, authored normals cleared), the split faces are replaced by
swap-pop, and face-keyed attributes are dropped. openMVS's mesh refinement uses
it every scale on the faces whose projection exceeds its area cap. From Python:
`halfmesh.subdivide_faces`.

## Smoothing

```cpp
void Mesh::Smooth(int iterations = 1, SmoothMethod method = SmoothMethod::Taubin); // dispatcher
void Mesh::SmoothHCLaplacian(int iterations = 1, const std::vector<bool>* lockedVertices = NULL);
void Mesh::SmoothTaubin(int iterations = 1, Type lambda = 0.65f, Type mu = -0.69f,
                        const std::vector<bool>* lockedVertices = NULL);
```

Two complementary methods, both attribute-preserving (positions move,
topology/UVs/colors stay; the `faceNormals` cache is invalidated):

- **HC Laplacian** (Vollmer/Mencl/Müller 1999) — a uniform-Laplacian step plus
  a correction pass pushing vertices back toward their prior position; largely
  shrink-free at low iteration counts. Good default for gentle cleanup.
- **Taubin λ|μ** (Taubin 1995) — alternating shrink (λ>0) / inflate (μ<−λ)
  steps forming a band-pass filter: aggressive high-frequency noise removal at
  ~zero volume change. Wants more iterations (typically 10–100); the defaults
  are the strongest stable pair under `|(1−2λ)(1−2μ)| ≤ 1`. Border vertices
  are smoothed along the boundary curve only.
- `lockedVertices` pins selected vertices (they still contribute to their
  neighbors' averages); size must match the post-repair vertex count.

Implementation: `src/MeshSmooth.cpp` · example: `examples/Smooth.cpp` (prints
bbox-diagonal and mean-radius shrinkage ratios so the methods can be compared
at a glance).

## Hole filling

```cpp
unsigned Mesh::CloseHoles(unsigned maxHoleEdges = 30,
                          std::vector<std::vector<FIndex>>* holesFaces = NULL);
unsigned Mesh::CloseHoles(const CloseHolesParams& params,
                          CloseHolesResult* result = nullptr);
unsigned Mesh::RemoveVerticesAndFill(std::vector<VIndex> vertexRemoves);
```

The Liepa 2003 pipeline (structure follows the pmp-library implementation):

1. **Triangulate** — minimum-weight dynamic-programming triangulation over the
   boundary loop, minimizing (max dihedral angle, area) lexicographically.
2. **Refine** — a local isotropic remesh of the patch (split/collapse/flip/
   relax, cap removal) so fill triangles match the surrounding density.
3. **Fair** — bi-Laplacian (k=2) cotangent fairing solved with Eigen
   `SimplicialLDLT`, falling back to a k=1 graph Laplacian.

`CloseHolesParams` sets the limits in world units as well: `maxHoleEdges`,
`maxPerimeter` (rim length) and `maxDiameter` (the distance of the two rim
vertices furthest apart, whichever way the hole is turned). A hole stays open when any limit that is set is exceeded; 0 is not set, so
the default fills every hole. `exclude` (a loop with any rim vertex set stays
open) and `only` (every rim vertex must be set) are per-vertex masks over the
mesh as passed in. `fill` stops after step 1 (`Triangulate`) or step 2
(`Refine`), or runs all three (`RefineAndFair`, the default). `CloseHolesResult`
lists, per closed hole, the added faces and the rim. The physical limits keep
meaning the same before and after decimation, which an edge count does not.

In the positional overload `maxHoleEdges` is a **size** threshold, not a count: every boundary loop
spanned by at most that many edges is filled, so a scan's large open outer
boundary stays open while its small gaps are patched (`0` is a no-op; pass a
large cap to fill everything). Loops that repeat a vertex are not triangulable
and are skipped. A loop that passes twice through one *point* — holes meeting
at a vertex, which a native removal splits into coincident copies, merge into
one loop through them — would need a back-to-back bridge between the copies;
it is filled lobe by lobe instead, and the copies are welded back into one
vertex (each weld moves the last vertex into the freed slot). The copies are
recognised by position, so vertices the input left unwelded at such a point
are welded too: closing the loop between them takes either that or a
zero-area face. A loop that
outlines its own connected component — its vector
area is at least 3/4 of the component's surface area — is not a hole and stays
open: an isolated triangle's 3-loop would be filled with the triangle reversed,
and a flat fragment's outline with a coincident copy of it. A hole in a surface
scores the share of that surface it would add (a hemisphere's rim 1/2, a cube
corner's 0.58). Components are taken after the build splits non-manifold
vertices, so a triangle pinched to another rim by one vertex counts as
isolated. The rule is by area, so a large hole in a thin sheet (a washer whose
inner radius is over 0.65 of its outer one) stays open too, whatever the cap,
and so does the missing side of a shallow shell (the base of a tetrahedron
less than about 0.2 of its base side tall).
An internal patch budget (`max(16384, 8·n)` triangles) keeps degenerate giant
boundaries from exploding the fill. Returns the number of holes closed;
`holesFaces` optionally receives the new face indices per filled hole (each
list is the contiguous append range and stays valid across the public-exit face
sync). Patches are attached straight into the live half-edge via
`HalfMesh::FAddDisk`, so filling costs no rebuild.

`RemoveVerticesAndFill` is the decimating counterpart: it drops the selected
vertices with their incident faces and spans **only the boundary loops that
removal created**, without refining, so the vertex count is guaranteed to
shrink and pre-existing holes are never filled. A removed region that already
touches an existing boundary widens that boundary rather than opening a hole,
so what it leaves behind is left open. A created loop that outlines its own
component stays open too, by the same rule as `CloseHoles` (removing a
tetrahedron's apex leaves its base triangle, not a doubled one). Which loops
the removal opened is decided on the connectivity before it — no face snapshot
is read or produced, so the whole call is free of both a rebuild and a harvest.

Lower-level building blocks are also public: `HalfMesh::EnumerateHoles()`,
`HalfMesh::TriangulateHole()`, and `HalfMesh::FAddDisk()`.

Implementation: `src/MeshHoles.cpp`.

## Spatial indices

Two triangle indices with the same query surface — nearest point and
ray intersection:

- **`TriangleBVH`** ([`TriangleBVH.h`](../include/halfmesh/TriangleBVH.h)) —
  binned-SAH, flattened node array, bounded traversal stack, and a `hintFace`
  warm start for coherent query streams. The default accelerator for texture
  baking ("markedly faster for the millions of queries a bake issues") and
  remeshing's surface projection. Built with `Split::Morton` it orders the
  faces along a Z-order curve instead: a tree that is several times quicker to
  build and somewhat slower to query, for a few queries per face. The answers
  are the same, up to which of several equally near faces is named.
- **`TriangleKdTree`** ([`TriangleKDTree.h`](../include/halfmesh/TriangleKDTree.h)) —
  median-split kd-tree; simpler, still ≥10× brute force (asserted by the perf
  harness).

Both return `NearestNeighbor { dist, nearest, idxFace }` and hold the mesh
**by reference** — it must outlive the index and stay unmutated.

## UV parametrization

```cpp
struct ParametrizeParams { /* segmentation + flattening knobs, see Parametrize.h */ };
unsigned Parametrize(Mesh&, const ParametrizeParams&);   // segment + flatten
void ParametrizeCharts(Mesh&, const std::vector<unsigned>& faceChart,
                       unsigned numCharts, const ParametrizeParams&);
```

Two modules that together turn a raw mesh into per-chart UV layouts:

- **Chart segmentation (D-Charts)** — partitions the mesh into the fewest
  flip-free *developable* charts (Julius/Kraevoy/Sheffer 2005): cone-proxy
  Lloyd clustering (a cone fits the whole developable family — planes,
  cylinders, cones), a developable union-find merge, and a flatten-and-bisect
  flip-repair pass that makes the flip-free property a hard guarantee.
  Notable knobs: `developableMaxConeError` (chart size vs distortion),
  `developableMaxVertexDefect` (the anti-fold cap — high-curvature vertices
  stay on chart boundaries), `developableSmoothIters` (virtual Taubin denoise
  of the *segmentation signal* on noisy MVS meshes — the geometry is
  untouched), the opt-in `developableDistanceExponent` (compact charts,
  β=0.7), `developableMaxUvDistortion` — a symmetric-Dirichlet cap that
  *tightens* the always-on ship-ability bar the repair splits on, rather than
  switching a check on — and the opt-in `repairCarveRings` (the repair carves
  off the diagnosed failure's neighborhood instead of blindly bisecting).
- **Per-chart flattening** — LSCM initialization (falling back to Tutte, then
  PCA) followed by **SLIM** (default) or **ARAP** iterations; flip-free by
  construction via the line search. `cutToDisk` optionally slits annuli/holed
  charts (Seamster) first; opt-in `foldRescueSlits` re-flattens a folding
  chart after slitting it from its worst interior vertex, shipping one chart
  with an extra seam instead of a split.

Output: `mesh.faceTexcoords` per corner, each chart in its own local frame
(unpacked) — feed to the atlas packer next. Design record with measured
trade-offs: [`ATLAS_SEGMENTATION_DESIGN.md`](ATLAS_SEGMENTATION_DESIGN.md).

Headers: [`Parametrize.h`](../include/halfmesh/Parametrize.h),
[`AtlasCharting.h`](../include/halfmesh/AtlasCharting.h) (the definitive
method write-up lives in its header comment).

## Atlas packing

```cpp
struct AtlasParams { texelsPerUnit, resolution, padding, allowRotation,
                     powerOfTwo, square, orientCharts, fitToResolution,
                     tinyChartSide, debrisChartFaces, packFootprints };
AtlasResult GenerateAtlas(Mesh&, const ParametrizeParams&, const AtlasParams& = {});
AtlasResult PackAtlas(Mesh&, const std::vector<unsigned>& faceChart,
                      unsigned numCharts, const AtlasParams& = {});
float NormalizeChartDensity(Mesh&, const std::vector<unsigned>& faceChart,
                            unsigned numCharts, const AtlasParams& = {});
```

- `GenerateAtlas` is the one-call pipeline: `SegmentCharts` →
  `ParametrizeCharts` → `NormalizeChartDensity` (uniform texels-per-area
  across charts) → `PackAtlas`. Returns chart→page assignment, atlas
  dimensions, page count, occupancy and true triangle `coverage`, plus layout
  diagnostics (`fitScale`, `maxChartExtent`, `minPadding`); leaves normalized
  `[0,1]` UVs in `mesh.faceTexcoords`.
- `PackAtlas` is the packer alone. By default (`packFootprints`) it packs
  each chart's **footprint** — the texels its UV triangles touch
  (conservative raster) grown by its gutter — with `PackFootprints` (below),
  so charts nest into each other's empty bounding-box corners; under
  `fitToResolution` the scale search probes with footprints too, so the
  denser layout becomes texel density. The grid is one texel up to 2048-texel
  pages, page/2048 above. With `packFootprints = false` it packs bounding
  rectangles: skyline bottom-left min-waste placement (xatlas-inspired). Both
  keep the per-chart minimum-area-rectangle pre-orientation (rotating
  calipers), optional 90° rotations (true rotations — winding survives),
  gutter `padding` (opt-in per-size narrowing to a 1-texel gutter for
  tiny/debris charts via `tinyChartSide`/`debrisChartFaces`), and multi-page
  overflow. For multi-page results, per-face pages come from
  `AtlasResult::chartPage[faceChart[f]]`. With footprints, `occupancy` is the
  footprint area over the page area; `coverage` (triangle area) is the number
  to compare across modes and engines.

Footprints put far more of the page under geometry (`coverage`): 0.291 →
0.502 on `mesh.ply` at 1024 (xatlas 0.415), 0.387 → 0.637 on a 200k-face
Truck at 4096 (xatlas 0.614), for 1.4 s and 13 s of packing against 0.03 s
and 0.06 s for rectangles (xatlas: 48 s and 318 s end to end).

Rectangle packing is **two-tier**: rects whose padded long side reaches `pageW/32` go
through the full min-waste skyline scan, everything smaller lands on
height-sorted shelves allocated through that same skyline. The skyline probe
is `O(#segments)` per rect, so the shelf tier is what removes the quadratic
regime at 100 k+ charts. Every page stays open, so a later small chart can
fill space an earlier large one left behind.

Benchmarks against xatlas / libigl / pmp / CGAL / BFF (methodology + numbers):
[`BENCHMARKS.md`](BENCHMARKS.md). Headline: end-to-end atlas 30–130× faster
than xatlas at comparable pack occupancy, always flip-free, lowest
symmetric-Dirichlet distortion of the seven flatteners tested.

### Rectangle packing (mesh-independent)

```cpp
RectPackResult PackRectangles(const std::vector<cv::Rect>&, const RectPackParams&,
                              std::vector<RectPlacement>& placements);
int EstimateSquareTextureSize(const std::vector<cv::Rect>&, int multiple = 0,
                              float targetOccupancy = 0.9f);
```

The same two-tier packer over **integer pixel** rectangles, for callers that
already have rectangles — texture repacking, lightmap layout, sprite sheets —
and no mesh. `RectPackMode` selects `GrowSinglePage` (double the page until
everything fits, up to `maxPageSize`), `FixedSinglePage`, or
`FixedMultiPage`; `placements` is indexed in lockstep with the input and
degenerate, oversized, and cap-limited entries come back with
`packed = false` instead of silently enlarging the atlas. From Python:
`halfmesh.pack_rectangles` / `halfmesh.estimate_square_texture_size`
([`PYTHON.md`](PYTHON.md)).

### Footprint packing (mesh-independent)

```cpp
FootprintPackResult PackFootprints(const std::vector<cv::Mat>& masks,
                                   const FootprintPackParams&,
                                   std::vector<FootprintPlacement>& placements);
```

Packs binary masks (CV_8UC1, non-zero = footprint) by their footprints, not
their rectangles: two items may share texels of their rectangles wherever
neither mask is set, so irregular shapes — texture patches, UV charts — nest
into each other's corners. The masks are quantized to `blockSize` texel blocks,
each block row described by the one span it covers; bottom-left first fit
over per-row free intervals, largest first, in whichever orientation sits
lower (a rotated mask is placed as `cv::rotate(mask,
cv::ROTATE_90_COUNTERCLOCKWISE)`, winding preserved). Each page is tried at
three widths around the square root of the footprint area and cropped to its
content (rounded to `sizeMultiple`, or a power of two); what a page cannot take
opens the next, bounded by `maxPageSize` (0: unbounded). Any gutter must be
part of the masks. openMVS's texturing packs its texture patches with it.
From Python: `halfmesh.pack_footprints`.

Header: [`RectPacking.h`](../include/halfmesh/RectPacking.h) ·
implementation: `src/AtlasCharting.cpp`, `src/AtlasPacking.cpp`,
`src/FootprintPacking.cpp` · example: `examples/Unwrap.cpp`.

## Texture bake / rebake / defrag

```cpp
struct BakeParams { resolution, maxResolution, multiPage, padding, supersample,
                    interp, correspondence, raySearchDist, numThreads,
                    accelerator, faceMask, maxDefragPatches };
BakeResult BakeAtlas(Mesh& target, const std::vector<Image3u>& sourceImages,
                     const SourceResolver&, const BakeParams&);
BakeResult RebakeTexture(const Mesh& source, Mesh& target, const BakeParams&);
BakeResult BakeOntoAtlas(const Mesh& source, Mesh& target, const BakeParams&);
BakeResult DefragmentTexture(Mesh& mesh, const BakeParams&);
unsigned   AutoAtlasResolution(const Mesh& source, unsigned maxResolution = 8192);
```

Rasterizes every target-mesh face into its atlas UV footprint and fills each
texel by asking a **`SourceResolver`** where the color comes from — the
library's texturing extension point:

- `SameUVResolver` — same parametrization, different layout (defrag path).
- `RaycastResolver` — geometric correspondence to a *different* textured mesh
  (nearest-point or raycast, BVH- or kd-tree-accelerated, `hintFace` warm
  starts), used by `RebakeTexture` to re-texture a retopologized/decimated
  mesh from the original.
- Custom subclasses can implement any source: projecting camera images,
  procedural shading, vertex-color splatting — implement `Resolve(...)` once
  and `BakeAtlas` handles rasterization, supersampling, multi-page output and
  gutter dilation.

`DefragmentTexture` repacks an existing textured mesh's UV islands into a
fresh atlas and rebakes, recovering wasted texels. `BakeAtlas` expects
`target.faceTexcoords` in absolute-pixel space; `RebakeTexture` runs
`GenerateAtlas` internally first.

`BakeOntoAtlas` is `RebakeTexture`'s counterpart for a target whose UV layout is
authored and must be preserved: it *reads* `target.faceTexcoords` instead of
generating them, so only the texels change. `BakeParams::faceMask` narrows that
to a subset of the target's faces — under a mask each page is seeded from
`target.texturesDiffuse` rather than black, making the bake a true in-place edit
of one region of an existing texture. The mask is honored by `BakeAtlas` and
`BakeOntoAtlas` only; `RebakeTexture` and `DefragmentTexture` repack into a new
layout in which the old texels mean nothing, so they ignore it.

Header: [`TextureBake.h`](../include/halfmesh/TextureBake.h) ·
example: `examples/TextureBakeTool.cpp` (rebake / defrag / fidelity modes).

## openMVS interop

[`InteropOpenMVS.h`](../include/halfmesh/InteropOpenMVS.h) — header-only,
compiled only when `<MVS/Mesh.h>` is on the include path (a no-op otherwise):
`ConvertMesh(const MVS::Mesh&, halfmesh::Mesh&)` and the reverse transfer
geometry, per-vertex colors and normals, per-face normals, per-corner UVs,
per-face texture indices and diffuse textures between the two libraries with
zero build-time coupling.

Each direction also has an rvalue overload — `ConvertMesh(MVS::Mesh&&, ...)`
and `ConvertMesh(halfmesh::Mesh&&, ...)` — that frees every source array as
soon as it is copied, so a large conversion peaks at the larger mesh plus one
array rather than holding both representations at once. Per-vertex normals
cross as authored data under the contract above — openMVS classifies them as
attributes, not a derived cache, so a round trip either returns the caller's own
values or an empty array, never silently recomputed ones. openMVS's adjacency
caches and octree are derived data and are not copied.

## Utilities

- [`OrientedBoundingBox.h`](../include/halfmesh/OrientedBoundingBox.h) —
  `struct OBB` (rotation + AABB) with extend/contains/transform/corners; pairs
  with `Mesh::RemoveFacesOutside`.
- `Util/Geometry.h` — angles/cotangents, point–segment and point–triangle
  distances, Möller–Trumbore ray-triangle intersection, barycentric helpers.
- `Util/Raster.h` — `RasterizeTriangleBary` (top-left-rule triangle traversal
  with barycentric callback), mask-guided `Dilate` (the bake gutter fill) and
  `PushPullFill` (fills every texel a mask leaves out by push-pull over a box
  pyramid, so mipmapped lookups near a chart average its own surroundings;
  openMVS's texturing fills its atlas pages with it).
- `Util/Sampler.h` — bilinear/bicubic image sampling with texel-center
  convention (`uv*size − 0.5`).
- `Util/Accumulator.h`, `Util/PixelTraits.h` — weighted accumulation over
  image/pixel types.
- `Util/Log.h` — `SetStatusLog(std::ostream*)` to redirect or silence library
  output; `REPORT_*`/`TIMER_*` macros, all `#ifndef`-guarded so a host project
  can substitute its own. Uses `std::format`; define `HALFMESH_USE_FMT` to
  use `fmt::format` on toolchains without `<format>`.
- `Util/{Assert,Loop,Maths,Hash}.h` — assertion/iteration/math/hashing
  helpers (also `#ifndef`-guarded).

## Threading & determinism

Parallel phases (remeshing, simplification setup, the parts of a large bounded
decimation, smoothing, per-chart flattening, hole filling, texture
decode/encode, bake row bands) run on
locally-created `BS::light_thread_pool` pools; the bake additionally accepts
`BakeParams::numThreads`. **Determinism is a hard invariant**: every parallel
region is a pure map into disjoint slots, floating-point scatter/accumulation
stays serial to fix summation order, and holes/charts are processed in a
deterministic order regardless of thread timing. The golden-fixture tests
compare bit-exact output — which is also why `-march=native`
(`HALFMESH_NATIVE`/`HALFMESH_ARCH`) and LTO are opt-in build flags.

## Performance

Advisory single-machine baselines (`tests/perf/baseline.json`; the perf
harness asserts machine-independent *scaling*, not absolute times):

| Operation | 50 k faces | 200 k faces | 800 k faces |
|---|---:|---:|---:|
| `HalfMesh::Build` | 0.006 s | 0.028 s | 0.165 s |
| `Simplify` | 0.016 s | 0.068 s | 0.384 s |
| `RemeshIsotropic` | 0.220 s | 2.15 s | — |
| `CloseHoles` | 0.012 s | 0.050 s | — |
| `Parametrize` | 0.666 s | 3.10 s | — |
| `GenerateAtlas` | 0.673 s | 2.97 s | — |

Full-pipeline scale point: a 15.3 M-face scan runs the complete atlas pipeline
in 321 s at 4.68 GB peak RSS (190 k charts, 9 pages). Comparative numbers
against other libraries: [`BENCHMARKS.md`](BENCHMARKS.md). Testing strategy
(unit / property / golden / cross-check layers): [`TESTING.md`](TESTING.md).
