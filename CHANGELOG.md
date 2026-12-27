# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **The distance bound can hold the inside of every new face.**
  `ErrorBound::Distance` measures a new face along its edges, and whole only
  at an open edge where the input ends under it. On a body a few tolerances
  thick a run of collapses can then fold the body nearly flat and leave a face
  that cuts through its inside, further from the input than the bound while
  its edges and the input around it are within it. With
  `SimplifyParams::wholeFaces` (off by default) every face a collapse changes
  is shown within the bound all over: the input is followed under the face
  from triangle to triangle, and a face it cannot be followed under is cut in
  pieces that are measured. It takes longer and keeps a few more faces.
  **Python:** `simplify()`, `decimate_piece()` and `finish_seam()` take
  `whole_faces`; with a bound other than `"distance"` it raises `ValueError`.
- **A later distance-bounded pass can be measured against the first input.**
  `SimplifyParams::referenceVertices`, `referenceFaces` and
  `referenceMaxError` give the surface the distances are measured against in
  place of the input. A pass over a mesh that an earlier pass decimated then
  has the whole bound wherever the mesh is within it now, where `vertexError`
  left it next to nothing. This is what the seam pass of pieces that share a
  cut needs under `ErrorBound::Distance`: with the pieces' input around the cut
  as the reference, the strip is decimated as if the mesh had never been cut.
  `Mesh::DecimatePiece` adds the fill of a hole it closes to the reference.
  Such a run is single-threaded. **Python:** `simplify()`, `decimate_piece()`
  and `finish_seam()` take `reference_vertices`, `reference_faces` and
  `reference_max_error`; arrays that do not fit raise `ValueError`.
- **A limit on how far one collapse of the quadric bound moves the surface.**
  `ErrorBound::Quadric` holds the mean squared distance to the planes a vertex
  merged, so a single collapse can still move the surface well past the
  tolerance. `SimplifyParams::maxStep` (0 = no limit, the default) rejects a
  collapse whose faces are further from the faces they replace than that many
  tolerances, measured both ways, and one inside the surface whose faces fold
  over each other. It shortens the tail of the error for some more faces and a
  little time; it does not bound the error, which `ErrorBound::Distance` does.
  **Python:** `simplify()`, `decimate_piece()` and `finish_seam()` take
  `max_step`; a negative or non-finite value, or any value above 0 with
  `bound="distance"`, raises `ValueError`.
- **A `TriangleBVH` that is quick to build.** `TriangleBVH(mesh, leafSize,
  TriangleBVH::Split::Morton)` orders the faces along a Z-order curve and cuts
  the nodes by code bits, in place of the binned surface-area heuristic, which
  stays the default. The tree is built several times faster and queried
  somewhat slower: for a few queries per face. Both trees give the same
  answers, up to which of several equally near faces a nearest-point query
  names. **Python:** not bound, as the spatial indices are not.

### Changed

- **The second round of a distance-bounded run in parts gathers the input with
  less work.** Each chunk of that round is measured against the input under
  it, which is many times the chunk where the surface is flat. What belongs to
  it was collected in hash tables and sorted; it is now marked in sets of one
  bit per vertex and face, which take memory only where the chunk has some and
  are read back in order. A run on a large mesh is faster, most where flat
  places keep few faces; the output is the same. **Python:** no change.
- **A half-edge build is faster.** `HalfMesh::Build` found the pair of each
  edge by probing a hash table at random. It now lists the corners at the
  lower vertex of their edge, in the order of the walk over the faces, and
  reads the lists end to end. The structure it builds is the same, index for
  index, so every result is unchanged; the build takes less time and no more
  memory. Every operation that builds half-edges gains, hole closing on a
  large mesh with few holes the most. **Python:** no change.
- **Hole closing refines its patches with less work.** A sweep of the refine
  that changes nothing leaves the next sweep its edge table, the table is
  sorted without a second buffer, the adjacency of a collapse sweep is built
  only when an edge may collapse, and the holes are filled largest first, each
  by the next free thread. The fills are the same. **Python:** no change.
- **The distance bound tests input edges whole, and is faster.**
  `ErrorBound::Distance` held the quarter points of every input edge; it now
  follows each input edge at a changed vertex across the faces that replace
  it, along its whole length, and reuses the points where input edges cross a
  new edge to certify that edge against the input. It no longer keeps a record
  per edge point, which lowers its memory use. An input edge is tested by each
  collapse that changes the face that replaced one of its end vertices, and by
  each that changes a face the edge passes over in between: the edge is on
  record at such a face, and the record goes with the face from one round of
  a run in parts to the next. An edge that two pieces of the second round hold
  between them is handed over at one place, which both find from the mesh as
  the pass began: each piece holds its side up to there, whichever of the two
  changes. A run against a given reference follows the reference edges once
  before its first collapse, so the mesh it starts from has them on record
  too; one that runs out through the held outline of the mesh leaves by the
  same edge of the outline after every collapse, so what lies beyond is
  asked for no more of it than at the start. The output of
  a distance-bounded run differs from 0.5.3 by a few faces in a hundred; the
  quadric bound is unchanged. **Python:** no change to the interface;
  `simplify(bound="distance")`, `decimate_piece()` and `finish_seam()` return
  different faces than 0.5.3 for the same input.
- **A distance-bounded part begins under the quadric bound.** A run under
  `ErrorBound::Distance` without `vertexError` or a reference first decimates
  each part under the quadric bound, to about a third of each tolerance, which
  costs a fraction of the measured test. In that phase a vertex leaves its
  input place only while the place stays within its tolerance of the new
  faces: the quadric alone lets a lone spike go. A collapse of that phase in
  the upper half of its bound moves the surface by no more than half the
  tolerance, as `maxStep` measures it: those are the collapses that stray, and
  the others go without the test. The result is then measured whole
  against the input, both ways, as a collapse measures the faces it changes,
  and the run goes on collapse by collapse from what was measured. Where the
  measurement finds the surface out of tolerance, that phase is run again with
  the place held, and a part that does not settle is decimated as before. The
  guarantee is the same; a run takes less time and returns a fraction of a
  percent more or fewer faces. **Python:** no change to the interface;
  `simplify(bound="distance")` and `decimate_piece()` return different faces
  for the same input.
- **The distance bound orders and places by the faces as they are.** Under
  `ErrorBound::Distance` the quadrics only order the collapses and place the
  new vertex, the bound being measured. They were the sum over every face that
  ever merged at a vertex; they are now built again around each collapse from
  the faces as they are. The same measured bound is then met with a few faces
  in a hundred fewer. The quadric bound is unchanged. **Python:** no change to
  the interface; `bound="distance"` returns fewer faces.
- **The distance bound merges two vertices at one of them first.** Under
  `ErrorBound::Distance` two interior vertices merged at their optimal point,
  and at one of them only when the bound refused that. A merge at an endpoint
  changes the faces around the other endpoint alone, about half as many, and
  the measurement is over the faces that change: the endpoints are now tried
  first, the one with the lower error before the other, and the optimal point
  after them. A run is faster and returns a few faces in a hundred more; the
  bound holds as before, and the quadric bound is unchanged. **Python:** no
  change to the interface; `bound="distance"` returns different faces.
- **The distance bound does not measure a collapse far from its faces.** Under
  `ErrorBound::Distance` every candidate went to the measured test. One whose
  best point lies, in the mean over the planes of the faces around it, a
  tolerance or more off them is now left out before that test, which hardly
  ever took one. A run is faster and returns about one face in a hundred more;
  the bound holds as before, and the quadric bound is unchanged. **Python:** no
  change to the interface; `bound="distance"` returns different faces.
- **The distance bound passes a collapse it can prove without measuring.**
  Where the faces before a collapse and the faces after it are two height
  fields over the same outline, their largest gap bounds the distance between
  them both ways. Added to what the faces before stood for, it bounds the
  distance to the input: a collapse that stays within the tolerance by that
  sum is accepted without the two-sided measurement, which is what takes the
  time. It still follows the input edges at the vertices that change hands,
  for the record of the faces they pass over. The bound holds as before. A run is faster, most where the surface is
  flat; `vertexError` and `maxError` are upper bounds of what was spent where a
  collapse was passed this way. **Python:** no change to the interface;
  `bound="distance"` is faster and returns slightly different faces.
- **The second round of a distance-bounded run in parts sets up faster.** The
  reference of each chunk is gathered without a node per vertex, and the last
  pass runs its islands in parallel from a smaller size on. **Python:** no
  change to the interface.
- **A bounded run in parts wastes less on a piece that pinches.** Most parts
  of a large mesh touch themselves at a vertex of their outline, which the
  half-edge structure refuses: such a part was built once in vain and then
  repaired whole. The outline vertices are now split by their fans before the
  first build, in one pass over the faces of the part, and a pass of the
  second round under the distance bound lists who holds each input vertex on
  all threads. Both bounds are faster on a mesh of many parts, the quadric
  bound the more; the output is the same. **Python:** no change to the
  interface.
- **The distance bound tests a face whole only where the input ends under
  it.** A new face that touches an open edge and is turned more than 15 degrees
  against the input was tested whole every time. It now is where the input
  ends under the face: a vertex of an open input edge lies over the face or is
  held by it, an open input edge passes over it, or nothing of the input lies
  under its middle. The edges and vertices of the two surfaces speak for the
  inside of any other face, as they do away from the open edges. A run on a
  surface with many open edges is faster for it, with about as many faces.
  **Python:** no change of interface.
- **A distance-bounded run sets up and refuses faster.** Each kernel builds
  its tree over the reference with `TriangleBVH::Split::Morton`, and a
  candidate that the same input vertex refuses again is refused before the
  others are measured. A run in parts is faster, most where the mesh keeps few
  faces. The bound holds as before; the output of a
  distance-bounded run differs slightly, where two input faces are equally
  near a point. **Python:** no change to the interface;
  `bound="distance"` returns slightly different faces.
- **The second round of a distance-bounded run shares one reference where the
  mesh keeps few faces.** Where the first round leaves no more than an eighth
  of the faces, each face left stands for much of the input, and the chunks
  of the second round each gathered and indexed about the whole of it. The
  passes after the first now run against the working input as one reference,
  built once, and the vertices the chunks of the first pass shared are taken
  in chunks of their own before the last pass, which was one serial piece.
  Such a run is faster at several threads, uses no more memory, and returns
  slightly different faces; the bound holds as before. Any other run is
  unchanged. **Python:** no change to the interface.
- **A distance-bounded run is cut into smaller parts.** With `partFaces` left
  at 0, a run under `ErrorBound::Distance` takes parts of half the size of a
  quadric run, and is cut into parts from half the mesh size on. Its threads
  are then loaded more evenly. **Python:** no change to the interface.

### Fixed

- **A bounded run in parts no longer leaves an edge with four faces.** A part,
  or a chunk of the second round, holds a vertex of its outline once for each
  fan of its faces there. A collapse whose two ends each touched another copy
  passed the link condition inside the part, and left the survivor joined to
  that vertex twice once the part went back into the mesh. Such a collapse is
  now refused. Both bounds were affected in 0.5.3: `ErrorBound::Quadric`
  returned a mesh that needed a repair, and `ErrorBound::Distance` could run
  out of memory on it. A mesh has to pinch its parts often for this to happen;
  outputs that were manifold are unchanged. **Python:** no change to the
  interface.

## [0.5.3]

### Added

- **Hole closing with a physical limit and masks:**
  `Mesh::CloseHoles(const CloseHolesParams&, CloseHolesResult*)`. Limits by
  boundary edges, rim perimeter and rim diameter, the distance of the two rim
  vertices furthest apart (a hole stays open when any limit that is set is
  exceeded), `exclude` / `only` vertex masks, `fill` (triangulate, refine,
  refine and fair), `threads`, and per closed hole the added faces and the rim.
  `CloseHoles(maxHoleEdges, holesFaces)` behaves as before.
  **Python:** `close_holes()` gained keyword-only `max_perimeter`,
  `max_diameter`, `exclude`, `only`, `fill` and `return_info`, and
  `max_hole_edges` accepts `None` (no edge limit); `threads` is set by
  `decimate_piece()` and `finish_seam()` and not exposed on `close_holes()`.
- **Component removal by area, with a keep mask:**
  `Mesh::RemoveSmallComponents(const ComponentParams&)` with `minFaces`,
  `minArea` and `keep`. **Python:** `remove_small_components()` gained
  keyword-only `min_area` and `keep`, and `min_faces` now defaults to 0.
- **Array-level repair: `RepairArrays` and `Mesh::Repair(RepairParams,
  RepairStats*)`** (`Arrays.h`). Weld coincident vertices (bit-equal, or within
  `weldEpsilon`), drop degenerate faces, drop duplicate faces (the first copy
  stays), give every fan of a non-manifold vertex its own copy at the same
  position, and drop unreferenced vertices; each step has a switch. Survivors
  keep their relative order, copies are appended at the end, and the parallel
  result does not depend on the thread count. `displace` (default 0) moves
  split vertices and their copies toward the mean of their neighbours.
- **`Mesh::BuildHalfEdges()`** builds the half-edge structure only for input
  that needs no repair: it returns false and leaves the mesh untouched
  otherwise.
- **Origin maps.** `Mesh::vertexOrigins` and `Mesh::faceOrigins`, started by
  `TrackOrigins()` (`TracksOrigins()`, `ClearOrigins()`), name the source
  element of every output element. Every mutator keeps them: new elements are
  `NO_ID` and the pieces of a split face carry its origin. `RemeshIsotropic`
  and `Load` clear them and stop the tracking.
- **`Mesh::Simplify(const SimplifyParams&, SimplifyResult*)` and
  `SimplifyArrays`** (`Arrays.h`) with `target`, `vertexMaxError`, `locked`,
  `lockBoundary`, `lockBoundaryMask`, the shape guards `maxNormalChange`,
  `minAngle` and `regularize`, `repair`, `partFaces` and `threads`. It accepts
  non-manifold input and carries the per-vertex arguments onto split copies. A
  large mesh decimated by its bound alone is cut into spatial parts that are
  decimated in parallel with their borders frozen and then finished across the
  borders by a second round, which is cut in turn: the pieces of the strip
  around the borders run in parallel with the vertices they share frozen, and a
  last pass goes around those vertices. `threads` changes the time, never the
  result. A surviving vertex returns the smallest bound among its own and those
  merged onto it, also when a mask locked it. **Python:** `simplify()`
  gained keyword-only `min_angle`, `max_normal_change`, `regularize` and
  `threads`, which need a bound or a lock: without one the call raises
  `ValueError` for a value other than the default, where the C++ warns and
  ignores it; `partFaces` is not exposed.
- **Distance bound:** `SimplifyParams::bound = ErrorBound::Distance` measures
  input and output against each other: input vertices and the quarter points of
  input edges against the new faces, and new edges along their whole length
  against the input. A new edge is certified piece by piece down to the
  tolerance, so a bound far below the length of the input's edges still
  flattens flat ground. A new face that touches an open edge and is turned more
  than 15 degrees against the input under one of its corners is tested whole:
  where the input is torn, such a face can leave its own sheet across the gap
  while other sheets still cover its edges. An edge the bound refused is tried
  again after a collapse next to it. It keeps more faces and takes several
  times longer than the default `Quadric` bound. **Python:**
  `simplify(bound="distance")`.
- **Spent error carried across passes:** `SimplifyParams::vertexError` in,
  `SimplifyResult::vertexError` and `maxError` out, so several passes together
  stay within one bound. Under the distance bound the error returned at a
  vertex covers every edge at it. **Python:** `simplify(vertex_error=...)`;
  `info["vertex_error"]` and `info["max_error"]`.
- **`Mesh::DecimatePiece(const PieceParams&, PieceResult*)`:** `Repair`,
  `CloseHoles`, `RemoveSmallComponents` and the bounded `Simplify` in one call,
  with every per-vertex argument indexed by the input. A fill vertex takes the
  smallest positive bound of its hole's rim, and the repair stage does not weld.
  `threads` bounds every stage. **Python:** `decimate_piece()`.
- **Seam finish** of pieces decimated with their shared cut locked:
  `DecimatePiece` on the strip around the welded cut. **Python:**
  `finish_seam()`.
- **Python:** `repair()` gained a keyword switch per step, `displace` and
  `return_maps`; it reads float32/uint32 C-contiguous input in place and
  returns arrays that own the result, both without a copy. `simplify()` gained
  keyword-only `locked`, `lock_boundary`, `lock_boundary_mask`,
  `on_non_manifold` and `return_info`, and `target` now defaults to 1; with a
  bound or a lock it too reads float32/uint32 C-contiguous input in place.
  `close_holes`, `remove_small_components`, `remove_spurious_components`,
  `remove_long_edge_faces`, `remove_long_edge_faces_local` and
  `remove_long_edge_faces_capped` gained keyword-only `on_non_manifold` and
  `return_maps`; `remove_spikes`, `subdivide_faces` and
  `remove_vertices_and_fill` gained keyword-only `return_maps`. `remesh` with
  `vertex_sizing`, `subdivide_faces` and `remove_vertices_and_fill` still
  reject input that needs repair.

### Changed

- **Bounded `Simplify` runs on arrays and follows new collapse rules**, so its
  face counts and positions differ from 0.5.2. This covers the `vertexMaxError`
  overload and every `SimplifyParams` run with a bound or a lock. A vertex on an
  open edge never moves and leaves only along the boundary, while the input
  vertices its new open edge replaces stay within their bound of it (0.5.2 could
  move boundary vertices). An unlocked vertex may collapse onto a locked one
  unless that would create a new edge between two locked vertices. The guards
  are on by default (`maxNormalChange` 75 degrees, `minAngle` 5 degrees,
  `regularize` 1e-3), and a closed tetrahedron is left as it is. The half-edge
  structure is left empty and the output order differs. **Python:**
  `simplify(vertex_max_error=...)` changes the same way.
- **The implicit repair moves no vertex and does not weld.** Every half-edge
  operation on non-manifold input (`ListHalfEdgesSafe`) now runs `Repair`
  without welding and with `displace` 0, where 0.5.2 welded coincident vertices
  and moved split vertices by 1 % toward their neighbours. It still drops
  degenerate and duplicate faces and unreferenced vertices, preserving the
  order of what stays.
- **`repair()` in Python no longer displaces split vertices by default.** Pass
  `displace=0.01` for the previous displacement. The output order also differs
  from 0.5.2, since survivors now keep their relative order.
- **`CloseHoles` leaves zero-area slits open.** A hole loop that is a slit
  between coincident copies of a split vertex has no area to fill; 0.5.2's
  shift made it a thin quad filled by two sliver faces.
- **Bounded `simplify` accepts non-manifold input.** The binding no longer
  raises "requires topology repair" for `vertex_max_error`: the input is
  repaired in place and the bound follows onto the copies.
  `on_non_manifold="raise"` refuses such input instead.

### Known limits

- **The `Quadric` bound is not a distance guarantee.** It is the mean squared
  distance to the planes of the input faces merged at a vertex (the planes that
  hold an open edge in place steer the collapses and are not part of it). A
  thin fold can vanish within it; `ErrorBound::Distance` is the measured bound.
- **The `Distance` bound is measured at samples and edges, not at every
  point.** The inside of an input face and an input edge between its quarter
  points are not measured, and the inside of a new face is tested only at an
  open edge, for a face turned more than 15 degrees against the input. The
  inside of every other new face rests on its certified edges and on the input
  samples under it.
- **The `Distance` bound costs time and memory.** It takes several times as
  long as the `Quadric` bound and needs more memory, since each part keeps the
  input it started from, with a BVH, as its reference.
- **Cutting into parts costs faces along the borders**, a few percent at high
  reductions. A large `partFaces` gives one pass.
- **Several passes on one bound keep more faces than one pass**, since each
  pass can only spend what the passes before it left.

## [0.5.2]

### Fixed

- **Hole fills no longer blow up on needle, cap, and zero-area rims.**
  Thin-plate fairing (`FairMesh`, used by `CloseHoles`) clamps per-corner
  cotangents at `cot(3 deg)` without dividing by a vanishing cross product,
  solves `k >= 2` with the row-normalized operator so an extreme rim-to-patch
  weight ratio cannot swamp the factorization, and centres the locked positions
  for precision far from the origin (for every `k`, so `k = 1` output is not
  bit-identical to 0.5.1).
- **Holes that stayed open now close.** The refine sweeps (`FlipEdges`,
  `RemoveCaps`, `CollapseOk`) no longer recreate an edge that already exists,
  in the parent mesh or added earlier in the same sweep; two such flips left a
  zero-area pillow that the patch insertion rejected.
- **A hole loop passing twice through one point is filled lobe by lobe.** Holes
  meeting at a vertex that a native removal split into coincident copies
  (`RemoveFacesHalfEdge`, `RemoveVerticesAndFill`) merge into one loop;
  spanning it as one disk bridged the copies with a triangle folded onto its
  mirror image. Each lobe is now filled on its own and the copies are welded
  back into one vertex, which moves the last vertex into the freed index. A
  lobe whose edge would duplicate an existing edge through another copy leaves
  the loop open.
- **`RemoveVerticesAndFill` leaves open a loop that outlines its own
  component**, the `CloseHoles` rule, testing only the loops it opened.
- **`RemeshIsotropic` takes its features from the input, not from the coarse
  remesh.** Crease tagging reran on the current surface after every pass, so a
  coarse approximation of a smooth curved region crossed the crease angle and
  was locked as creases and corners. Features are now the input's crease edges
  (carried through split and collapse; a crease that flattens can flip, which
  drops its mark), its cone points, and fillets whose normal turn is
  concentrated well within the target length. Vertices on a curved crease
  project back onto the input crease. The `UVSphere__RemeshIsotropic` golden is
  regenerated (lower Hausdorff, no slivers).
- **`RemeshIsotropic` merges crease vertices crowded within `approxError`.** On
  rough scans a dense crease network held itself in place and the output stayed
  denser than the target. Two crease vertices closer than the collapse
  threshold now merge when the kept one lies within `approxError` of every face
  around the removed one; `approxError` (default a tenth of `edgeMinLength`)
  therefore applies to uniform remesh too.
- **`RemeshIsotropic` tests a queued collapse again once a neighbouring one has
  been applied.** Two collapses that were each valid could together flatten
  the face between them (a zero-area face on the boundary) or break the
  length, quality, and distance bounds each had passed.
  `TangentialSmoothing` refuses a crease slide that would stretch an edge past
  the split threshold, and `SplitLongEdges` stops when a midpoint rounds to an
  endpoint.
- **`Simplify` keeps near-singular quadrics on their edge.** The optimal point
  is accepted only when its estimated condition number is at most 1e4;
  near-singular creases slid a vertex up to 9% of the bounding-box diagonal
  outside the input. Fast mode respects `minEdgeLength` and returns early when
  already at the target.
- **`RemoveLongEdgeFacesCapped` always terminates.** Each face's probes end
  where they can no longer reach the mesh, the filter returns early when no
  face is finite, and past a 4-edge probe radius the step grows to half that
  radius (at least 1/1024 of the distance). A face tiny against the mesh needed
  ~1e16 probes, and stalled once a whole-unit step stopped advancing a double.
  Probes up to the default `reach = 4` are unchanged.
- **Half-edge bookkeeping.** `HeRemove` / `FRemove` / `FRemoveCorner` /
  `ERemoveOnly` fix tail-swap index updates, odd representatives,
  detached-border walks, and self-loop overwrites, and `HeRemove` clears the
  representative of a vertex left without an outgoing half-edge; `ERemove`
  returns the relocated survivor of a corner-face removal at the tail;
  `TriangulateHole` skips unfillable sub-spans and stops retrying when no face
  attaches; `FAddImpl` bounds-checks every corner first; `EEdges()` is empty on
  an empty mesh.
- **Texture arrays keep their layout through removals and saves.**
  `RemoveFaces`, `RemoveVertices`, and `RemoveUnreferencedVerticesArrays`
  classify the `faceTexcoords` / `faceTexblobs` layout once on entry: per
  removal, a per-vertex array whose size passed through `3F` or `F` was popped
  as per-face. Per-vertex UVs and blobs are swap-popped with their vertices.
  `SavePLY` and `SaveGLTF` use the same classification, so per-vertex blobs
  beside per-vertex UVs on a mesh with `V == F` are no longer written per face.
- **Loaders and writers.** `LoadGLTF` decodes index accessors at any
  `byteStride`, detects node cycles, bounds-checks accessors, flips the winding
  under a negative-determinant transform, and guards NaN colours; `LoadPLY`
  validates buffer sizes and clears partial state on failure; `SaveGLTF` saves
  the faces of an empty texture with their UVs and no image (with a warning)
  instead of failing; `SaveGLTF` / `SavePLY` / `ExportSeamEdges` handle empty
  input and report stream errors; `MeshIOOBJ` fixes an `INT64_MIN` negation,
  non-seekable streams, and `SaveOBJ` multi-group bounds; `GltfImageCodec`
  validates components and buffer sizes and compares extensions
  case-insensitively.
- **Spatial indices.** `TriangleBVH` leaves faces with a non-finite corner out
  of the tree (their NaN reached every box above them and could invalidate
  every query); `TriangleKdTree` sorts NaN centroids with a strict weak order.
- **Atlas footprints sit on texel centres.** `ChartFootprints` rasterizes masks
  at texel centres, at the exact `ceil(extent) + 2*gutter` size;
  corner-sampled masks sat half a texel off and let the packer close gutters
  along slanted edges.
- **Charting and packing.** `CutChartToDisk` splits every pinch vertex before
  cutting chords, and `FlattenChart` cuts transactionally; `PackAtlas` matches
  the `powerOfTwo` target in `fitToResolution` and centres a rotated
  degenerate chart on its swapped slot; `NextPow2`, `PackRectangles`,
  `EstimateSquareTextureSize`, `PackFootprints`, and the footprint page sizes
  avoid 32-bit overflow; `ParametrizeCharts` validates `faceChart.size()`;
  `AtlasCharting` propagates worker exceptions and clamps `seedExtraMult`.
- **Texture bake.** `DefragmentTexture` builds the half-edge mesh before
  snapshotting UVs and checks `MAX_TEXBLOBS` and zero-width outputs;
  `BakeAtlas` guards zero-area supersampling and no longer clamps off-page
  centroids onto borders; `ListTexPatchFaces` separates adjacent faces of
  different blobs.
- Smaller guards: `RemoveVertices` updates every corner of a degenerate face;
  `FSameVertices` syncs faces and compares sorted triples; `Join` keeps
  `deferFaceSync` on an empty target; `FixNonManifold` with
  `thMoveDuplicate > 0` drops face and vertex normals; `RemoveDuplicateVertices`
  guards huge-coordinate / tiny-epsilon cells; `OBB::GetAABB()` is empty for an
  empty OBB; `TQuadric` drops union type-punning; `HashCombine` avoids a
  `>> 33` on 32-bit `size_t`; `RasterizeTriangleBary`, `SampleImage`, and
  `StoreChannel` guard non-finite and out-of-range values; hole filling
  propagates worker exceptions; the repair filters refuse non-finite factors
  and accept vertices-only input (`RemoveSmallComponents`,
  `RemoveSpikesHalfEdge`); remesh treats every boundary edge as a feature
  whatever the shape of its face, counts feature degree in 32 bits, and guards
  zero-vector normalizations (as do `TestEdgeFlip`,
  `CheckVertexCanMoveOnCollapse`, and `Simplify`).

### Changed

- **`Mesh::VertexAttributesSwapPop(idx, tex)` takes the texture layout with no
  default.** Array removers pass `ClassifyTexLayout()`; half-edge native
  callers pass `{}`, since they drop the texture arrays in `InvalidateFaces()`.
  New public `Mesh::ClassifyTexLayout()` / `TexLayout` / `TexKeying`.
- **Python:** `remesh` accepts `approx_error` without `adapt`, as the crease
  merge tolerance (it used to raise `ValueError`); `pack_footprints`
  normalizes boolean and integer masks through `bool` (a value such as `256`
  was truncated to `0`); `remove_long_edge_faces*`,
  `remove_spurious_components`, `sample_points`, and `remesh`'s adaptive
  multipliers reject non-finite floats with `ValueError`; `unwrap` avoids a
  32-bit overflow in its padding check. Every op above inherits the C++ output
  changes with no signature change; `close_holes` and
  `remove_vertices_and_fill` may weld coincident vertices, shifting the
  indices after each welded one.
- **Tools:** the example CLIs validate finite parameters, empty meshes, and
  integer bounds, and report save and bake errors.
- **Build:** OpenCV is scoped to `core` / `imgproc` / `imgcodecs`; the Python
  build picks the `x64-linux-pic` triplet on x86_64 Linux by querying
  `OS_PLATFORM`, appending to an existing `VCPKG_OVERLAY_TRIPLETS`; Windows
  builds set `WINDOWS_EXPORT_ALL_SYMBOLS`; `HalfMesh.cpp` builds
  warning-free. Tests link halfmesh ahead of third-party archives (TSan saw
  OpenCV's `shared_ptr` release), and a suppression file covers OpenCV's codec
  registry.

## [0.5.1]

### Fixed

- **`LoadPLY` rejects face indices past the vertex count.** A malformed file
  wrote out of bounds in the half-edge build; the OBJ and glTF readers already
  refused one.
- **`LoadPLY` converts each face's UVs with its own texture's size.** The
  texture ids were read after the UVs were un-normalized, so every face was
  scaled by texture 0: a multi-page PLY whose pages differ in size (openMVS
  shrinks its last page) loaded with wrong pixel UVs on the other pages.
- **`LoadGLTF` keeps vertex colors only when every primitive has `COLOR_0`.**
  An uncolored primitive before a colored one left its vertices with
  uninitialized colors in a full-length array.
- **Cut-to-disk counts a pinched chart's boundary loops.** At a vertex where the
  boundary touches itself `AllBoundaryLoops` kept one successor, so a walk could
  chain both lobes into one open "loop" and pass a non-disk as a disk; the loops
  are now simple cycles covering every boundary half-edge. Charts without a
  pinch are unchanged.
- **The exact weld (`RemoveDuplicateVertices(0)`) merges `-0` with `+0`**, as
  the grid-snap weld always did.
- **`ParametrizeCharts` rethrows a chart worker's exception** once the pool
  drains, instead of leaving that chart's UVs unwritten in silence.
- `BakeOntoAtlas` refuses `resolution == 0` (it cannot auto-size) instead of
  baking 0x0 pages; the BVH frees its build-only centroids;
  `FTexcoordsUnNormalizeFlipY` subtracted the x half-pixel from v (both are 0.5,
  so no result changes).

### Changed

- **`TriangleKdTree::Build` and `TriangleBVH::Build` are private**: a tree is
  built once, by its constructor, over the mesh it keeps. A second `Build`
  corrupted a KD-tree's root, and its `Mesh` argument shadowed the one the
  queries read.
- **`math::RayTriangleIntersect` drops its `pbary` parameter**, which it never
  wrote; `RayTriangleIntersectBarycentric` returns the barycentrics.
- Contracts stated with `ASSERT`: `Mesh::Empty` asserts only the real invariant
  (vertices without faces are a valid mesh), and asserts now cover `ESplit`'s
  boundary representative, `VRemoveOnly`, the half-edge build's indices,
  `NearestPoint`'s radius, `RoundPageSize`'s range and `NormalizeChartDensity`
  (was `<cassert>`).
- **Python:** `simplify` rejects a NaN or infinite `target` and a negative or
  non-finite `aggressiveness`, `remesh` a non-finite `edge_length`;
  `subdivide_faces` takes a boolean `selected` only and `pack_footprints`
  boolean or integer masks (an empty one is left unpacked); new
  `Mesh.has_texture`; `Mesh.save` documents that `binary` applies to PLY only.
  `docs/PYTHON.md` lists `faceChart`/`chartPage` and the numpy one-liner
  queries as deliberately absent.
- **Tools:** the example CLIs reject malformed or NaN numbers with an error
  instead of terminating, and `unwrap` checks `resolution` and `padding` like
  the Python binding.
- **Build:** `HALFMESH_BUILD_PERF=ON` with `HALFMESH_BUILD_TESTS=OFF` builds the
  perf harness only; MSVC compiles with `/utf-8`, and `HALFMESH_ARCH` names its
  `/arch` level (`HALFMESH_NATIVE` adds AVX2 on x64 only); the BFF benchmark
  pins geometry-central to a commit and `HALFMESH_PMP_DIR` (default empty)
  replaces the `$HOME` guess; benchmark area distortion reports "—" when unset,
  and the report folder is created.

## [0.5.0]

### Added

- **Footprint packing.** `PackFootprints` (`RectPacking.h`) packs binary masks
  by their footprints instead of their bounding rectangles: bottom-left first
  fit on a block grid over per-row free intervals, both orientations
  (winding-preserving rotation), pages cropped to their content. openMVS's
  texturing packs its patches with it.
- **`PackAtlas` packs chart footprints by default**
  (`AtlasParams::packFootprints`, also driving the fit-to-resolution search):
  triangle coverage 0.291 → 0.502 on `mesh.ply` at 1024 (xatlas 0.415), 0.387
  → 0.637 on a 200k-face Truck at 4096 (xatlas 0.614), at 1.4 s and 13 s of
  packing. `occupancy` is then footprint area over page area. The segment
  quality ratchet now tracks `coverage`.
- **`Mesh::SubdivideFaces`**: selective 1-to-4 midpoint subdivision with
  red-green closure (moved from openMVS's mesh refinement, which now calls it).
- **`Mesh::SamplePoints`**: area-uniform random surface sampling, optionally
  colored from the texture (moved from openMVS).
- **`PushPullFill`** (`Util/Raster.h`): fills every texel a mask leaves out by
  push-pull over a box pyramid (moved from openMVS's texturing).
- **Wavefront OBJ I/O** (`Mesh::LoadOBJ` / `Mesh::SaveOBJ`, and `.obj` through
  `Load` / `Save`): streamed blocks parsed in parallel in two passes (count,
  place, parse), correctly rounded floats (fast_float) written in their shortest
  round-trip form, so a save → load cycle is bit-exact; every index form,
  polygons triangulated facing their normal, line continuations, xyzrgb vertex
  colors, MTL materials with `Kd` and `map_Kd` (a material without a loadable
  map keeps its color as a one-texel texture), one `vt` per distinct UV of a
  vertex on save. Against openMVS's previous codec, which it replaces: 26 M
  faces saved in 0.82 s instead of 29.8 s and loaded in 0.99 s instead of 30.2
  s. New dependency: `fast-float` (header-only, private).
- **`Mesh::IsWatertight`**: closed, edge-manifold, consistently oriented, by an
  O(F) bucket pass over the directed edges, read-only (moved from openMVS, which
  only checked for boundary vertices).
- **`Mesh::ComputeVolume`**: the enclosed volume referenced to the bounding-box
  center, in double over fixed blocks (exact far from the origin, independent of
  the thread count), and **`ComputeVolume(plane)`**: the volume between the
  surface and a plane, split into the parts above and below it (fill and cut of
  an open surface such as a stockpile).
- **`Mesh::Join`** (attributes kept when both meshes carry them, textures
  concatenated, a live half-edge structure appended without a rebuild) and
  **`Mesh::SubMesh`** (faces with every attribute and only the textures they use;
  a hashed renumbering for small selections), moved from openMVS.
- `atlasbench --pack-footprints`, and the bench builds on Windows (peak RSS
  through `GetProcessMemoryInfo`).
- **Python:** `pack_footprints`, `subdivide_faces`, `sample_points`,
  `is_watertight`, `compute_volume`, `sub_mesh`, `Mesh.join`, `.obj` in
  `Mesh.load` / `Mesh.save`, and `unwrap(..., pack_footprints=True)`.

### Changed

- **Built with the newest C++ standard the compiler supports** (C++23, else
  C++20, the minimum), the rule openMVS follows, unless the including project
  sets `CMAKE_CXX_STANDARD`; the exported target requires at least that
  standard. `BS::thread_pool` changes layout with the standard (it stores its
  tasks in `std::move_only_function` from C++23 on), so a consumer built with a
  different one held two definitions of the class, and on Linux called its own
  worker on the library's pools.
- **Test-only code is compiled only into test builds** (`HALFMESH_TEST_HOOKS`,
  on automatically with `HALFMESH_BUILD_TESTS`, `_PERF` or `_BENCH`). A shipped
  library no longer counts every half-edge build and face harvest in shared
  atomics, times every `RemeshIsotropic` pass, or tests a stats pointer inside
  the segmentation merge loop. Removed from release builds:
  `HalfMesh::BuildCount` / `ResetBuildCount` / `FFacesCount` /
  `ResetFFacesCount`, `Mesh::RemeshStats` and `RemeshIsotropic`'s `stats`
  argument, `Mesh::ValidateHalfMesh`, `Mesh::ValidateVertexFaces`,
  `TriangleBVH::Height` / `MaxLeafSize` and `PriorityQueue::IsFaultless`.
  Outputs are unchanged.
- **`HalfMesh::alwaysEven` is replaced by `AllRepresentativesEven()`**, an exact
  O(V) scan, instead of a flag every representative write kept up to date
  (`SetVHalfedge` is gone) and that could only be trusted when true.
  `GuaranteeAlwaysEven()` scans before it rebuilds.

## [0.4.2]

### Fixed

- **`CloseHoles` no longer caps fragments back to back.** A loop that outlines
  its own connected component was filled like a hole: an isolated triangle's
  three edges are all boundary edges, so its 3-loop was triangulated with the
  triangle reversed, and a flat fragment's outline got a coincident copy with
  other diagonals. A loop whose vector area reaches 3/4 of its component's
  surface area is now left open; holes in a surface score far less (a cube
  corner 0.58, a hemisphere 0.5). On a 3.9M-face mesh extracted from Gaussian
  splats of Tanks and Temples Barn (2026-10-05), with
  ~4,000 small fragments, opposite-winding duplicate pairs fell from 1,747 to 0
  and position-coincident faces from 1,756 to 4 (slivers between the two copies
  of a split non-manifold vertex, unchanged by this fix); holes closed fell
  from 10,111 to 7,387. `RemoveVerticesAndFill` is unchanged.
- **Python:** `close_holes` follows; signature unchanged.

## [0.4.1]

### Performance

- **Chart segmentation no longer goes quadratic on a mesh with one dominant
  chart.** `DevelopableMerge` re-queued every stale heap entry at its new cost,
  though the merge that made it stale had already pushed the same pair fresh, so
  each merge a large chart absorbed added another copy of every pair around it.
  Stale entries are now dropped. Output is bit-identical (golden corpus
  unchanged); on a 147k-face production block mesh the unwrap fell from 2,346 s
  to 68 s, and heap pops per merge call from 60M to 0.47M.

## [0.4.0]

### Long-edge face filters

- **`RemoveLongEdgeFaces(factor)`** holds the global `percentile95(edgeLength) *
  factor` edge pass that `RemoveSpuriousComponents` used to run first.
  `RemoveSpuriousComponents` is now the component pass alone (drop components
  whose bounding-box diagonal is under `percentile55(edgeLength) * factor`), so a
  caller wanting the old cleanup calls both, in that order. The component cutoff
  is then measured on the mesh the edge pass leaves behind rather than on the
  original, which lowers it by a few percent (on `truck.ply` at the default
  factor this keeps 159 more faces out of 170k removed).
- **`RemoveLongEdgeFacesLocal(factor, rings = 3)`.** Removes faces whose longest
  edge exceeds `factor` × the local edge scale: a vertex's scale is the median
  length of the edges inside its k-ring (every edge with an endpoint at BFS depth
  `< rings`), a face's scale is the largest of its three vertex scales. A
  uniformly sparse surface keeps its own scale and survives; a face that spans
  between denser regions does not. Vertex scales are computed in parallel.
- **`RemoveLongEdgeFacesCapped(factor = 2, reach = 4, cone = 0.35)`.** Removes
  long-edged faces (longest edge > `factor` × the median longest edge) that cap
  a cavity: probes on both sides of the centroid along the normal, at 0.5, 1,
  2, …, `reach` × the longest edge, hit when the nearest mesh surface lies
  within `cone` × the probe distance (`cone` must stay below 1, or the face's
  own plane would count). A lid across an open box or a sheet under a chassis
  has surface behind it and goes; a coarsely sampled real surface has nothing
  behind it and stays, which no edge-length statistic can tell apart. Probes run
  in parallel on a `TriangleBVH`.
- **Python**: `hm.remove_long_edge_faces(v, f, factor)`,
  `hm.remove_long_edge_faces_local(v, f, factor, rings=3)`,
  `hm.remove_long_edge_faces_capped(v, f, factor=2, reach=4, cone=0.35)` and
  `hm.remove_spurious_components(v, f, factor=2)` each return
  `(vertices, faces, removed)` with unreferenced vertices dropped, like
  `remove_small_components`; `removed` counts faces. `capped` raises `ValueError`
  for a non-finite parameter or a `cone >= 1` instead of the C++ warning and
  no-op.

### Caller-supplied remesh sizing field

- **`RemeshParams::vertexSizing`.** An optional per-vertex target edge length for
  `RemeshIsotropic`, taken over any contiguous float buffer (`std::span<const
  float>`; empty = none), one entry per vertex as the half-edge build leaves them.
  The split, collapse and tangential-smoothing passes grade against it exactly as
  they do against the curvature field.
- A sizing field constrains edge length, so the two sources combine as constraints
  do — by keeping the more restrictive. With `adapt` off the caller's field is the
  whole grading; with it on the curvature field is built first and the two are
  intersected per vertex, so a caller can ask for no face coarser than it allows
  and none so coarse it leaves the surface by more than `approxError`.
- `SetEdgeLength` is still required: the validation and the passes that never
  consult the field read the scalar bounds, and the field's own mean is the natural
  value. One such pass is the degenerate-face guard, so targets below
  ~`edgeMinLength/6` are not honoured. A wrong-sized field, or one holding a
  non-positive or non-finite target, is refused whole with a warning; the remesh
  then runs as if it had not been supplied — uniform, or still curvature-graded
  under `adapt`, since refusing one field says nothing about the other.
- Being per vertex is what makes a target stated in image pixels expressible
  (`targetEdgePx / footprint_v`), so a surface a camera sees from varying distance
  is remeshed uniformly where it is measured rather than where it is stored.
- **Python**: `hm.remesh(..., vertex_sizing=None)` takes the field as an `[N]`
  float32 array. It is read-only, so the return stays the usual `(v, f)` and the
  input is never mutated. A wrong shape, a non-positive or non-finite entry, or
  input that requires topology repair (which may invalidate per-input-vertex
  indexing) raises `ValueError` rather than warning and remeshing uniform.
- **Python**: `hm.remesh(..., adapt=False, approx_error=0.0,
  min_adaptive_mult=0.25, max_adaptive_mult=4.0)` exposes curvature-adaptive
  sizing, so the intersection of the two fields is reachable from Python. The
  multipliers default to `SetAdaptive`'s usable range rather than the struct's
  `1.0`/`1.0`, which would pin the field flat and make `adapt` a no-op. Passing
  `approx_error` without `adapt=True` raises `ValueError` instead of silently
  remeshing uniform.

### Per-vertex decimation error bound

- **`Simplify(..., vertexMaxError)`.** An optional per-vertex collapse-error
  bound (a squared distance) in the exact mode: an edge collapses only while
  the mean squared distance of its optimal point to the planes its merged
  quadric holds (the QEM error over `TQuadric::Weight()`, the accumulated plane
  weight) is within the smaller bound of its endpoints; the merged vertex keeps
  that bound, and a bound of zero or less (or NaN) locks its vertex. Alone
  (`decimateRatio == 1`) it runs the decimation until no edge passes; with a
  face target it stops at whichever comes first. The queue still orders by the
  raw QEM error, so unbounded results are unchanged.
- The bound is a mutable `std::span<float>` over the caller's buffer, in/out:
  nothing is copied, the buffer is compacted in place alongside the vertices,
  and on return its first `vertices.size()` entries are the surviving
  vertices' bounds. A wrong-sized buffer, or one passed with `minEdgeLength`
  or `aggressiveness`, is refused with a warning and the decimation runs
  unbounded — never indexed out of.
- `TQuadric::Weight()` — the accumulated plane weight (the trace of the 3x3
  block), which turns the raw QEM error into a mean squared plane distance.
- **Python**: `hm.simplify(..., vertex_max_error=None)` takes the bound as an
  `[N]` float32 array and returns `(v, f, vertex_max_error)` — one bound per
  surviving vertex — instead of the usual `(v, f)`. The input array is copied,
  never mutated. A wrong shape, `aggressiveness > 0`, or input that requires
  topology repair (which may invalidate per-input-vertex indexing) raises
  `ValueError`.
- The existing three-argument `Simplify` overload remains exported, preserving
  existing calls and binary compatibility; bounded calls use the new
  four-argument overload.

### Fixed: one degenerate chart could collapse the whole atlas

`NormalizeChartDensity` bounded a chart's UV *area* but not its *extent*. A
chart with negligible area over a huge extent — what `cutToDisk` produces when
it slits a tube into a ribbon — was passed through unnormalized, because the
guard tested area compression (`sqrt(worldArea/uvArea) > 1e4`) and, when it
fired, skipped the chart entirely. `PackAtlas`'s degenerate rescue does not
catch that shape either (it tests for a zero-width or zero-height rect; a
ribbon has a large `w` and a small-but-positive `h`), so the chart reached
`fitToResolution`, whose **max-dimension** term then shrank every *other*
chart until the widest one fit. Nothing errored, and `occupancy` still read
plausibly — only `coverage` showed the damage.

The bound is now on the chart's scaled **extent**: the page when the atlas
must fit one, `D·sqrt(worldArea)` for a degenerate flatten. Measured at
4096²/padding 2, triangle coverage before → after:

| mesh / knobs | before | after |
|---|--:|--:|
| Ignatius (471 814 f), defaults | 0.1891 | **0.2484** |
| Ignatius, `foldRescueSlits=2` | 0.0200 | **0.2292** |
| Ignatius, `foldRescueSlits=1` | 0.2292 | 0.2292 |
| Ignatius, `cutToDisk` | 0.2668 | 0.2668 |
| Truck (476 690 f), defaults | 0.2334 | 0.2334 |
| Truck, `cutToDisk` | 0.2412 | 0.2412 |

Only the two arms that actually had an over-page chart move; the other four
are bit-identical, chart counts included.

The gate fires only when a chart does not *earn* its extent with area
(`rawExtent > R·sqrt(uvArea)`) — a mesh with few charts has charts that
legitimately span the page, and clamping those costs the 2-chart Cone 3.2 % of
occupancy. **`R` is 16**, calibrated over every chart of six 4096² arms across
two PGSR splat→mesh scenes plus the 5-mesh quality corpus, split by whether a
chart actually exceeds the page: charts that legitimately do measure
**1.4–1.9**; healthy charts sit at p50 2.1, p99.9 12–15; the ribbons that
collapse an atlas measure **55–606**. Since the ratio is `sqrt(aspect)`, `R`
is a bound on the square root of a chart's aspect — `16` admits 256 : 1.

Because the gate only ever judges charts already wider than the page, it is
not a universal aspect bound: `cutToDisk` emits thousands of legitimate small
high-ratio ribbons (max ratio 1 700 on Truck, 1 244 on Ignatius) that never
reach the clamp, and squashing those is what cost an aspect-8 bound 9.7 % of
Truck's coverage.

This removes a chart's ability to tax its siblings. It does not by itself
remove the ribbon, which still occupies a page-wide slot — the distortion bar
below is what dissolves it. Present in 0.3.0 as well; this release's
segmentation change is what first made a real mesh reach it.

### Fixed: per-size padding priced the fit solve at the wrong tier

`tinyChartSide` / `debrisChartFaces` pick a chart's gutter from its size, and
`fitToResolution` rescales every chart before packing — so the tier depends on
the very scale the fit is solving for. The solve read the tier off the
**unscaled** size while the probe and final packs read it off the **scaled**
one, and the shrink loop only ever shrinks: an over-priced solve had no way
back, and the atlas shipped under-scaled with nothing warning. The solve now
iterates to a fixed point on the tier assignment (a step function of the scale,
so it settles in one pass; a chart on a tier boundary can 2-cycle, and the
smaller scale — the one whose gutters the pack can afford — wins).

Only reachable with a per-size knob on: with both off `ChartPad` ignores chart
size, the solve is scale-invariant, and the result is byte-identical to before.
On the regression fixture the old path solved 0.1014 where the consistent one
solves 0.1951 — **52 % of the scale, and 3.7x less coverage** (0.164 against
0.609).
The knob tests previously ran only with `fitToResolution` OFF, which is the one
setting the shipped `GenerateAtlas` / `unwrap()` path never uses; a test now
covers the combination.

### Fixed: the fit stopped at the first scale that packed, not the largest

`fitToResolution` solves for a global UV scale analytically, targeting 82 % of
one page to leave slack for skyline waste. That is an *estimate* of the largest
scale that fits, and real chart shapes land on either side of it. The loop that
followed only ever shrank: it stepped down until the pack fit and stopped
there. An atlas whose estimate came in high therefore forfeited its entire
shrink step — clamped to at most ×0.95, so ~10 % of the page area — while one
whose estimate came in low kept the full 18 % slack, and neither was
recoverable. `fitScale` was correspondingly not comparable between two
atlases: it recorded which side of the estimate the answer fell on as much as
any property of the charts.

The fit now brackets from the estimate in whichever direction it was wrong and
bisects, returning the largest scale that packs one page to under 1 %. Bounded
at 11 rect-only probes, against 8 before. `AtlasResult::fitAttempts` counts
them and its documented meaning changes accordingly.

**This is a default-output change** — the first in this release to move the
atlas on meshes with no knob set at all. Any atlas whose analytic estimate was
not already within one bracketing step of the maximum now packs at a larger
scale and higher coverage. See the Truck-class sweep in docs/BENCHMARKS.md §4
for the two-scene numbers.

### Fixed: a flip-free but unusably stretched chart shipped unchecked

The flip repair split a chart for over-distortion only when the caller set
`developableMaxUvDistortion`, whose default is `0` — and at that default it
applied no distortion check at all. Any map that was injective shipped,
however badly stretched. Meanwhile the injectivity fallback ladder in the same
file refuses to *ship* a map whose area-weighted symmetric-Dirichlet exceeds
200. The two disagreed about what is shippable, and the repair's acceptance is
the one that decides — so charts the ladder would have rejected reached the
atlas, where nothing downstream can fix them. Only a split can, and only
upstream, while the chart can still be divided.

Worst shipped per-chart symmetric-Dirichlet at 4096²/padding 2 (4.0 is perfect
isometry; the count in parentheses is charts above the bar):

| mesh / knobs | before | after |
|---|--:|--:|
| Ignatius (471 814 f), defaults | 3.3e8 (31) | **22 390** (12) |
| `mesh.ply`, `cutToDisk` | 18 288 (3) | **1 533** (1) |
| `mesh.ply`, `cutToDisk` + `carve=2` + `slits=2` | 5 373 (2) | **167** (0) |

On the Ignatius default arm that is a 14 900× reduction in the worst chart for
199 extra charts out of 78 123 (+0.25 %), and it *raises* coverage, 0.2484 →
**0.2515**. The widest chart in that atlas drops from 2 071 texels to **640**
of 4 096, and on the `foldRescueSlits=2` arm from 1 961 to **244**: the
page-spanning chart that survived the extent gate above was an over-stretched
chart all along. Splitting it dissolves the ribbon instead of merely capping
it, which is why coverage goes *up* — the charts being split were the ones
hogging the page.

`developableMaxUvDistortion` now *tightens* that bar rather than switching the
check on: `0` selects the internal ship-ability bar, and any explicit value
replaces it. The mandatory sliver guard is unchanged, so degenerate
near-zero-area input still cannot runaway-split.

The bar is a floor, not a guarantee: 12 charts on the Ignatius arm and 1 on
`mesh.ply` + `cutToDisk` still ship above it. The repair stops short by design
on input a split cannot fix — the sliver guard, the `4·F` runaway cap, and the
planar fallback for charts with no usable boundary loop all decline to
subdivide further. That residual is not diagnosed further here.

**Default-output change**, and not always a free one. Charts above the bar are
bisected, which costs charts and therefore global fit scale — and `coverage`
scales with the *square* of that scale. Where the split also frees page-hogging
extent, coverage rises; where it does not, the trade runs the other way:

| arm | coverage before | after | widest chart (of 4 096) |
|---|--:|--:|--:|
| Ignatius, defaults | 0.2484 | **0.2515** | 2 071 → **640** |
| Ignatius, `foldRescueSlits=2` | 0.2292 | **0.2534** | 1 961 → **244** |
| Ignatius, `cutToDisk` | 0.2668 | 0.2629 | → 293 |
| Truck, defaults | 0.2334 | 0.2334 | → 140 |
| `mesh.ply`, `cutToDisk` | 0.4561 | 0.3779 | → 1 233 |

Four of the five arms improve or hold. The `mesh.ply` row is the price of not
shipping texels that mean nothing: there the split adds charts without
releasing any page-hogging extent, so the fit scale — and with it coverage —
drops. Meshes with no chart above the bar are unaffected: every
`tests/data/golden/` fixture is byte-identical.

### Changed: an unsatisfiable distortion budget is refused, not obeyed

`ParametrizeParams::developableMaxUvDistortion` is an area-weighted
symmetric-Dirichlet budget whose floor is 4.0 — a perfectly isometric map. A
value in **(0, 4]** can therefore be met by no chart at all, so it used to
bisect every chart in the mesh toward one chart per triangle. It is now
reported once and ignored, and the run continues on the internal
ship-ability bar, the same way a mis-sized remesh sizing field is refused
whole. 0 still means "use that bar" rather than "off"; there is no way to
disable the check.

### Added: atlas layout diagnostics

`AtlasResult` gains four fields, exposed to Python from `unwrap()`. Each
answers a question the return value previously could not, and each was a real
integration cost — all three had to be reverse-engineered from a written PLY.

- **`fitScale`** (`fit_scale`) — the single global scale fit-to-resolution
  applied: the largest scale whose charts pack one page, with
  `k = min(k_area, (resolution − 2·padding)/maxDim)` seeding the search. Read
  together with `maxChartExtent`, a `fitScale` far below its area-driven value
  separates *"charts are small because there are many"* from *"charts are
  small because ONE chart forced a shrink"* — the failure mode fixed above.
  Compare it against `maxChartExtent`, not against another atlas's `fitScale`:
  two atlases are optima of different packing problems.
- **`maxChartExtent`** (`max_chart_extent`) — widest unpadded chart side in
  texels. Read against `width`, it names the offending chart directly.
- **`minPadding` / `chartsPaddingReduced`** (`padding_applied{nominal, min,
  n_charts_reduced}`) — the narrowest gutter actually applied and how many
  charts got it. With the per-size padding knobs on, selected charts get 1
  texel while the nominal `padding` still reads 2. That difference decides
  whether the atlas can be mipmapped — halving resolution averages 2×2 texel
  blocks — and nothing in the result had reported it.

### Added: triangle coverage metric

`AtlasResult::coverage` — the fraction of the texel budget actually under UV
geometry, as opposed to `occupancy` (padded-rect fill, which reads high with
many small charts). Available from Python `unwrap()`; `atlasbench` reports the
same quantity as `occupancyTri`.

### Added: four opt-in segmentation and packing knobs, all default off

None of these changes default output. All four measured on both mesh classes
(`docs/BENCHMARKS.md` section 4); none earns a default.

- **`ParametrizeParams::repairCarveRings`** (default `0`) — a folding chart is
  first split by carving off the faces within N `TopoNeighbor` rings of the
  diagnosed failure, one small extra chart instead of a blind-bisection
  cascade, falling back to bisection when the failure is not localized (region
  ≥ half the chart). Termination guarantee unchanged. Moves the chart count
  −3.7 % on `tests/data/mesh.ply`, −0.2 % on a Truck-class mesh.
- **`ParametrizeParams::foldRescueSlits`** (default `0`) — a folding chart is
  cut from its worst interior vertex to the boundary and re-flattened, up to N
  times, before any split, so it can ship as ONE chart with an extra seam
  instead of ≥ 2 padded rects. Lives inside `FlattenChart`, so the repair
  verdict and the shipped map agree on every path. **The knob is not
  monotone and can cost charts.** The repair and the post-repair merge run as
  an iterative loop, so changing the split predicate perturbs which partition
  enters the next round, and the fixed point can land either way. Measured on
  `tests/data/mesh.ply` through the `GenerateAtlas` path at 4096²/padding 2
  with `cutToDisk` off (with it on, the same knob reads −9.9 % on this mesh —
  `docs/BENCHMARKS.md` §4), `foldRescueSlits` 0 → 1 → 2 → 3:

  | slits | 0 | 1 | 2 | 3 |
  |---|--:|--:|--:|--:|
  | charts | 2708 | 2734 | 2852 | 2766 |
  | coverage | 0.3732 | 0.3792 | **0.3388** | 0.3779 |

  Every value with the knob on costs charts, and `2` is a sharp local dip in
  both. It reduces charts on the Ignatius class and hurts here — measure on
  your own meshes before enabling it, and do not assume more slits is better.
- **`AtlasParams::tinyChartSide` / `debrisChartFaces`** (default `0`) — charts
  under an unpadded-bbox-side or face-count trigger get a 1-texel gutter
  instead of the uniform `padding`, so a uniform gutter stops being a
  multiplicative tax on exactly the charts that matter least. Packing-only —
  never changes the chart partition. Whether they beat a simple global
  `padding=1` is mesh-dependent and not predictable from chart statistics: on
  two same-class Truck/Ignatius scenes at identical partitions, `tiny=8,
  debris=16` won on one (0.3808 against 0.3472) and lost on the other (0.3374
  against 0.3910). Measure the pair. Coverage is texels, not bake quality —
  `padding` 2→1 is unmeasured against a bake.

### Changed: post-repair merge remembers pairs that re-fold

Always on, no knob. A candidate pair that demonstrably re-folds after merging
is memoized (keyed by the two sides' smallest global face ids, invariant under
relabelling) so later merge rounds never retry it, removing
accepted-then-resplit churn from the merge↔repair rounds. **This is a
default-segmentation-output change**: chart counts on meshes with fold/re-merge
churn may differ slightly (`tests/data/mesh.ply`: 2816 → 2779). `tests/data/golden/`
fixtures are unaffected — no re-freeze.

Known limitation, now measurable: the repair reports *that* a merged chart
split, not *which* merge folded it, so a chart built by a chain of merges
blacklists one pair per merge and the surplus blocks pairs that never folded.
That can only raise the chart count. `AtlasSegmentStats::MergeRound::
refoldedPairsCollateral` counts the surplus per round.

### Python and CLI

- `remove_spikes(v, f, max_iterations=100)` and
  `remove_vertices_and_fill(v, f, vertex_indices)` bind the 0.3.0 repair ops
  `RemoveSpikes` and `RemoveVerticesAndFill`, which had no Python binding;
  `remove_spurious_components` is listed with the long-edge filters above.
  `remove_vertices_and_fill` takes a 1-D integer index array and raises
  `ValueError` for a boolean mask or float array (which would forcecast to wrong
  indices), an out-of-range index (which the C++ call drops silently), or input
  that requires topology repair.
- `pack_rectangles(sizes, page_size=1024, mode="grow", ...)` and
  `estimate_square_texture_size(sizes, multiple=0, target_occupancy=0.9)` bind
  the 0.3.0 mesh-independent packer (`RectPacking.h`). They take an `[N,2]`
  integer `(width, height)` array. The packer returns a dict with per-rect
  `rects` (`x, y, w, h`), `page`, `rotated` and `packed` arrays in input order,
  plus `pages`, `n_packed`, `width`, `height`, `packed_area` and `occupancy`.
  `mode` is `"grow"`, `"single"` or `"multi"` (`GrowSinglePage`,
  `FixedSinglePage`, `FixedMultiPage`). It raises `ValueError` for:
  - a non-integer `sizes` array
  - a negative or out-of-range size
  - a non-positive `page_size`
  - a `max_page_size` combined with a fixed mode, which never reads it
- `docs/PYTHON.md` now also lists the C++ features that are deliberately not
  bound. A test fails if a native function is missing from
  `halfmesh.__all__`.
- `unwrap()` gains `repair_carve_rings`, `fold_rescue_slits`,
  `tiny_chart_side`, `debris_chart_faces`, plus `max_cone_error`
  (→ `developableMaxConeError`), `cut_to_disk` (→ `cutToDisk`) and
  `max_uv_distortion` (→ `developableMaxUvDistortion`). All default to the
  C++ defaults and are behavior-preserving. `cut_to_disk` is the chart-count
  reducer on hole-riddled MVS meshes.
- The binding's `padding` default drops 4 → 2, matching `AtlasParams::padding`.
  The binding was silently overriding the documented C++ default; the doubled
  gutter cost a texture consumer 1.26 dB of bake PSNR at 4096² (bug fix, not a
  tuning change).
- `atlasbench` gains `--repair-carve-rings`, `--fold-rescue-slits`,
  `--tiny-chart-side`, `--debris-chart-faces`.
- `unwrap()` validates its knobs and raises `ValueError`, as `simplify()` and
  `remesh()` already did — it previously validated nothing but the file paths,
  while newly exposing seven knobs to Python. Rejected: a `resolution` of 0 or
  a `padding` that leaves no page (`2*padding >= resolution`); a non-finite or
  non-positive `max_cone_error`; a `max_uv_distortion` in (0, 4], which no
  chart can satisfy (see above); `fold_rescue_slits` or `repair_carve_rings`
  above 16, each iteration of which re-flattens or re-splits a chart (2 is the
  sane on-value for both); a negative or non-finite `tiny_chart_side`.

### Packaging

- The library sets `SOVERSION` (`major.minor`) and `VERSION` on the target. A
  `-DBUILD_SHARED_LIBS=ON` build previously produced an unversioned
  `libhalfmesh.so`, so a new release silently overwrote the one a consumer had
  linked. Pre-1.0 the minor is the breaking axis under semver — this release
  reorders public struct fields — so it belongs in the soname. No effect on the
  default static build.
- `find_package(halfmesh)` compatibility is `SameMinorVersion`, not
  `AnyNewerVersion`: 0.4.0 must not silently satisfy a request for 0.3.x
  across that field reordering.
- **This release is 0.4.0, not 0.3.1.** New public API on `Mesh`,
  `RemeshParams`, `ParametrizeParams`, `AtlasParams` and `AtlasResult` (several
  fields inserted mid-struct, so offsets move), two default-output changes, and
  a changed Python default. 0.3.1 was never tagged.

## [0.3.0]

### Half-edge–primary mesh processing

The half-edge is now the working representation and `faces` is a derived
snapshot, so a multi-stage pipeline pays **one** `HalfMesh::Build` instead of
one per family transition. Measured on a 5 M-face mesh, a native clean
(spurious → spikes → holes → unref) performs exactly one build and one face
harvest; `tests/perf` asserts both counts.

- **Representation contract.** `Mesh` has exactly three valid states —
  arrays-only, half-edge-only, both-and-consistent. New:
  `Mesh::InvalidateFaces()`, `Mesh::SyncFaces()`, `Mesh::SyncFacesConst()`,
  `Mesh::InvalidateHalfMesh()`, `Mesh::ValidateInvariants()`,
  `Mesh::ValidateHalfMesh()`, and the `BeginHalfEdgePipeline()` /
  `EndHalfEdgePipeline()` scope that defers per-stage snapshots to a single
  final harvest. Public methods still return with `faces` populated.
- **New `HalfMesh` primitives.** `FRemoveBulk` removes an arbitrary face set in
  one pass, splitting pinch vertices and reporting the vertex swap-pops and
  split sources so `Mesh::vertices`/`vertexColors` follow in lockstep;
  `FAddDisk` attaches a pre-triangulated patch in dependency order;
  `VRemoveUnreferenced` sweeps unreferenced vertices natively. `FAdd` now
  accepts isolated corners (two new edges), propagates a border-relink failure
  as `NO_ID`, and unwinds through an undo log so a rejected add — or a rejected
  whole patch — leaves every array byte-identical.
- **Border relinking is parity-agnostic.** `ConnectBorders` identifies the
  boundary representative through `heFaces` instead of half-edge parity, so it
  works on a structure mutated in place by `EFlip`/`ESplit`/`ERemove`, not only
  on a freshly built one.
- **Native repair/hole stages.** `RemoveSpuriousComponents`,
  `RemoveSmallComponents`, `RemoveSpikes`, `RemoveDegenerateFaces`,
  `RemoveUnreferencedVertices`, `CloseHoles` and `RemoveVerticesAndFill` mutate
  the live half-edge and no longer clear it. `CloseHoles` also dropped its
  defensive entry rebuild, so a call that fills nothing now costs ~0, and
  `RemoveVerticesAndFill` classifies loops straight off the connectivity, so it
  neither reads nor produces a face snapshot.
  `FixNonManifold` short-circuits to a no-op once `halfMesh` exists — the
  structure cannot represent what it fixes.
- **Representation dispatch.** `RemoveUnreferencedVertices`,
  `RemoveDegenerateFaces` and `RemoveSpikes` pick an arm by current state and
  never force a transition; both arms are public as `…Arrays` / `…HalfEdge`.
  The array arms keep working on non-manifold soup (no silent manifoldization)
  and keep preserving attributes.
- **`Simplify` and `RemeshIsotropic` read topology from `halfMesh` only**, so
  neither needs a face snapshot on entry and neither maintains one mid-pass.

### Performance

- `HalfMesh::Build` pairs twin half-edges through a flat open-addressing table
  keyed by a packed `(min,max)` vertex pair instead of
  `std::unordered_map`: **3.24×** faster (0.608 s vs. 1.969 s) at 495.8 MiB vs.
  904.2 MiB peak working set on a 5,003,552-face mesh (Release, MSVC 14.51,
  x64, i7-13700KF). Half-edge numbering, rejection behavior and goldens are
  unchanged.

### New

- `Mesh::RemoveSpuriousComponents(factor)` — reconstruction-debris removal
  relative to the mesh's own edge-length distribution (long-edge faces, then
  components with a small bounding-box diagonal).
- `Mesh::RemoveSpikes(maxIterations)` — cascade removal of vertices incident to
  at most one face.
- `Mesh::RemoveVerticesAndFill(vertexRemoves)` — remove vertices and span only
  the boundary loops that removal created, without refining, so the vertex
  count is guaranteed to shrink.
- `Mesh::RemoveFacesHalfEdge`, `Mesh::ComputeMeanEdgeLength`.
- **`Mesh::vertexNormals`** — authored per-vertex normals, transported rather
  than maintained. Parallel to `vertices` under the same empty-or-exact contract
  as `vertexColors`, but explicitly *not* a cache: nothing recomputes it, so an
  empty array means "derive them yourself". It is remapped through every
  operation that only renumbers vertices (duplicate/unreferenced-vertex removal,
  non-manifold bow-tie splits, face removal, edge collapse) and cleared by every
  operation that *moves* one (`Simplify`, `SmoothHCLaplacian`, `SmoothTaubin`,
  `RemeshIsotropic`, degenerate-face collapse, hole filling) via the new
  `Mesh::InvalidateVertexNormals()`. `Mesh::VertexAttributesSwapPop()` /
  `VertexAttributesAppendFrom()` let a remover name the per-vertex attribute
  *set* instead of each array. `SavePLY` prefers stored normals over derived
  ones; the openMVS bridge carries them in both directions, so a round trip no
  longer silently replaces an artist's normals with geometric ones.
- **`BakeOntoAtlas(source, target, params)`** — `RebakeTexture`'s counterpart
  for a target whose UV layout is authored and must be preserved: it reads
  `target.faceTexcoords` instead of generating a new atlas, so only the texels
  change. Preconditions (including the target texture's size against
  `params.resolution`, the only evidence of the pixel space the UVs are in) are
  checked in every build mode.
- **`BakeParams::faceMask`** — restrict rasterization to selected target faces.
  Under a mask each page is seeded from `target.texturesDiffuse` rather than
  black, so unselected texels keep what they had and the bake is a true in-place
  edit; a wrong-sized mask is refused with a warning. Honored by `BakeAtlas` and
  `BakeOntoAtlas`; `RebakeTexture` and `DefragmentTexture` repack into a new
  layout in which the old texels mean nothing, so they ignore it.
- [`RectPacking.h`](docs/FEATURES.md#rectangle-packing-mesh-independent) —
  `PackRectangles` / `EstimateSquareTextureSize`: the atlas packer's two-tier
  skyline+shelf core exposed over integer pixel rectangles, for lightmaps,
  sprite sheets and texture repacking with no mesh involved. `PackAtlas` and
  `PackRectangles` are now two thin wrappers over one implementation.
- `HalfMesh::BuildCount()` / `FFacesCount()` (+ `Reset…`) — process-wide
  counters that let a pipeline assert it rebuilds connectivity once.

### glTF: exception-free tinygltf, OpenCV image codec

- **tinygltf no longer needs exceptions.** Built with `TINYGLTF_NOEXCEPTION` +
  `JSON_NOEXCEPTION`, so glTF JSON is parsed by checking the parser's return
  value rather than by catching, and nlohmann/json is compiled in its
  no-exception mode. Both are `PRIVATE` to the library -- they are only read
  behind `TINYGLTF_IMPLEMENTATION` -- so `JSON_NOEXCEPTION` cannot leak onto a
  consumer that uses nlohmann/json itself, where it would turn its exceptions
  into `abort()`. OpenCV and tinyply still throw, so the library as a whole is
  not yet buildable with exceptions disabled.
- **glTF textures are decoded and encoded with OpenCV, not stb.** Built with
  `TINYGLTF_NO_STB_IMAGE` + `TINYGLTF_NO_STB_IMAGE_WRITE`; the bundled stb
  codecs are no longer compiled into the build at all, and glTF images now take
  the same libjpeg-turbo / libpng path as every other image the library reads or
  writes. JPEG export keeps stb's quality 100, so file output is unchanged.
  Internal `src/GltfImageCodec.{h,cpp}`: with those macros set tinygltf ships no
  default codec, so every `tinygltf::TinyGLTF` context must call
  `SetGltfImageCodec()` before touching images. `Mesh::LoadGLTF` /
  `Mesh::SaveGLTF` do it themselves -- callers see no change.

### Changed

- **`LoadPLY` resets the optional arrays it does not replace.** Loading into a
  reused `Mesh` kept the previous mesh's `vertexColors` / `faceTexcoords` /
  textures whenever the new file carried none, leaving an array of the wrong
  length against the new vertex or face count. Both loaders now clear the
  optional set up front, so the empty-or-parallel contract holds across a load.
- **`Mesh::CloseHoles` changed meaning.** The first parameter is now
  `maxHoleEdges` (default **30**), a *size* threshold: every boundary loop
  spanned by at most that many edges is filled, in place of the old
  `nCloseHoles = 200` *count* of smallest-first loops. A scanned surface's
  large open boundary now stays open by default instead of being patched.
  Python: `close_holes(v, f, max_hole_edges=30)`.
- **Processing targets untextured meshes.** Half-edge mutators drop face-keyed
  attributes through `InvalidateFaces()` (one-time warning when texture data is
  actually discarded). `docs/FEATURES.md` marks every public processing method
  `untextured-only` or `attribute-preserving (bonus)`.
- `Mesh::ListHalfEdges()`'s freshness gate is now exact (`halfMesh` non-empty ⇒
  valid, by contract) instead of a vertex/face count heuristic. **A caller that
  hand-edits the public `faces` array must call `Mesh::InvalidateHalfMesh()`**;
  the old heuristic happened to catch count-changing edits.
- **`vertexColors` is a contractual parallel array** — either empty, or exactly
  as long as `vertices` — and `Mesh::ValidateInvariants()` now enforces it, so
  every mutator's existing assertions catch a desync at its source. Mutators
  that change the vertex set maintain it: `ECollapse` and `RemeshIsotropic`
  mirror the swap-pop (and interpolate at an edge split), `FixNonManifold` and
  `FRemoveBulk` duplicate the source colour on a vertex split, `CloseHoles`
  gives patch interiors the mean colour of the loop they span, and `Simplify`
  clears the array up front because its collapses have no mapping to offer.
  `ECollapse` also refreshes the face snapshot; scope a collapse loop in
  `BeginHalfEdgePipeline` to avoid the per-call harvest.
- Atlas packing: `PackAtlas` and the fit-to-resolution probe run through the
  shared packer; behavior matches 0.2.0.
- **`faceTexblobs` is `std::vector<Mesh::TexIndex>` (uint8)** rather than
  `FIndex`, matching openMVS's `MVS::Mesh::TexIndex` — whose texture list is
  indexed by that same type, so 255 blobs was always the ceiling. The array is
  4x smaller and `ConvertMesh` becomes a straight copy in both directions;
  `Mesh::MAX_TEXBLOBS` spells out where the limit comes from, and `LoadGLTF`
  now caps and says so instead of silently folding the extra textures onto
  blob 0. The PLY on-disc property stays `int32`, so existing files and their
  readers are unaffected.
- **`Mesh::SaveGLTF` takes `imageFormat` and `embedImages`**, defaulted to the
  previous embedded-JPEG behavior; `Mesh::ImageFormat` maps onto the glTF
  mimeType, which is what tinygltf picks its encoder from. Non-embedded images
  are named per blob (`<stem>_diffuse<NN>`, matching `SavePLY`) instead of
  every blob overwriting and referencing one `image` file.
- **openMVS interop gained consuming overloads.** `ConvertMesh` now has an
  rvalue form in each direction that frees every source array as soon as it is
  copied — peak footprint is the larger mesh plus one array instead of both at
  once — and the halfmesh->MVS side also drops the half-edge structure and the
  incident-face cache.
- **glTF save → load is now an identity.** `SaveGLTF` has always written the
  vertex buffer in halfmesh's z-up frame and put the z-up → y-up rotation on
  the root node, but `LoadGLTF` applied that node matrix like any other and
  returned the mesh rotated 90° about X — so the library could not read back
  what it had just written, and glTF was unusable as a lossless interchange
  format. `LoadGLTF` now converts back to z-up after flattening the hierarchy.
  The rotation stays in the *file*, so exports remain upright in Blender,
  three.js and Cesium.

  **halfmesh is z-up in memory and its glTF files are y-up** is now a stated
  contract (`Mesh::Load` header comment, `docs/FEATURES.md`) rather than
  something implied by a `const bool` inside `SaveGLTF`. It is fixed, not
  selectable — a knob would let the two sides be configured into disagreement.
  **A y-up glTF from any exporter now loads correctly; a glTF carrying z-up
  data under an identity node — non-conformant, but emitted by some writers,
  including openMVS's own pre-halfmesh exporter — will load rotated and must be
  corrected by its producer.** PLY is unaffected: it has no up-axis convention
  and is still read and written raw.
- **vcpkg `builtin-baseline` advanced** to `0ac8df3b98e3afcd8bf075fa74a6bd2c32613345`
  (2026-08-24), which carries the corrected `tinygltf` 3.0.0#1 archive hash.
  `vcpkg-overlay-ports/` (the tinygltf hotfix plus a local-source `halfmesh`
  port) and `vcpkg-configuration.json` are removed — a cold-cache build now
  resolves every dependency straight from the registry, and the halfmesh port
  lives only in the consumer that needs it.
- **Not ABI-compatible with 0.2.0** — recompile against the new headers.

## [0.2.0]

### Python bindings
- Pip-installable `halfmesh` package (`pip install .` via scikit-build-core +
  pybind11, `-DHALFMESH_BUILD_PYTHON=ON`): `repair`, `smooth`, `simplify`,
  `close_holes`, `remove_small_components`, `remesh` array ops (numpy
  float32/uint32 in, new arrays out; face indices validated before mesh
  construction; GIL released around native work; `repair` runs the library's
  full auto-repair sequence including duplicate-face removal), a `Mesh`
  facade class for file-based I/O, and file-based `unwrap` (UV-atlas
  generation). See [docs/PYTHON.md](docs/PYTHON.md).
- Self-contained manylinux_2_28 wheels (CPython 3.10–3.13, x86_64) built by
  `cibuildwheel` and attached to GitHub Releases on `v*` tags.

### UV pipeline
- Atlas packing: two-tier pack pass (skyline head + shelf-row tail) removes the
  quadratic regime at 100k+ charts; fit-to-resolution shrink is now
  overflow-proportional (was a blind ×0.95 ladder) and `AtlasResult` reports
  `fitAttempts`. Measured on a 1M-face MVS mesh (padding 4, 4096²):
  13,473 s → 172 s, 161,627 → 133,665 charts.
- Atlas segmentation: post-repair merge rounds
  (`ParametrizeParams::postRepairMergeRounds`, default 2) recombine
  flip-repair fragments — fewer charts, fewer seams, less padding waste.

### Changed
- **Default atlas output changes for every caller.** The two-tier pack pass
  changes atlas layout for all `PackAtlas` users (the shelf-tier threshold
  is a fixed `pageW/32`; there is no opt-out flag), and the new post-repair
  merge rounds change the default chart partition and therefore the shipped
  UVs. Frozen UV/layout goldens will move. Set
  `ParametrizeParams::postRepairMergeRounds = 0` to restore the pre-0.2.0
  segmentation behavior; the packing change has no revert switch.
- **Not ABI-compatible with 0.1.0**: `AtlasResult::fitAttempts` and
  `ParametrizeParams::postRepairMergeRounds` are mid-struct field
  insertions — recompile against the new headers.

### Interoperability
- openMVS interop: `ConvertMesh` now transfers per-vertex colors and
  per-face normals in both directions.
- `include/halfmesh/Types.h` no longer specializes
  `cv::DataDepth<halfmesh::Pixel::Scalar>` (behaviorally identical via
  OpenCV's generic trait; unbreaks `InteropOpenMVS.h` against openMVS's
  `Common/Types.h`).

## [0.1.0]

Initial release.

### Half-edge core
- `HalfMesh` — compact half-edge connectivity for manifold triangle meshes (5 index
  arrays; twin = `h^1`, edge = `h/2`) with O(1) adjacency iterators, border
  connection, hole enumeration, connected components, and the edge
  collapse/split/flip primitives with their validity predicates. Non-manifold
  input is detected (never silently corrupted); `Mesh::ListHalfEdges`
  auto-repairs it (geometry-preserving, warning logged) so every half-edge
  consumer operates on a manifold mesh.
- `Mesh` — geometry container (vertices, faces, optional vertex colors, cached face
  normals, per-face-corner texture coordinates, texture blobs, diffuse images) plus
  normals, area, AABB, vertex/face adjacency, and the editing primitives
  (`RemoveFaces`, `RemoveUnreferencedVertices`, `RemoveFacesOutside`, …).
- `IsManifold()` — O(faces) edge-manifoldness query.

### I/O
- PLY import/export (binary + ASCII) via `tinyply`, and glTF 2.0 / GLB
  import/export via `tinygltf`. `Load`/`Save` dispatch on the file extension.
- The glTF loader flattens the node hierarchy into world space, concatenates
  triangle primitives, expands per-vertex UVs into per-face-corner
  `faceTexcoords`, and decodes embedded base-color images; UVs round-trip with
  `SaveGLTF`.
- Malformed or unsupported files are reported through the `bool` API — never as an
  escaping exception or an out-of-bounds read.
- `ExportSeamEdges` — seam-edge export helper.

### Repair
- `FixNonManifold` (splits non-manifold vertices/edges), `RemoveDuplicateFaces`,
  `RemoveDegenerateFaces`, `RemoveSmallComponents`, `RemoveUnreferencedVertices`.
- `RemoveDuplicateVertices(epsilon = 0)` — weld spatially-coincident vertices
  (exact bit-match or grid-snap) and remap faces, reconnecting meshes that a format
  split at seams (e.g. glTF's unwelded per-texture sub-meshes).

### Algorithms
- `Simplify` — QEM edge-collapse decimation, by ratio, absolute target face count,
  or minimum edge length; exact priority-queue mode and a fast threshold-sweep
  mode, with parallelized setup and a sliver-cull pre-pass.
- `RemeshIsotropic` — flip / collapse / relocate / refine with fairing, optional
  adaptive sizing field, tangential smoothing, and feature-aware crease handling
  (crease vertices slide along the feature curve instead of freezing).
- `CloseHoles` — Liepa minimum-weight triangulation + refinement + fairing, holes
  filled in parallel; the patch-refinement density is bounded so very large
  natural holes stay tractable.
- `SmoothHCLaplacian` — HC (anti-shrink) Laplacian smoothing, with an optional
  per-vertex lock mask.
- `SmoothTaubin` — Taubin lambda|mu band-pass smoothing: aggressive denoising at
  ~zero shrinkage (defaults `lambda = 0.65`, `mu = -0.69`).
- `Smooth(iterations, method)` — unified entry point over both smoothers
  (`SmoothMethod::Taubin` by default). Per-vertex passes run on the worker pool
  with bit-identical outputs.

### Spatial indices
- `TriangleKdTree` — median-split KD-tree with nearest-point and ray queries
  (branch-and-bound pruning, optional distance bound).
- `TriangleBVH` — binned-SAH BVH with a bounded traversal stack; queries take an
  optional distance bound and `NearestPoint` an optional warm-start face hint.
- `OBB` — oriented bounding box, used by `RemoveFacesOutside`.

### UV pipeline
- `SegmentCharts` — developable (D-Charts) chart segmentation: adaptive geometry
  denoise precompute, cone-Lloyd relaxation, developable merge, and
  flatten-and-bisect repair that guarantees flip-free, **globally injective**
  charts (a chart whose shipped map self-overlaps is bisected at segmentation
  time; a ship-time guard rescues refinement-introduced folds with a
  distortion-bounded Tutte/LSCM fallback).
- `ParametrizeCharts` / `Parametrize` — per-chart flattening (LSCM or Tutte init →
  SLIM or ARAP local/global), parallelized per chart in dependency-free waves.
- Opt-in extensions (both default off): distortion-bounded chart split
  (`developable_max_uv_distortion`) and Seamster cut-to-disk (`cut_to_disk`).
- `NormalizeChartDensity` — uniform texel-density normalization.
- `PackAtlas` — skyline (min-waste) first-fit multi-page packing, with optional
  padding, rotation, power-of-two and square constraints; fit-to-resolution
  honors the requested page dimensions.
- `GenerateAtlas` — the segment → flatten → normalize → pack pipeline.

### Texture baking
- `BakeAtlas`, `RebakeTexture`, `DefragmentTexture`, `AutoAtlasResolution` —
  resample textures onto a new UV layout, with selectable source-to-target
  correspondence. Missing per-corner UVs/textures fail fast (default result +
  warning) in every build mode.
- `BakeParams::maxDefragPatches` — `DefragmentTexture` refuses source atlases
  beyond this patch count (default 65,536; 0 disables) instead of spinning
  unbounded in the packer; such inputs are `RebakeTexture` territory.

### Diagnostics
- `halfmesh::SetStatusLog(std::ostream*)` — redirect or silence the library's
  progress logs (default: stdout).

### Interoperability
- `InteropOpenMVS.h` — opt-in `halfmesh::Mesh` ↔ `MVS::Mesh` converters, compiled
  only when `<MVS/Mesh.h>` is on the include path; no hard dependency.

### Build / packaging
- vcpkg manifest with `tests`, `tools`, `crosschecks` and `bench` features;
  dependency versions pinned via `builtin-baseline`.
- CMake install + `find_package(halfmesh CONFIG)` export; `Version()` is
  injected from the CMake project version.
- GoogleTest suite (`-DHALFMESH_BUILD_TESTS=ON`) with committed golden fixtures,
  robustness/determinism layers, an optional libigl cross-check, and a
  deliberately-dirty 120,943-face challenge fixture (`tests/data/mesh.ply`).
- Example CLIs — `decimate`, `remesh`, `smooth`, `unwrap`, `texturebake`
  (`-DHALFMESH_BUILD_TOOLS=ON`).
- Optional harnesses: performance/scaling guards (`HALFMESH_BUILD_PERF`), the
  UV-atlas and remeshing benchmarks (`HALFMESH_BUILD_BENCH`), ASan+UBSan
  (`HALFMESH_SANITIZE`), and verbose atlas diagnostics (`HALFMESH_ATLAS_DEBUG`).

[0.5.3]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.5.3
[0.5.2]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.5.2
[0.5.1]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.5.1
[0.5.0]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.5.0
[0.4.2]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.4.2
[0.4.1]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.4.1
[0.4.0]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.4.0
[0.3.0]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.3.0
[0.2.0]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.2.0
[0.1.0]: https://github.com/cdcseacave/halfmesh/releases/tag/v0.1.0
