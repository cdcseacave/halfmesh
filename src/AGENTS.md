# AGENTS.md — src (implementation)

Implementation TUs for the public API. Namespace `halfmesh::`; file-local helpers go in
anonymous namespaces. See root AGENTS.md for conventions.

**Numerics are load-bearing.** Every formula, threshold and iteration count here is
covered by golden fixtures and quality bounds, so BY DEFAULT preserve them and don't
casually "improve" numerics. A deliberate change needs the same level of evidence the
current value has: golden fixtures regenerated with a reviewed delta report, plus the
quality/invariant bounds in `tests/` (see `tests/AGENTS.md`).

## TU map
The `Mesh` class is split across several TUs by concern:
- `HalfMesh.cpp` — half-edge build/connectivity (edges paired through the corners listed at their lower vertex),
  parity-agnostic `ConnectBorders`, `EnumerateHoles`, `ConnectedComponents`, edge
  collapse (`ERemove`) + validity predicates, and the in-place face ops `FAdd` /
  `FAddDisk` / `FRemoveBulk` (undo-log rollback, pinch splitting).
- `Mesh.cpp` — `Mesh` core: the representation contract (`InvalidateFaces`/`SyncFaces`/
  `Validate*`/pipeline scope), normals, area, AABB, vertex/face adjacency,
  `ListHalfEdges`, edit primitives (RemoveFaces/RemoveUnreferencedVertices…),
  `IsWatertight`, `ComputeVolume` (closed and against a plane), `Join`, `SubMesh`.
- `MeshIO.cpp` — PLY/glTF load/save, texture & texcoord handling, seam export.
- `MeshIOOBJ.cpp` — OBJ/MTL load/save: streamed blocks, two-pass parallel chunk parsing
  (count, place, parse), fast_float, polygon triangulation, parallel formatting.
- `MeshRepair.cpp` — RemoveDuplicate/Degenerate faces, FixNonManifold,
  RemoveSmallComponents, RemoveLongEdgeFaces, RemoveLongEdgeFacesLocal,
  RemoveLongEdgeFacesCapped (probes on a TriangleBVH), RemoveSpuriousComponents,
  RemoveSpikes. Repair entry points that work on both representations dispatch
  to an `*Arrays` / `*HalfEdge` arm.
- `Repair.cpp` — `RepairArrays` / `Mesh::Repair`: order-stable weld, degenerate and
  duplicate face drop, non-manifold vertex split and unreferenced vertex drop.
- `FanSplit.h` — internal `FanSplitter`: groups the face corners at a vertex into fans
  (used by `Repair.cpp`).
- `RepairShared.h` — internal `ComputeWeldRepresentatives`, shared by `Repair.cpp` and
  `MeshRepair.cpp`.
- `MeshSimplify.cpp` — `Mesh::Simplify`: the unbounded QEM edge-collapse decimation on the
  half-edge structure (priority/exact mode and the fast threshold-sweep mode; setup is
  parallelized), and the dispatch of bounded / locked runs to `SimplifyArrays`; the file has
  explanatory comments on the QEM math.
- `Decimator.h` / `.cpp` — internal bounded QEM kernel on one manifold part
  (`detail::Decimate`): quadric and distance bounds, locks, open-boundary rule, shape
  guards. The distance bound (`DistanceBound`) keeps which face holds each input vertex,
  follows each input edge at a changed vertex across the faces after the collapse,
  certifies each new edge against the input (between the points where input edges cross
  it, else on the reference BVH), and tests a turned face at an open edge whole where the reference ends under it.
  A collapse whose faces before and after are two height fields closer together than
  what `faceError` leaves of the smallest tolerance involved is passed before any of
  that (`HeightGap`); `faceError` is a bound both ways for it, so a face a followed
  edge only crosses has its own raised too. Such a collapse still follows the edges
  at the vertices it re-homes, for the records below; one it cannot follow goes on
  record at every face of the fan.
  A face a followed edge crosses without holding an end of it has the edge on record
  (`throughHead`): a collapse that changes the face follows the edge again from an
  end, or is refused. The driver carries the lists with the faces between rounds.
  A part given its lists without those records (`unrecorded`, the run against a given
  reference) follows each edge once before its first collapse (`RecordEdges`); an edge
  that leaves through the frozen outline does so by the same outline edge from then on.
  A piece that runs beside others (`handsOver`) follows an edge whose far end another
  piece holds up to the place where it is handed over (`HandoverOf`): the one outline
  edge with the edge on record on both sides, or a point both holders of its ends
  reached, found from the mesh as the pass began so that the other piece finds the
  same; what that mesh held beyond it is checked against `faceError` as it was.
  Under that bound the quadrics only order and place: they are built again around each
  collapse from the faces as they are (the driver carries none between rounds).
  They also leave out a candidate before the measured test: one whose point is, in
  the mean over those planes, a tolerance or more off them.
  The quadric bound uses the same `HeightGap` for `SimplifyParams::maxStep`, a limit
  on one collapse that keeps no record.
  `leaveWithin` is a cheaper limit for the first phase of a distance-bounded part: a
  vertex leaves its input place only while that place stays near the new faces.
  That phase also runs with `maxStep`, for the collapses beyond `stepAbove` of the
  bound alone: the strays the whole measurement would find come from those.
  With `wholeFaces` a face a collapse changes is shown within the tolerance all
  over (`WholeWithin`): the reference is followed under it from triangle to
  triangle across every edge that passes over it (`FollowUnder`), each triangle
  within its tolerance of the plane of the face where it lies over it, or with
  that piece of the face within the tolerance of one triangle, and counted
  around the middle of the face; a band along each side, as deep as a border
  of what was followed comes where that side is the nearest, goes with the
  sides, or is cut in pieces (`PiecesWithin`) where it is wider than the sides
  leave of the tolerance and still narrow against the face. A face that does
  not show is cut in pieces whole. `faceError` then bounds the whole face,
  which is what the `HeightGap` pass takes it for.
  A part given a reference and no record of how it lies against it (`unmeasured`)
  is measured whole before any collapse (`DistanceBound::Adopt`): each reference
  vertex goes to the nearest face, each reference edge and each edge of the part is
  certified once, and a place out of tolerance is named instead of decimated.
  A piece cut from a larger mesh names the copies it holds of one outline vertex
  (`copyOf`): no collapse leaves its survivor next to two of them, which the link
  condition inside the piece cannot see.
  A part brings its own reference or runs against one that several parts share
  (`SharedReference`: read by all at a time, each writing only the list links of
  the vertices its own faces hold).
  Single-threaded.
- `MeshSimplifyDriver.cpp` — `SimplifyArrays`: repair, locks and tolerances, one kernel on
  the whole mesh or spatial parts in parallel plus a second round across their borders
  (`DecimateRegion`: chunks of the border strip in parallel, then the rings around the
  vertices the chunks shared). Under the distance bound a chunk is told of the mesh
  beyond its outline as the pass began (holders, faces, their errors and records), and
  where the first round left few faces, the later passes share the working input as one
  reference and those rings run in chunks of their own before the last pass. A part of
  the first round under that bound begins under the quadric bound at a share of each
  tolerance and is then measured whole (`DecimateInPhases`), again with a place held
  where it strayed. With a reference given (`SetReference`): one kernel on the whole
  mesh against the caller's surface, cut down to what lies around the mesh, each
  reference vertex held by the nearest face within its tolerance.
- `MeshPiece.cpp` — `Mesh::DecimatePiece`: repair, hole closing, component removal and
  bounded `Simplify` as one call, carrying the per-vertex arguments through the stages.
- `MeshRemesh.cpp` — `RemeshIsotropic` (flip/collapse/relocate/refine + fairing); parallel
  tangential smoothing, surface queries run on the BVH. Shared helpers in `MeshRemeshShared.{h,cpp}`.
- `MeshHoles.cpp` — `CloseHoles` via Liepa min-weight triangulation (O(n^3) DP) + refine +
  fairing, and `RemoveVerticesAndFill` (decimating variant, no refine); holes are filled
  in parallel and attached with `HalfMesh::FAddDisk`. **Keep** the Liepa / pmp-library
  algorithm attribution comment block at the top of the file.
- `MeshSmooth.cpp` — `Mesh::SmoothHCLaplacian`: HC (anti-shrink) Laplacian smoothing
  (Vollmer'99). `Mesh::SmoothTaubin`: Taubin'95 lambda|mu band-pass — smooths
  aggressively at ~zero shrinkage (needs more iterations).
  `Mesh::Smooth(iterations, method)`: unified dispatcher over both smoothers
  (Taubin default), each run with its per-function default parameters.
- `Parametrize.cpp` — UV flattening: per chart (LSCM/Tutte init → SLIM/ARAP),
  parallelized in dependency-free waves.
- `AtlasCharting.cpp` — developable D-Charts chart segmentation (`SegmentCharts`) —
  cone-Lloyd relaxation + developable merge + flatten-and-bisect flip repair.
- `AtlasPacking.cpp` — uniform texel-density normalization + the two-tier (skyline
  min-waste head / shelf tail) first-fit multi-page packer, shared by `PackAtlas` and
  the mesh-independent `PackRectangles` in `RectPacking.h`.
- `FootprintPacking.cpp` — `PackFootprints` (mask packing, `RectPacking.h`); its
  internal `FootprintPacking.h` adds `detail::FootprintsFitOnePage`, the early-out
  probe of `PackAtlas`'s fit-to-resolution search.
- `TriangleKDTree.cpp` — median-split KD-tree (build + nearest-point/ray queries with
  branch-and-bound pruning); commented.
- `TriangleBVH.cpp` — binned-SAH BVH build with a bounded traversal stack, or with
  `Split::Morton` a quicker build along the Z-order of the faces under the same height
  bound (what the distance bound of `Decimator.cpp` uses); nearest-point/ray
  queries take an optional `max_dist` bound and `NearestPoint` a `hint_face` warm start.
- `ParallelFor.h` — internal shared parallel-for pool helper (`ParallelForPool`) used by the
  parallel phases above, and `ParallelForEach` for items of uneven cost (one index at a
  time, so a long item does not hold back the rest of a block).
- `ChartFlattenCache.h` — internal flip-repair→`ParametrizeCharts` flatten-artifact
  bridge (cache keyed by chart face-identity); consumed inside `GenerateAtlas` /
  `Parametrize` only.
- `Version.cpp` — version strings.
- `GltfImageCodec.cpp` / `.h` — the OpenCV-backed `GltfLoadImageData` / `GltfWriteImageData`
  tinygltf callbacks (tinygltf is built with `TINYGLTF_NO_STB_IMAGE[_WRITE]`, so it ships
  no codec of its own), plus `SetGltfImageCodec()`, which every `tinygltf::TinyGLTF`
  context must call before touching images (`MeshIO.cpp` and `tests/MeshIOTest.cpp` do).
  This is also the single TU that `#define`s `TINYGLTF_IMPLEMENTATION` — the two are fused
  because the writer needs tinygltf helpers that exist only behind that macro.

## Conventions specific to src/
- Include own headers as `#include <halfmesh/Xxx.h>`.
- `ASSERT(expr)` for invariants (debug-only; no comparison-variant macros).
- After edits, build + run the matching `tests/*Test.cpp`; the algorithm files also have
  golden + quality coverage (see `tests/AGENTS.md`).
