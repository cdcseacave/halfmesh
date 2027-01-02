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
  (used by `Repair.cpp` and `DecimatePart.cpp`).
- `RepairShared.h` — internal `ComputeWeldRepresentatives`, shared by `Repair.cpp` and
  `MeshRepair.cpp`.
- `MeshSimplify.cpp` — `Mesh::Simplify`: the unbounded QEM edge-collapse decimation on the
  half-edge structure (priority/exact mode and the fast threshold-sweep mode; setup is
  parallelized), and the dispatch of bounded / locked runs to `SimplifyArrays`; the file has
  explanatory comments on the QEM math.
- Bounded decimation (`SimplifyArrays`, everything `Mesh::Simplify` runs with bounds or
  locks) is a driver over a single-threaded kernel. Each header explains its part.
  - `MeshSimplifyDriver.cpp` — `SimplifyArrays` itself: repair, the run on the whole mesh
    or in parts, and the result in the caller's terms.
  - `SimplifyInput.h` / `.cpp` — the working input: locks, bounds, tolerances, error spent.
  - `CallerReference.h` / `.cpp` — a reference given by the caller, and how the mesh lies
    against it before anything is decimated: who holds what, and the smaller bound at each
    place. `HeldOutline.h` / `.cpp` — that mesh as it came: where an edge of the reference
    leaves it for good, over an outline that stays.
  - `SimplifyParts.h` / `.cpp` — a large mesh: the partition, the first round over its
    parts in parallel, and the stitch. Also any run against a caller's reference, a small
    mesh as one part.
  - `Stage.h` / `.cpp` — the mesh between the rounds with its rows (`Stage`), and a pass
    over chunks of it in parallel (`StageRunner`): each chunk is built as a part with its
    share of the reference, decimated and put back.
  - `BorderRound.h` / `.cpp` — the second round, passes of the runner: over chunks that
    follow the part borders, then around the vertices those chunks shared, where a large
    island is itself cut.
  - `GpuDecimator.h` / `.cu` — the distance bound on a GPU (`SimplifyParams::device`, built
    with `HALFMESH_CUDA`): the rounds of collapses, in place of everything below. Plain
    arrays in and out. `GpuSurface.cuh` / `.cu` makes the input fit there (`RepairArrays`
    and `SimplifyInput` over again), `GpuReference.cuh` / `.cu` a reference given by the
    caller (`CallerReference` over again: loaded, placed under the mesh, the stretches
    of its edges that are held), `GpuTree.cuh` / `.cu` a tree of boxes over triangles
    (the nearest face, all faces near a segment), `GpuCollapse.cuh` is one collapse:
    cost, placement, topology, guards, and both distance tests. `GpuGeometry.cuh` has the
    closed forms, `GpuMesh.cuh` the connectivity, `GpuArray.cuh` memory and parallel
    primitives. `GpuPiece.cuh` / `.cu` are the stages of `DecimatePiece` between the
    repair and the decimation: holes (found here, filled on the host by
    `GpuRun::FillStrip`) and small components. `GpuRun.h` / `.cpp` is the host's side: parameters to
    a task, the fill of the holes, and back to a result, for arrays of the host or of
    the GPU. `FillBound.h` is the bound of a fill, for both. A rule changed
    in the CPU code has to be changed here too.
  - `DecimatePart.h` / `.cpp` — one part: pinched outline vertices split, and the two
    phases of the distance bound (a run under the quadric bound at a share of each
    tolerance, then measured whole and continued).
  - `Decimator.h` / `.cpp` — the kernel, `detail::Decimate` on one manifold
    `DecimatorPart`: the queue, placement, locks, the open-boundary rule and the shape
    guards. `Collapse.h` is one candidate and the faces it changes, `DecimatorQuadrics`
    the quadrics, `SurfaceGap` the closed-form gaps (`HeightGap` is what `maxStep` reads).
  - `DistanceBound.h` — the class that decides under `ErrorBound::Distance`, and the
    record it keeps; read its header comment first. `DistanceBound.cpp` tests and commits
    one collapse, `DistanceBoundEdges.cpp` follows reference edges over the faces and hands
    them over at an outline, `DistanceBoundFaces.cpp` shows a face within the tolerance all
    over (`wholeFaces`, turned faces at an open edge), `DistanceBoundSetup.cpp` builds the
    record of a part that comes without one.
  - `DistanceReference.h` / `.cpp` — the surface the distance bound measures against, a
    part's own or one that parts share, and its edges by number (`ReferenceEdges`).
  - `EdgeLists.h` — the reference edges that pass over each face, a linked list per face.
  - `IndexUtils.h` — row gathering, faces at vertices, edge keys and the index containers.
    `Morton.h` — the Z-order of points, also of `TriangleBVH.cpp`.
  - `EdgeRecordsCheck.h` / `.cpp` — test hooks only: checks the record from outside.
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
  bound (what `DistanceReference.cpp` uses); nearest-point/ray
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
