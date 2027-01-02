# halfmesh — Python bindings

A pip-installable `halfmesh` package over the C++20 library: numpy in, numpy
out (and [arrays on a GPU](#arrays-that-are-on-the-gpu-already) where the work runs
there), plus a thin file-based facade for I/O and UV-atlas generation. The native
extension is `halfmesh._halfmesh` (built from [`python/binding.cpp`](../python/binding.cpp));
the pure-Python package [`python/halfmesh/__init__.py`](../python/halfmesh/__init__.py)
re-exports it.

## Install

**From a release (recommended)** — self-contained manylinux_2_28 wheels
(CPython 3.10–3.13, x86_64) are attached to every tagged
[GitHub Release](https://github.com/cdcseacave/halfmesh/releases):

```sh
pip install https://github.com/cdcseacave/halfmesh/releases/download/v0.7.0/halfmesh-0.7.0-cp312-cp312-manylinux_2_28_x86_64.whl
```

Pick the `cpXY-cpXY` tag matching your interpreter (`cp310`, `cp311`, `cp312`,
`cp313`). The wheel bundles every dependency (Eigen, OpenCV, tinyply,
tinygltf) statically — no `VCPKG_ROOT`, no compiler, no system OpenCV needed
at install time. Only `numpy>=1.24` is pulled in.

**For NVIDIA GPUs** — the wheels with `+cu12` in their version are the same package
with [`device="gpu"`](#on-a-gpu):

```sh
pip install https://github.com/cdcseacave/halfmesh/releases/download/v0.7.0/halfmesh-0.7.0+cu12-cp312-cp312-manylinux_2_28_x86_64.whl
```

They need an NVIDIA driver for CUDA 12 or later and a GPU of the Turing generation or
later, and no CUDA toolkit: the runtime is linked in. Without such a GPU they are the
wheels above, and `gpu_available()` is `False`. Install one or the other, not both.

**From source** — building against a checkout:

```sh
git clone https://github.com/cdcseacave/halfmesh && cd halfmesh
VCPKG_ROOT=/path/to/vcpkg pip install .
```

This drives the same root `CMakeLists.txt` via `scikit-build-core`, with
`-DHALFMESH_BUILD_PYTHON=ON`. Notes:

- **Cold build time**: vcpkg has to compile Eigen, OpenCV, tinyply and
  tinygltf from source on the first invocation — expect on the order of
  15–30 minutes uncached (the same cost the `wheels.yml` CI job pays;
  pybind11 itself comes from pip, not vcpkg). After
  that, vcpkg's binary cache makes dependency setup near-instant, and because
  `pyproject.toml` sets a persistent `build-dir` (`build/{wheel_tag}`),
  repeat `pip install .` runs are true incremental C++ rebuilds rather than
  full recompiles.
- **Triplet auto-selection**: on Linux, when you have not already set
  `VCPKG_TARGET_TRIPLET` (env or CMake cache) — and have not set
  `VCPKG_DEFAULT_TRIPLET` either, which also suppresses the auto-selection —
  the build automatically overlays and selects `x64-linux-pic`
  (`cmake/triplets/x64-linux-pic.cmake`) — a static+`-fPIC` triplet, required
  because every static archive linked into the shared extension module must
  be position-independent. You do not need to pass this yourself; it only
  matters if you're mixing this build with another vcpkg triplet in the same
  install tree, or if a tool in your setup (e.g. `lukka/run-vcpkg` in CI)
  sets `VCPKG_DEFAULT_TRIPLET` for you — in that case, set it to
  `x64-linux-pic` yourself and also set `VCPKG_OVERLAY_TRIPLETS` to
  `cmake/triplets`.
- Add the `test` extra (`pip install '.[test]'`) to also pull in `pytest` for
  running `python/tests`.

## API reference

All array-taking functions accept `vertices: float32[N,3]` and
`faces: uint32[M,3]` numpy arrays (other numeric dtypes and non-contiguous
layouts are force-cast/copied on entry) and **return new arrays** — always
float32/uint32, C-contiguous. Operations that build half-edge connectivity
repair non-manifold input first. That repair moves no vertex and does not weld:
it drops degenerate and duplicate faces and unreferenced vertices, keeps the
order of what stays and appends the copies of split vertices at the end. The
operations themselves may still remove and renumber elements, so **do not
assume vertex/face index `i` in means index `i` out**: ask for `return_maps`
(`return_info` in `simplify`, `decimate_piece` and `finish_seam`) to follow
indices. Face indices
that are out of range for the given vertex array raise `ValueError` before
any C++ work happens. The GIL is released around all native computation (see
[Threading and the GIL](#threading-and-the-gil)).

### `version() -> str`

The halfmesh library version string (`"0.7.0"`), single-sourced from
`project(halfmesh VERSION …)` in `CMakeLists.txt`. Also exposed as
`halfmesh.__version__`.

### `gpu_available() -> bool`

Whether `simplify`, `decimate_piece` and `finish_seam` can run with `device="gpu"`:
this build has the GPU code and the machine an NVIDIA GPU.

### `repair(vertices, faces, *, weld=True, weld_epsilon=0.0, drop_degenerate=True, drop_duplicate_faces=True, split_non_manifold=True, drop_unreferenced=True, displace=0.0, return_maps=False) -> (v, f) | (v, f, maps)`

Make a triangle soup manifold without moving a vertex. The steps run in this
order, each with its switch:

- `weld` — merge coincident vertices: bit-equal ones, or those within
  `weld_epsilon` when it is `> 0`.
- `drop_degenerate` — drop faces that repeat a vertex index.
- `drop_duplicate_faces` — drop faces over the same three vertices as an earlier
  face, in any winding; the first copy stays.
- `split_non_manifold` — give every fan of a non-manifold vertex its own copy
  **at the same position**.
- `drop_unreferenced` — drop vertices no face references.

Surviving vertices and faces keep their relative order, the copies are appended
after all surviving vertices, and the result is the same for any thread count.

`displace > 0` moves every split vertex and its copies by that fraction of the
way to the mean of their own neighbors (`0.01` is what `repair` did before
0.5.3). The default `0` moves nothing. Coincident copies are separate vertices:
welding the result by position makes it non-manifold again. A negative or
non-finite `weld_epsilon` or `displace` raises `ValueError`.

`float32` / `uint32` C-contiguous input is read in place, without a copy: do not
write to it from another thread during the call.

`return_maps=True` appends `maps`, a dict with `vertex_map` and `face_map`
(int64): the input index of each output vertex (for a copy, its source) and
face.

### `smooth(vertices, faces, iterations, method) -> (v, f)`

Smooth vertex positions in place topology-wise (face count/connectivity is
unchanged; only positions move). `method` is `"taubin"` or `"hc"` — any
other value raises `ValueError`.

- `"taubin"` — Taubin lambda|mu band-pass smoothing: aggressive noise
  reduction with ~zero shrinkage (library defaults `lambda=0.65`,
  `mu=-0.69`). Preferred when you want to denoise without the mesh visibly
  shrinking.
- `"hc"` — HC (anti-shrink) Laplacian smoothing. A different anti-shrink
  strategy; pick whichever gives a better result on your data — neither
  dominates the other for all inputs, so if `"taubin"` output still looks
  off on a given mesh, try `"hc"` (and vice versa) rather than only tuning
  `iterations`.

`iterations` is an integer pass count; more iterations means more
smoothing/less noise at the cost of more (recoverable) surface flattening.
`iterations <= 0` raises `ValueError`.

### `simplify(vertices, faces, target=1.0, aggressiveness=0.0, vertex_max_error=None, *, locked=None, lock_boundary=False, lock_boundary_mask=None, bound="quadric", vertex_error=None, min_angle=5.0, max_normal_change=75.0, max_step=0.0, whole_faces=False, regularize=1e-3, threads=0, reference_vertices=None, reference_faces=None, reference_max_error=None, on_non_manifold="repair", return_info=False, device="cpu") -> (v, f) | (v, f, vertex_max_error) | (v, f, info)`

QEM (quadric error metric) edge-collapse decimation. `target` is
**dual-magnitude**:

- `target` in `(0, 1)` — a **keep-fraction**: `0.5` means "decimate to
  roughly half the input face count".
- `target > 1` — an **absolute face count**: `500.0` means "decimate to
  roughly 500 faces".
- `target == 1` (the default) — no face target.
- `target <= 0`, NaN or infinity raises `ValueError`, as does a negative or
  non-finite `aggressiveness`.

`aggressiveness` trades exactness for speed: `0.0` is exact priority-queue
QEM (collapses evaluated and applied in strict error order); larger values
(the codebase's examples use up to `~7.0`) switch to a fast threshold-sweep
mode that can overshoot the target face count somewhat in exchange for much
higher throughput on large meshes. Use `0.0` when you need the target hit
precisely; raise it when you're decimating large meshes and an approximate
result is fine.

#### Per-vertex error bound

`vertex_max_error` is an optional `[N]` float32 array, one **squared
distance** per input vertex, that caps how far the decimation may deviate
*locally*. An edge collapses only within the smaller bound of its two endpoints,
and the merged vertex inherits that bound. A bound of **zero or less locks its
vertex**; NaN locks it too.

Passing it **returns a 3-tuple** `(v, f, vertex_max_error)`, whose third entry
is one bound per *surviving* vertex, aligned with the returned `v` (the input
array is never mutated): the smallest among its own and those of the vertices
merged onto it, also for a vertex `locked` held in place, which a later call
may free. This is what lets you chain calls.

```python
# a 1 mm tolerance, tightened to 0.1 mm over a region of interest
tol = np.full(len(v), (1e-3) ** 2, dtype=np.float32)
tol[roi] = (1e-4) ** 2
v, f, tol = hm.simplify(v, f, target=1.0, vertex_max_error=tol)
```

Because the bound is per vertex, a tolerance stated in *image pixels* is
expressible as `(tolerance * footprint_v) ** 2`, letting far vertices tolerate
a larger world-space error than near ones.

Notes:

- With `target=1.0` the bound alone stops the decimation, unlike the plain
  `simplify(v, f, 1.0)`, which is the identity call. With a face target as
  well, decimation stops at whichever comes first.
- Exact mode only: passing `aggressiveness > 0` alongside it raises
  `ValueError`.
- A length other than `len(vertices)`, or a non-1-D array, raises
  `ValueError`.

#### What the bound is tested against

`bound` is `"quadric"` (default) or `"distance"`; anything else raises
`ValueError`, as does `"distance"` without `vertex_max_error`.

- `"quadric"`: an edge collapses while the mean squared distance of its new
  point to the planes of the input faces merged at it stays within the bound.
  It is fast
  and follows the surface closely, but it is not a distance guarantee: a thin
  fold can vanish within it.
- `"distance"`: the distance between input and output, both ways, stays within
  the bound. Every input vertex and every input edge, along its whole length, is
  measured against the faces that replace it, and every new edge, along its whole
  length, against the input. The inside of an input face is not measured, and
  that of a new face only at an open edge where the input ends under it, or with
  `whole_faces`. Each vertex is held to the smallest bound among its own and its
  neighbors'. It keeps more faces and takes several times longer.

`whole_faces=True` (`bound="distance"` only; otherwise `ValueError`) holds every
new face within the bound all over. Without it, on a body a few tolerances thick,
a face can cut through the inside, further from the input than the bound while
its edges are within it. It takes longer and keeps a few more faces.

#### A later pass

What an earlier pass spent of the bound enters by the kind of bound.

- `"quadric"`: `vertex_error` (`[N]` float32), as that pass returned it in
  `info["vertex_error"]`. The pass has what is left of each bound. It needs
  `vertex_max_error`; a wrong shape, a value that is negative or not finite, or
  `bound="distance"` raises `ValueError`.
- `"distance"`: `reference_vertices` (`[R,3]` float32), `reference_faces`
  (`[K,3]` uint32) and `reference_max_error` (`[R]` float32, squared distances;
  one that is not positive takes the smallest next to it): the mesh the earlier
  pass started from, to measure against in place of the input. Both passes
  together then stay within the bound.

For the reference:

- Three arguments and not one tuple: the names say what each array is, and an
  error names the one at fault. Pass all three or none, with `bound="distance"`.
  Anything else, a wrong shape, a face index outside the reference vertices, or a
  `reference_max_error` with a NaN or infinite entry or without a positive one
  raises `ValueError`.
- It may be larger than the mesh and need not be manifold. It is read in place
  for the call.
- A place is held to the smaller of the two bounds there, that of the reference
  and `vertex_max_error`, which still locks where it is not positive.
- A part of the mesh further from it than that stays as it is.
- `info["max_error"]` and `info["vertex_error"]` are those of the whole output
  against the reference, also when nothing was removed. What stays because it is
  out of reach of the reference is not in them.
- Weld the mesh first where its open edges coincide (`repair()` does). Along two
  that lie on each other the nearest face does not say which of the two a vertex of
  the reference belongs to. The result stays within the bound, with many more faces
  along such a cut.
- A locked vertex on an open edge is taken for the outline of a piece cut from
  a larger mesh, where the reference goes on: no vertex merges onto it. With
  `device="gpu"` such a merge is not refused.

#### Guards

A call with a bound or a lock guards its collapses. Without either,
`min_angle`, `max_normal_change`, `max_step`, `regularize` and `threads` are
not read, and passing one of them off its default raises `ValueError`.

- `min_angle` (degrees, `[0, 60)`): reject a collapse whose smallest new angle
  is below it and below the smallest angle of the faces it replaces.
- `max_normal_change` (degrees, `[0, 180]`): reject a collapse that turns a
  surviving face by more.
- `max_step` (finite, `>= 0`, `bound="quadric"` only; otherwise `ValueError`):
  the furthest one collapse may move the surface, in tolerances (the square root
  of the smaller `vertex_max_error` of its two vertices). The quadric bound holds
  a mean, so a single collapse can move the surface well past the tolerance. This
  trims the largest errors, for some more faces and time, and does not bound them.
  At about `max_step=1`, `bound="distance"` keeps fewer faces and is a hard limit:
  prefer it, and keep `max_step` for a mesh where that takes too long.
- `regularize` (finite, `>= 0`): weight of a term that places a merged vertex
  near its edge where the planes leave it free, as on flat ground. The bound is
  tested without it.

`0` disables each; a value out of range raises `ValueError`.

A vertex on an open edge never moves. It leaves only along the boundary, while
the input vertices its new open edge replaces stay within their bound of it. A
closed tetrahedron is left as it is.

#### Locked vertices

- `locked`: a `[N]` boolean mask of vertices that must stay. A locked vertex
  that a face uses is in the output at its exact position (one that no face
  uses is dropped like any unreferenced vertex), and an edge between two locked
  vertices is never removed. An unlocked neighbor may collapse onto it, unless that would
  join two locked vertices by a new edge.
- `lock_boundary=True`: lock every vertex on an open edge.
- `lock_boundary_mask`: a `[N]` boolean mask that locks only the open-edge
  vertices it selects: a cut shared with another piece, not the scene's own
  boundaries.

Locks alone leave the target as the stopping rule, so with `target=1.0` they
change nothing. Like the bound, they are exact mode only: `aggressiveness > 0`
with any of them raises `ValueError`, as does a mask that is not a boolean array
of shape `[N]`.

#### Non-manifold input and index maps

Non-manifold input is repaired first (no vertex moves), and a copy of a split
vertex takes its source's bound, spent error, lock and mask, so the per-vertex
arguments are always stated over the input. `on_non_manifold="raise"` refuses
such input with `ValueError` instead; any value other than `"repair"` or
`"raise"` raises too.

`return_info=True` returns `(v, f, info)`: `info` holds `vertex_map` and
`face_map`, the input index of each output vertex and face as int64 (`-1` for a
vertex the decimation placed at a new position). When a bound was passed it also
holds:

- `vertex_max_error`: the array of the 3-tuple.
- `vertex_error`: a squared distance per output vertex. Under `bound="quadric"`,
  the error spent there, which a later pass takes as its `vertex_error`. Under
  `bound="distance"`, the largest distance on the faces around the vertex, measured
  or bounded from above. That one is not an input to any later call, and
  `vertex_error <= vertex_max_error` is not an invariant: the bound returned is the
  smallest of what merged onto the vertex, and the faces around it reach places
  with a larger one.
- `max_error`: under `bound="distance"`, the largest ratio of a distance, measured
  or bounded from above, to the tolerance at its place, never above 1. This is the
  one to compare with the bound. It is not a measure of how far the surfaces are
  apart: a distance is bounded only as closely as it takes to show it within the
  tolerance, so it can come out near 1 where they lie on each other. `0` under
  `bound="quadric"`.

#### Large meshes, threads and memory

With a bound and no face target, a large mesh is cut into spatial parts that are
decimated in parallel and then finished across their borders, again in pieces
that run in parallel. A smaller mesh is decimated in one part, on one thread, and
so is a call with a face target. The log says which it was. `threads` (0 = all)
changes the time, never the result; it
applies to a call with `vertex_max_error` or a lock, and a non-zero value raises
`ValueError` otherwise. A call with a bound or a lock reads
`float32` / `uint32` C-contiguous input in place, without a copy: do not write
to it from another thread during the call. The returned arrays own the result.

#### On a GPU

`device="gpu"` runs the whole decimation on an NVIDIA GPU, from the connectivity
of the input to the faces that are left. `gpu_available()` says whether this build
and this machine can. It takes a `+cu12` wheel (see [Install](#install)), or a build from
source with `HALFMESH_CUDA=1` in the environment, which needs the CUDA toolkit.

```python
device = "gpu" if hm.gpu_available() else "cpu"
v, f, tol = hm.simplify(v, f, vertex_max_error=tol, bound="distance", device=device)
```

- It runs `bound="distance"`, with or without a reference, and no face target or
  `whole_faces`. Anything else raises `ValueError`, as does a device that is not
  there: it does not fall back to the CPU by itself.
- The result is within the same bound, with the same locks, guards and maps. The
  collapses come in another order, so the faces are not those of `device="cpu"`.
  The same input gives the same faces again on the same GPU and build.
- `info["max_error"]` and `info["vertex_error"]` are upper bounds: a place is
  measured to the face that holds it, which need not be the nearest one.
  `max_error` is still never above 1, or 1.0003 against a reference. It is
  measured in `float32`: where a tolerance is not well above what that can tell
  apart, at the size of a coordinate or of a face, it can be more.
- Against a reference, each of its edges is held over the stretches that are
  within the tolerance of the input mesh; the rest is out of reach. A vertex of
  the mesh further than its tolerance from the nearest face of the reference stays
  where it is, and nothing merges onto it.
  The open edges of the reference are held like any other edge, and the outline of
  the mesh stays within its own bound, as without a reference. Up to 0.03 % more
  than the tolerance passes, and is reported, for a mesh that an earlier pass left all of it away.
- A face at an open edge is measured along its edges like any other, also where the
  input ends under it. With `max_normal_change=0` a face still does not turn by more
  than a right angle. An edge whose two ends have more than 48 faces together stays.
- It pays on large meshes. The first call in a process also waits for the driver to
  start, which can take longer than the decimation.
- The run takes GPU memory from a pool of its own and gives it back when it ends.
  `RuntimeError` when the GPU fails or has no memory left.

##### Arrays that are on the GPU already

`simplify`, `decimate_piece` and `finish_seam` also take arrays in the memory of the
GPU, and return theirs there. Neither the mesh nor the result then passes through the host.
Any object with `__dlpack__` will do (PyTorch, CuPy); none of these libraries is a
dependency.

```python
v, f, tol = hm.decimate_piece(v, f, tol, bound="distance", device="gpu")  # torch.cuda tensors
v, f, tol = (torch.from_dlpack(a) for a in (v, f, tol))                   # no copy
```

- Every array of the call is then there, on one GPU, and C-contiguous: `float32`,
  the faces `int32` or `uint32`, the masks boolean. Nothing is converted: another
  type, or another array left in numpy, raises `ValueError`, and so does
  `device="cpu"`. (`vertices` in numpy with others on the GPU is a `TypeError`.)
- What comes back are `GpuArray` objects (`shape`, `dtype`, `len`), for
  `from_dlpack`. Each holds its own GPU memory until the last array taken from it is
  gone. `vertex_map` and `face_map` are `int32`, not `int64`; the faces have the type
  of the input.
- The result is that of the same call with numpy arrays, except that `simplify` of a
  mesh without faces returns no vertices, or refuses them with `on_non_manifold="raise"`.
- None of them takes `vertex_error`, `max_step` or `whole_faces` here, and `simplify`
  no `target` or `aggressiveness`.
- The memory the caller's library keeps in its own pool is not available to the run
  (`torch.cuda.empty_cache()` gives it back).

### `decimate_piece(vertices, faces, vertex_max_error, *, locked=None, lock_boundary=False, lock_boundary_mask=None, bound="quadric", vertex_error=None, min_angle=5.0, max_normal_change=75.0, max_step=0.0, whole_faces=False, regularize=1e-3, threads=0, close_holes=True, max_hole_edges=30, max_perimeter=None, max_diameter=None, exclude=None, only=None, fill="refine_fair", min_component_faces=0, min_component_area=None, keep=None, reference_vertices=None, reference_faces=None, reference_max_error=None, return_info=False, device="cpu") -> (v, f, vertex_max_error) | (v, f, info)`

The post-process of one piece of a larger mesh (a tile) in one call: `repair`,
`close_holes`, `remove_small_components` and the bounded `simplify`, in that
order, with one connectivity build for the two middle stages. The repair does
not weld: coincident vertices stay separate, each with its own per-vertex
entries. Weld a soup with `repair()` first and index the arguments by its
output. There is no face target and no `on_non_manifold`.

Every per-vertex argument is `[N]` over the input vertices and follows its
vertices through the stages:

- `vertex_max_error`, `vertex_error`, `locked`, `lock_boundary`,
  `lock_boundary_mask`, `bound`, `min_angle`, `max_normal_change`, `max_step`,
  `whole_faces`, `regularize` and `threads`: as in `simplify`. `threads` bounds the repair, the hole
  filling and the decimation.
- `reference_vertices`, `reference_faces`, `reference_max_error`: as in
  `simplify`. The fill of a hole closed here is not in the reference: it joins
  it, each vertex with the bound it has.
- `device`: as in `simplify`. `"gpu"` runs every stage there; only the faces around
  the holes to close come to the CPU, to be triangulated. The arrays can be
  [on the GPU already](#arrays-that-are-on-the-gpu-already).
- `exclude`, `only`, `max_hole_edges`, `max_perimeter`, `max_diameter`, `fill`:
  as in `close_holes`. `close_holes=False` skips the stage.
- `min_component_faces`, `min_component_area`, `keep`: as `min_faces`,
  `min_area` and `keep` in `remove_small_components`. With neither limit set the
  stage is skipped.

A vertex a hole fill adds takes the smallest positive bound of its hole's rim
(it is locked when the rim has none); no mask selects it.

`return_info=True` returns `(v, f, info)`: `vertex_map` and `face_map` (int64,
`-1` for an element a fill or the decimation created), `vertex_max_error`,
`vertex_error`, `max_error`, `holes_closed` and `components_removed`. Bad
arguments raise `ValueError`.

### `finish_seam(vertices, faces, vertex_max_error, *, vertex_error=None, held=None, bound="quadric", max_hole_edges=30, max_perimeter=None, max_diameter=None, fill="refine_fair", min_angle=5.0, max_normal_change=75.0, max_step=0.0, whole_faces=False, regularize=1e-3, threads=0, reference_vertices=None, reference_faces=None, reference_max_error=None, return_info=False, device="cpu") -> (v, f, vertex_max_error) | (v, f, info)`

Finish the seam of pieces that were decimated with their shared cut locked: pass
the strip of faces around the cut, welded along it, and the cut is decimated
too. It is `decimate_piece` with no component removal and these roles:

- `held`: a `[N]` boolean mask of the vertices the rest of the mesh hangs on
  (the strip's outline away from the cut). They stay where they are, and a hole
  is closed only if no rim vertex is held. Without it nothing is held.
- `vertex_max_error`: the bound of each strip vertex.
- What the pieces' own passes spent: under `bound="distance"` give their input
  around the cut as `reference_vertices`, `reference_faces` and
  `reference_max_error`; under `bound="quadric"` give the `info["vertex_error"]`
  they returned as `vertex_error`.

The other arguments, `device` among them, and the returned `info` are those of
`decimate_piece`. See
[Pieces that share a cut](#pieces-that-share-a-cut).

### `close_holes(vertices, faces, max_hole_edges=30, *, max_perimeter=None, max_diameter=None, exclude=None, only=None, fill="refine_fair", on_non_manifold="repair", return_info=False, return_maps=False) -> (v, f, closed) | (v, f, closed, maps) | (v, f, info)`

Liepa minimum-weight-triangulation hole filling of every hole within the limits,
so the big open boundary of a scanned surface stays open while its small gaps
are patched. `closed` (an `int`) is the number of holes filled. A loop that
outlines its own connected component (an isolated triangle, a small flat
fragment) is not a hole and stays open; see `Mesh::CloseHoles` in
`FEATURES.md`. A loop that passes twice through one point is filled lobe by lobe
and the coincident vertices there are welded into one, so the input vertices are
not always a prefix of `v`. No existing vertex moves. A slit of zero area
between coincident copies of a split vertex stays open.

A hole stays open when **any** limit that is set is exceeded:

- `max_hole_edges`: boundary edges of the loop. `None` sets no edge limit; `0`
  closes nothing. It defaults to 30, so pass `None` to limit by size alone.
- `max_perimeter`: length of the rim, in world units. `None` (default) is no
  limit.
- `max_diameter`: distance of the two rim vertices furthest apart, in world
  units. `None` (default) is no limit.

Two `[N]` boolean masks over the input vertices select loops by their rim:
`exclude` leaves open every loop with any rim vertex set, `only` closes a loop
only if every rim vertex is set. On non-manifold input a copy of a split vertex
takes its source's entry.

`fill` is `"triangulate"` (span the rim, no vertex added), `"refine"` (also
remesh the patch to the surrounding density) or `"refine_fair"` (default: also
fair the added vertices).

`return_info=True` returns `(v, f, info)`. `info` holds `vertex_map` and
`face_map` (see below) and, as int64 indices into the returned arrays, the
closed holes in two flat lists with offsets: hole `i` added the faces
`fill_faces[fill_offsets[i]:fill_offsets[i+1]]` and has the rim
`rim_vertices[rim_offsets[i]:rim_offsets[i+1]]`, in loop order (a fill face on
the rim runs from a rim vertex to the next; a point the loop passes twice is
listed twice). The number of holes is `len(fill_offsets) - 1`. It cannot be
combined with `return_maps`.

Bad arguments raise `ValueError`: an unknown `fill`, a `max_perimeter` or
`max_diameter` that is not finite and positive, a mask that is not boolean of
shape `[N]`.

`on_non_manifold` and `return_maps` behave the same in every function that takes
them:

- `on_non_manifold="repair"` (default) repairs non-manifold input in place,
  moving no vertex; `"raise"` refuses input that is not manifold as indexed (a
  non-manifold edge or vertex, a duplicate or degenerate face, or an
  unreferenced vertex).
- `return_maps=True` appends a dict with `vertex_map` and `face_map`: the input
  index of each output vertex and face as int64, `-1` for an element the call
  created.

### `remove_vertices_and_fill(vertices, faces, vertex_indices, *, return_maps=False) -> (v, f, filled) | (v, f, filled, maps)`

Remove the selected vertices together with every face touching them, then close
only the holes that removal created, by Liepa triangulation. Unlike
`close_holes`, the patch is **not** refined, so no vertex is added and the
vertex count always shrinks. That makes it a targeted decimation. Holes that
were already there stay open, as do a removed region that reaches an existing
boundary and a created loop that outlines its own connected component (as in
`close_holes`). `filled` is the number of new holes closed.

`vertex_indices` is a 1-D **integer** array of indices into `vertices`;
duplicates are harmless. Anything else raises `ValueError`:

- A boolean mask would be read as indices 0 and 1, and a float array would be
  truncated, so both are rejected. Pass `np.flatnonzero(mask)` instead.
- An index outside `[0, len(vertices))` is rejected. The C++ call silently
  drops it.
- Input that requires topology repair is rejected, because repair may remap or
  add vertices. Call `repair()` first and select from *its* output.

`return_maps=True` appends the `vertex_map` / `face_map` dict described under
`close_holes`.

### `remove_small_components(vertices, faces, min_faces=0, *, min_area=None, keep=None, on_non_manifold="repair", return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop every connected component that is below **every** limit set, and the
vertices that fall unreferenced as a result. `removed` is the number of
components dropped.

- `min_faces`: fewer triangles than this; `0` (default) is not set.
- `min_area`: less surface area than this, in squared world units; `None`
  (default) is not set. Unlike a face count it means the same before and after
  decimation. A value that is not finite and positive raises `ValueError`.

With neither set nothing is removed, and a mesh of a single component is left
as it is. `keep` is an `[N]` boolean mask over the input vertices: a component
touching a set vertex stays whatever its size (a piece on a tile cut may
continue in the next tile). `on_non_manifold` and `return_maps` are described
under `close_holes`.

### `remove_spurious_components(vertices, faces, factor=2.0, *, on_non_manifold="repair", return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop every connected component whose bounding-box diagonal is shorter than
`percentile55(edge length) * factor`. The cutoff is relative to the mesh's own
sampling, so the same `factor` works at any scale, where `remove_small_components`
counts faces. `factor <= 0` disables; a non-finite `factor` raises `ValueError`. `removed` is the number of **faces** dropped;
unreferenced vertices go with them.

Debris is often still attached to the surface by a few long edges, so run
`remove_long_edge_faces` first to cut it loose. The two calls in that order are
the reconstruction-debris cleanup that the C++ `RemoveSpuriousComponents`
performed on its own before 0.4.0. `on_non_manifold` and `return_maps` are
described under `close_holes`.

### `remove_spikes(vertices, faces, max_iterations=100, *, return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop every vertex incident to at most one face: isolated vertices, and the tips
of dangling triangles, each taken with its face. Dropping a tip can leave a
neighbour with a single face, so the sweep repeats until nothing changes or
`max_iterations` rounds have run. `removed` is the number of **vertices**
dropped. Works on non-manifold input as is: nothing is manifoldized.
`return_maps=True` appends the `vertex_map` / `face_map` dict; nothing is
created, so no entry is `-1`.

### `remove_long_edge_faces(vertices, faces, factor, *, on_non_manifold="repair", return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop every face with an edge longer than `percentile95(edge length) * factor`,
one global threshold over the mesh's own edge-length distribution; `factor <= 0`
disables, a non-finite `factor` raises `ValueError`. `removed` is the number of faces dropped; unreferenced vertices go
with them. Follow it with `remove_spurious_components` to drop the debris it
cuts loose. `on_non_manifold` and `return_maps` are described under
`close_holes`.

### `remove_long_edge_faces_local(vertices, faces, factor, rings=3, *, on_non_manifold="repair", return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop every face whose longest edge exceeds `factor` × the local edge scale: a
vertex's scale is the median length of the edges inside its k-ring (every edge
with an endpoint at BFS depth `< rings`), a face's scale the largest of its three
vertex scales. A surface that merely gets sparser keeps its own scale and
survives; a face spanning between denser regions does not. `factor <= 0`
disables, a non-finite `factor` raises `ValueError`; the per-vertex cost grows with the k-ring, so keep `rings` small. `on_non_manifold` and `return_maps` are described under
`close_holes`.

### `remove_long_edge_faces_capped(vertices, faces, factor=2.0, reach=4.0, cone=0.35, *, on_non_manifold="repair", return_maps=False) -> (v, f, removed) | (v, f, removed, maps)`

Drop long-edged faces (longest edge > `factor` × the median longest edge over all
faces) that cap a cavity: probes on both sides of the centroid along the normal,
at 0.5, 1, 2, …, `reach` × the longest edge (past a 4-edge probe radius, every
half radius), hit when the nearest mesh surface
lies within `cone` × the probe distance. A lid across an open box or a sheet
under a chassis has surface behind it and goes; a coarsely sampled real surface
has nothing behind it and stays, which no edge-length statistic can tell apart.
`factor`, `reach` or `cone <= 0` disables; a non-finite parameter or `cone >= 1`
(the face's own plane sits at exactly one probe distance) raises `ValueError`.
`on_non_manifold` and `return_maps` are described under `close_holes`.

### `remesh(vertices, faces, edge_length, iterations=3, vertex_sizing=None, adapt=False, approx_error=0.0, min_adaptive_mult=0.25, max_adaptive_mult=4.0) -> (v, f)`

Isotropic remeshing (flip/collapse/relocate/refine) toward a uniform target
`edge_length`, in the same world units as the input vertices — not a ratio.
`iterations` is the number of remeshing passes (more passes converge closer
to uniform edge length; 3 is a reasonable default for moderately
non-uniform input). An `edge_length` that is not finite and `> 0`, and
`iterations <= 0`, raise `ValueError`.

#### Per-vertex sizing field

`vertex_sizing` is an optional `[N]` float32 array — one **target edge
length** per input vertex, in world units — that replaces the single uniform
target, so the split, collapse and tangential-smoothing passes grade the mesh
where *you* ask rather than where curvature does.

```python
# twice as fine over a region of interest as everywhere else
sizing = np.full(len(v), 0.01, dtype=np.float32)
sizing[roi] = 0.005
v, f = hm.remesh(v, f, edge_length=0.01, vertex_sizing=sizing)
```

Because the field is per vertex, a target stated in *image pixels* is
expressible as `target_edge_px / footprint_v`, so a surface a camera sees from
varying distance comes out uniform where it is *measured* rather than where it
is stored.

Notes:

- Unlike `simplify`'s `vertex_max_error`, the field is **read-only** — nothing
  is compacted onto the survivors, so the return stays the usual `(v, f)` pair
  and the input array is never mutated.
- `edge_length` is still required: the passes that never consult the field read
  it, and the field's own mean is the natural value to pass. One such pass is
  the degenerate-face guard, so targets below about a sixth of `edge_length`
  are not honoured.
- Every entry must be finite and `> 0`; a length other than `len(vertices)`, a
  non-1-D array, or a bad entry raises `ValueError` (the C++ API only warns and
  carries on as if the field had not been supplied — the binding refuses so a
  silently ungraded result is never what you get back). Input that requires topology repair is rejected,
  because repair may remap or add vertices, so call
  `repair()` first and state the field over *its* output.

#### Curvature-adaptive sizing

`adapt=True` derives a per-vertex target from local curvature instead of using
one length everywhere: curved regions get shorter edges, flat ones longer, so
the same fidelity costs fewer triangles. `approx_error` is the target geometric
deviation (`0.0` derives one from `edge_length`); tightening it buys fidelity
with triangles.

`min_adaptive_mult` / `max_adaptive_mult` clamp the per-vertex target to that
multiple of the base length. **They matter**: the underlying struct defaults
both to `1.0`, which pins the field flat and makes `adapt` a no-op, so the
binding defaults them to the usable `0.25` / `4.0` range instead. Setting
`min_adaptive_mult=1.0, max_adaptive_mult=1.0` reproduces the uniform result
exactly.

```python
# stay within 1 mm of the input surface, at whatever density that costs
v, f = hm.remesh(v, f, edge_length=0.01, adapt=True, approx_error=1e-3)
```

`approx_error` also acts without `adapt`: crease vertices crowded closer than
the target length merge when that moves the surface by no more than it (see
`RemeshIsotropic` in `FEATURES.md`). The default leaves real features alone; a
larger value thins a rough scan further and takes relief of that size with it.
It must be finite and `>= 0` in either
mode, and `adapt=True` requires finite `0 < min_adaptive_mult <= max_adaptive_mult`
(`ValueError` otherwise, including NaN or infinity).

Given both, `adapt` and `vertex_sizing` **intersect** per vertex — the finer
target wins — so you can ask for no face coarser than your own field allows and
none so coarse it leaves the surface. A caller field coarser than the curvature
one is simply not the binding constraint and changes nothing.

### `class Mesh`

A thin facade over `halfmesh::Mesh` for file-based I/O and interop with the
array ops above.

- `Mesh()` — empty mesh.
- `Mesh.from_arrays(vertices, faces) -> Mesh` (static) — build a `Mesh` from
  the same `[N,3]`/`[M,3]` arrays the array ops use (same validation: an
  out-of-range face index raises `ValueError`).
- `to_arrays() -> (v, f)` — `(float32[N,3], uint32[M,3])` copies of the
  current geometry.
- `load(path)` — load `.ply` / `.gltf` / `.glb` / `.obj` (format from the
  extension). Raises `RuntimeError` on failure (missing file, malformed data).
- `save(path, binary=True)` — save as `.ply` / `.gltf` / `.glb` / `.obj`
  (format from the extension). `binary=False` writes ASCII PLY; the glTF
  container follows the extension (`.glb` binary, `.gltf` JSON) and OBJ is
  always text. Raises `RuntimeError` on failure.
- `join(other)` — append a copy of `other`: its vertices and faces after this
  mesh's, indices shifted, nothing welded. When this mesh is empty, all of
  `other`'s attributes are preserved; otherwise an attribute (colors, normals,
  texture) survives only when both meshes carry it; textures are concatenated
  and `other`'s blob ids shifted.
- `n_vertices: int`, `n_faces: int` — read-only counts.
- `has_texcoords: bool` — whether the mesh carries per-face-corner UVs
  (read-only).
- `has_texture: bool` — whether it also carries texture images, not only the
  UV layout (read-only).

### `sample_points(vertices, faces, density, seed=0) -> points`

Area-uniform random points on the surface (Turk, Graphics Gems 1990): each face
gets `floor(area * density)` points plus one more with the probability of the
fraction left, each uniform in its triangle. Deterministic for a given `seed`.
Returns `[N,3] float32` points. Raises `ValueError` unless `density` is finite and `>= 0`.

### `is_watertight(vertices, faces) -> bool`

True if every edge is shared by exactly two faces traversing it in opposite
directions: closed, edge-manifold and consistently oriented, so the surface
bounds a volume. Two shells touching at a vertex qualify; unreferenced vertices
are ignored; an empty mesh is not watertight. Read-only (no repair).

### `compute_volume(vertices, faces, plane=None) -> float | (above, below)`

The enclosed volume by the divergence theorem, in double, exact for a
watertight surface (positive when the faces wind counter-clockwise seen from
outside), referenced to the bounding-box center so coordinates far from the
origin lose no digits. With `plane = (a, b, c, d)` (`a*x + b*y + c*z + d = 0`,
normalized here) each face contributes the prism between it and its projection
onto the plane, split where it crosses it, and the call returns
`(above, below)`: for a watertight surface their sum is the enclosed volume;
for an open one whose boundary lies on the plane (a stockpile on its ground)
it is the volume it closes against the plane, `above` the fill and `-below`
the cut. Raises `ValueError` for a zero or non-finite plane.

### `sub_mesh(vertices, faces, face_indices) -> (v, f, vertex_map)`

Copy the given faces, in that order, and the vertices they reference, in order
of first reference; `vertex_map` holds each new vertex's source index
(`v == vertices[vertex_map]`). Raises `ValueError` for an out-of-range index.

### `subdivide_faces(vertices, faces, selected, *, return_maps=False) -> (v, f, added) | (v, f, added, maps)`

Split every face flagged in `selected` (a boolean array, one entry per face)
1-to-4 at its edge midpoints, and every neighbour sharing a split edge into 2
or 3 (red-green closure), so the mesh stays conforming. Returns the new arrays
and the number of vertices added. Raises `ValueError` if `selected` is not a
boolean array with one flag per face, or if the input needs topology repair
(the flags are indexed by input face; call `repair()` first).
`return_maps=True` appends the `vertex_map` / `face_map` dict described under
`close_holes`; the pieces of a split face carry that face's index.

### `unwrap(input_path, output_path, resolution=4096, padding=2, allow_rotation=True, max_cone_error=0.05, cut_to_disk=False, max_uv_distortion=0.0, repair_carve_rings=0, fold_rescue_slits=0, tiny_chart_side=0.0, debris_chart_faces=0, pack_footprints=True) -> dict`

File-based UV-atlas generation: load `input_path` → weld/clean prelude
(`RemoveDuplicateVertices` + `RemoveDegenerateFaces` +
`RemoveUnreferencedVertices` — unwelded input makes every edge a boundary
and fragments segmentation into one chart per face) → `GenerateAtlas` →
save to `output_path`. Deliberately file-based rather than array-based: it
reuses the exact `examples/Unwrap.cpp` flow and keeps every UV-convention
subtlety (absolute-pixel atlas space in memory, normalized UVs in PLY,
half-texel offset in glTF) inside halfmesh's own `Save`, instead of
re-deriving it at the Python boundary.

- `resolution` — target atlas page size in texels (square pages).
- `padding` — texel padding between packed charts (same default as `AtlasParams::padding`).
- `allow_rotation` — whether the packer may rotate charts for a tighter fit.
- `max_cone_error` — segmentation cone-fit budget
  (`ParametrizeParams::developableMaxConeError`): larger ⇒ fewer, larger
  charts at slightly more distortion.
- `cut_to_disk` — Seamster cut-to-disk (`ParametrizeParams::cutToDisk`):
  slit closed / multiply-connected charts into one disk instead of
  bisecting them; the chart-count reducer on hole-riddled MVS meshes.
- `max_uv_distortion` — symmetric-Dirichlet cap
  (`ParametrizeParams::developableMaxUvDistortion`); values must exceed the 4.0
  isometry floor (4.4 is the sane setting). `0` (the default) does **not**
  disable the check — it selects an internal ship-ability bar (sym-Dirichlet
  200), so only charts stretched past all use are split; a value here tightens
  that bar. See `docs/BENCHMARKS.md` §4 for the attribution matrix.
- `repair_carve_rings` — failure-localized repair split
  (`ParametrizeParams::repairCarveRings`): `0` disables (the default — blind
  PCA bisection of folding charts); when `> 0`, a folding chart is first split
  by carving off the faces within this many `TopoNeighbor` rings of the
  diagnosed failure, falling back to PCA bisection when the failure isn't
  localized. `2` is the sane on-value. **Default `0` (off)** — see
  `docs/BENCHMARKS.md` §4 for the measured sweep and why it stayed off.
  Combined with `fold_rescue_slits` this measured *worse* than either knob
  alone on `mesh.ply` and fine on a Truck-class mesh, so measure the pair on
  your own mesh before enabling both. On a Truck-class mesh this knob moves
  the chart count only −0.2 %, but is the cheapest arm measured (−23 % time).
- `fold_rescue_slits` — fold-rescue slit count
  (`ParametrizeParams::foldRescueSlits`): `0` disables (the default); when
  `> 0`, a folding chart is slit from its worst interior vertex to the
  boundary and re-flattened, up to this many times, instead of being split
  into multiple charts. `2` is the sane on-value. **Default `0` (off)** —
  combined with `repair_carve_rings` this measured *worse* than either knob
  alone on `mesh.ply` and fine on a Truck-class mesh, so measure the pair on
  your own mesh before enabling both. The rescue cuts from an *interior*
  vertex, so it is weakest where charts are already tiny: −9.9 % on
  `mesh.ply`, −2.0 % on a Truck-class mesh at 5.9 faces/chart
  (`docs/BENCHMARKS.md` §4).
- `tiny_chart_side` — per-size padding trigger, max unpadded chart bounding
  side in texels (`AtlasParams::tinyChartSide`): charts at or under this size
  get a 1-texel gutter instead of `padding`. `0` disables (the default).
  Packing-only — never changes the chart partition. Worth a control run
  against a simple global `padding=1`, because which of the two wins is
  mesh-dependent and not predictable from chart statistics: at an identical
  partition on two same-class Truck/Ignatius scenes, `tiny_chart_side=8` won
  on one (0.3808 against 0.3472) and lost on the other (0.3374 against
  0.3910) (`docs/BENCHMARKS.md` §4). Coverage is texels, not quality —
  `padding=1` is where seam bleed starts, and is unbaked.
- `debris_chart_faces` — per-size padding trigger, chart face-count
  (`AtlasParams::debrisChartFaces`): charts with this many faces or fewer get
  a 1-texel gutter instead of `padding`. `0` disables (the default).
  Packing-only — never changes the chart partition.

Raises `ValueError` for a knob no run could honour, rather than working from it:
`resolution == 0`, or a `padding` leaving no page (`2*padding >= resolution`, evaluated without overflow for any `padding`); a
`max_cone_error` that is not finite and positive; a `max_uv_distortion` in
`(0, 4]`, which is at or below the isometry floor and so splits every chart in
the mesh; a `fold_rescue_slits` or `repair_carve_rings` above 16, each unit of
which re-flattens or re-splits a chart; a negative or non-finite
`tiny_chart_side`. A C++ caller setting `developableMaxUvDistortion` into
`(0, 4]` gets a warning and the internal ship-ability bar instead.

Returns a `dict`:

| Key | Meaning |
|---|---|
| `charts` | number of UV charts produced by segmentation |
| `pages` | number of atlas pages the charts were packed into |
| `width`, `height` | final atlas page dimensions in texels |
| `occupancy` | fraction of atlas area covered by charts, `[0, 1]` (0 only for a degenerate empty atlas) |
| `coverage` | fraction of the texel budget under actual UV triangles, `[0, 1]` — the honest density number (`occupancy` is padded-rect fill and reads far higher with many small charts). Triangle areas are summed absolute, so a non-injective chart's doubled-back area counts twice; it is a mean over pages, so a near-empty second page roughly halves it |
| `fit_attempts` | number of fit-to-resolution packing probes it took to fit the target page size |
| `fit_scale` | the single global scale fit-to-resolution applied to every chart. 1.0 is ambiguous — it is also the value when the solve could not produce a usable scale, and `fit_attempts` is 0 on that path too |
| `max_chart_extent` | widest **unpadded** chart side in texels, in the packed atlas |
| `padding_applied` | `{nominal, min, n_charts_reduced}` — the requested gutter, the narrowest one actually applied, and how many charts got it |
| `vertices`, `faces` | vertex/face counts of the (welded) output mesh |

`fit_scale` and `max_chart_extent` go together. The packer solves
`k = min(k_area, (resolution - 2*padding) / widest_chart)`, so a `fit_scale`
well below what the chart areas alone would justify, together with a
`max_chart_extent` close to `width`, means **one** oversized chart set the
scale for every other chart — as opposed to charts simply being small because
there are many of them. Without these two you would have to read the UVs back
out of the written mesh to tell those apart.

`padding_applied` matters when `tiny_chart_side` or `debris_chart_faces` is on:
those give the charts they select a 1-texel gutter while `padding` still reads
2, and `min` is the only thing that reports it. It decides whether the atlas is
mipmappable — halving resolution averages 2×2 texel blocks, so a narrowed
gutter bleeds between charts at a lower mip level than you asked for.

Raises `RuntimeError` if `input_path` fails to load or `output_path` fails
to save.

`pack_footprints` (default `True`) packs the charts' footprints instead of
their bounding rectangles (`AtlasParams::packFootprints`); compare `coverage`
across the two, `occupancy` measures different things in each.

### `pack_rectangles(sizes, page_size=1024, mode="grow", max_page_size=None, padding=2, allow_rotation=True, power_of_two=False, square=False) -> dict`

Pack integer pixel rectangles into texture pages, with no mesh involved: sprite
sheets, lightmaps, repacking the patches of an existing texture. It is the same
two-tier skyline and shelf packer `unwrap()` runs on mesh charts, so it stays
near-linear on 100k+ small rectangles.

`sizes` is an `[N,2]` **integer** array of `(width, height)` pairs. A float array
would be truncated and a boolean one read as 1s, so both raise `ValueError`, as
do a negative size and one above `2**31 - 1`. A zero width or height is
degenerate: that entry is left unpacked rather than raising.

- `page_size` — an `int` for a square page or a `(width, height)` pair, `> 0`.
  In `"grow"` mode it is the starting page; the fixed modes use it as is.
- `mode`:
  - `"grow"` repacks from scratch on a page doubled in size until every rect fits
    one page, or until `max_page_size` is reached.
  - `"single"` packs one fixed-size page; whatever does not fit comes back with
    `packed == False`.
  - `"multi"` opens as many fixed-size pages as needed.
- `max_page_size` — `"grow"` only: an `int` or `(width, height)` growth cap,
  `0` leaving that axis unbounded. Passing it with a fixed mode raises
  `ValueError`, since those modes never resize the page and the cap would be
  silently ignored.
- `padding` — gutter texels kept on all four sides of every rect.
- `allow_rotation` — let the packer turn a rect 90°.
- `power_of_two` / `square` — round each page dimension up to a power of two,
  or force square pages.

Returns a `dict`:

| Key | Meaning |
|---|---|
| `rects` | `int32 [N,4]`: `(x, y, w, h)` of each rect on its page, gutter excluded; `w`/`h` are swapped for a rotated rect, all zero for an unpacked one |
| `page` | `uint32 [N]`: the page each rect landed on |
| `rotated` | `bool [N]`: whether the rect was turned 90° |
| `packed` | `bool [N]`: whether it was placed at all |
| `pages` | number of pages used (0 when a multi-page run packed nothing; `"single"` always reports its one page) |
| `n_packed` | number of rects placed |
| `width`, `height` | page dimensions in texels, after growth and rounding |
| `packed_area` | placed area **including** gutters |
| `occupancy` | `packed_area / (width * height * pages)` |

Every per-rect array is in input order, even though the packer sorts internally.

```python
sizes = np.array([[w, h] for w, h in sprite_shapes], dtype=np.int32)
side = hm.estimate_square_texture_size(sizes, target_occupancy=0.85)
out = hm.pack_rectangles(sizes, page_size=side, padding=1)
x, y, w, h = out["rects"][i]  # where sprite i goes (w/h swapped if out["rotated"][i])
```

### `pack_footprints(masks, max_page_size=0, size_multiple=0, block_size=4, allow_rotation=True) -> dict`

Pack a list of binary masks (2-D boolean or integer arrays, non-zero = footprint) by their
footprints instead of their bounding rectangles, so irregular shapes nest into
each other's empty corners; any gutter must be part of the masks.
`max_page_size` bounds the page side (0: unbounded); each page is cropped to
its content and rounded up to `size_multiple` (0: a power of two). A rotated
mask is placed as `np.rot90(mask)`. Returns `{rects [N,4] int32 (x, y, w, h),
page [N], rotated [N], packed [N], page_sizes [(w, h)], n_packed,
footprint_area, occupancy}`, each per-mask array in input order; an empty mask
is left unpacked. Raises `ValueError` for a mask that is not 2-D or not boolean
or integer, `block_size` outside 1..65536 or a negative bound.

### `estimate_square_texture_size(sizes, multiple=0, target_occupancy=0.9) -> int`

Approximate the smallest square page side that holds `sizes` (same `[N,2]`
integer `(width, height)` array as `pack_rectangles`) at `target_occupancy`, and
never smaller than the longest rect side. The result is rounded up to a
multiple of `multiple`, or to a power of two when `multiple` is `0`. It is an
estimate from area, not a packing, so it makes a good starting `page_size` for
`pack_rectangles`. Raises `ValueError` for `target_occupancy` outside `(0, 1]`
or a negative `multiple`.

## Worked example

Load a noisy scan, run the standard cleanup pipeline, and generate a UV
atlas from the result:

```python
import halfmesh as hm

# Load
mesh = hm.Mesh()
mesh.load("noisy_scan.ply")
v, f = mesh.to_arrays()

# Clean → drop debris → denoise → decimate → patch small holes
v, f = hm.repair(v, f)
v, f, _ = hm.remove_long_edge_faces(v, f, factor=2.0)
v, f, _ = hm.remove_spurious_components(v, f)
v, f, _ = hm.remove_spikes(v, f)
v, f = hm.smooth(v, f, iterations=10, method="taubin")
v, f = hm.simplify(v, f, target=0.5)          # keep ~50% of faces
v, f, closed = hm.close_holes(v, f, max_hole_edges=50)
print(f"closed {closed} holes")

# Save the cleaned mesh, then generate a packed UV atlas from it
hm.Mesh.from_arrays(v, f).save("clean.ply")
meta = hm.unwrap("clean.ply", "clean_uv.ply", resolution=2048)
print(f"{meta['charts']} charts across {meta['pages']} page(s), "
      f"{meta['occupancy']:.1%} occupancy")
```

Remember: `v, f` are reassigned after every array-op call because each call
returns new arrays — the mesh may have been re-indexed under the hood.

## Pieces that share a cut

A mesh too large to hold or decimate at once can be processed in pieces: each
piece keeps the cut locked, and a second pass decimates the strip around it.

```python
# per piece: the cut is locked
v, f, info = hm.simplify(v, f, vertex_max_error=piece_bound, lock_boundary_mask=cut,
                         bound="distance", return_info=True)
# after the caller's weld along the cut: the strip of faces around it
sv, sf, sinfo = hm.finish_seam(strip_v, strip_f, strip_bound, held=outside_band,
                               bound="distance", reference_vertices=input_v,
                               reference_faces=input_f, reference_max_error=input_bound,
                               return_info=True)
# sinfo["vertex_map"] / ["face_map"] say which strip elements survived, to splice back
```

The weld, the choice of the strip and the bound of each strip vertex are the
caller's; the finish never needs more than the strip. `outside_band` is `True`
on the strip vertices the rest of the mesh hangs on.

`input_v`, `input_f` and `input_bound` are the faces of the pieces as they were
before their own pass, with the bound of each vertex. The strip is then decimated
as if the mesh had never been cut, and stays within the bound of the input.

Under `bound="quadric"` there is no reference: pass the pieces'
`info["vertex_error"]` as `vertex_error` (the larger of the two at a welded
vertex), and the strip is decimated with what they left of the bound.

### Decimating a tiled mesh under the distance bound

**Which faces the seam reference needs.** Every input face within the reach of the
strip vertices that may move (those not `held`), plus the largest tolerance, plus
two input faces. For a surface extracted on a voxel grid, with a tolerance below a
voxel and a strip that moves up to 4 voxels from the cut, that is 4 + 1 + 2 voxels:
keep the faces within 7 voxels of the cut.

- A wider band changes next to nothing but the memory it takes.
- With a narrower one the result is still within the bound of what the band holds.
  The strip beyond the band stays as it is, so more faces are left; and input just
  past the edge of the band, inside the strip, is not measured.
- The pieces' faces may be welded along the cut or passed as they are, each piece
  with its own vertices, one after the other. Welding saves about a percent of the
  strip's faces: along an unwelded cut the reference has two open edges, and each is
  followed as one.

**Surface the reference does not contain.** What is decided is the distance to the
nearest point of the reference, wherever that is:

- further than the tolerance: the vertex and the faces at it stay as they are. A
  hole that a piece's own pass closed is such a place, but for the ring of its fill
  next to the rim. To have the fill decimated in the seam pass, append its faces to
  the reference as they were before the piece's pass, or leave the hole open there
  and let `finish_seam` close it: a fill made in the same call joins the reference
  by itself.
- within the tolerance of the edge of a band: it is measured against that edge, as
  against any other point of the reference. It may be decimated where the result
  stays that near, so it does not leave the bound; it has little room.

**When `whole_faces` matters.** Seldom, and not because the input's faces are
large. Without it a new face is measured along its edges, and by every input vertex
and edge it stands for. It can still be too far from the input where its three edges
lie along the surface and its middle does not: across the inside of a part a few
tolerances thick that is rough or tangled. The example is a branch or a bar in the
scan of a cluttered scene: there a few faces in ten thousand cut through one, by a
fraction of a tolerance. Smooth thin bodies, plates and boxes of large triangles, and
surfaces extracted on a grid finer than their details do not show it. Turn it on
where the limit has to hold at every point of the output without exception; leave it
off otherwise, since it costs time.

**Coming from 0.5.3.** `vertex_error` no longer goes with `bound="distance"`:

```python
# 0.5.3: the strip has what the pieces left of the bound
sv, sf, sinfo = hm.finish_seam(strip_v, strip_f, strip_bound, held=held, bound="distance",
                               vertex_error=spent, return_info=True)
# 0.6.0: the strip has the whole bound, measured against the pieces' input
sv, sf, sinfo = hm.finish_seam(strip_v, strip_f, strip_bound, held=held, bound="distance",
                               reference_vertices=input_v, reference_faces=input_f,
                               reference_max_error=input_bound, return_info=True)
```

What the pieces' passes return as `vertex_error` then has no use here. Keep their
input faces around the cut instead, with the bound of each vertex.

## Threading and the GIL

Every array op and `Mesh.load`/`Mesh.save`/`Mesh.join`/`unwrap` release the GIL for the
duration of the native call (`py::gil_scoped_release`), so a single
long-running halfmesh call does not block other Python threads. That said,
**halfmesh already parallelizes its own heavy phases internally** — remeshing,
simplification setup, the parts of a large bounded decimation, smoothing, hole
filling, and chart flattening all run on halfmesh's own worker-pool
(`BS::light_thread_pool`) instances, with deterministic (order-independent)
results. Do not additionally wrap calls to
`hm.simplify`/`hm.remesh`/etc. in a Python-level `ThreadPoolExecutor` or
`multiprocessing.Pool` expecting extra speedup from data parallelism within
a single mesh — you'll mostly just add scheduling overhead and, across
processes, pay full mesh-copy cost. Running independent *meshes* through a
process pool is fine and does help if you have many small meshes to process.

A `Mesh` instance is not safe to share across threads: `Mesh.load` and
`Mesh.save` release the GIL while mutating/reading the instance, so two
Python threads touching the same `Mesh` concurrently can race into a crash.
Give each thread its own instance.

## Deliberately absent

The following are recorded as out of scope for this package, not
oversights:

- **Torch tensors on the CPU** — the boundary there is numpy only, on purpose: convert
  with `torch.from_numpy(v)` / `v.numpy()`, which copies nothing. Arrays
  [on a GPU](#arrays-that-are-on-the-gpu-already) pass over DLPack, which needs no
  torch either.
- **Texture baking** (`BakeAtlas`, `BakeOntoAtlas`, `RebakeTexture`,
  `DefragmentTexture`, `BakeParams::faceMask`, source-image resolvers)
  — not bound yet. It needs image-array marshalling and a
  Python-subclassable source resolver, and is planned as its own follow-up
  designed together with the texturing-stage consumer.
- **Image utilities** (`Util/Raster.h`: `RasterizeTriangleBary`, `Dilate`,
  `PushPullFill`; `Util/Sampler.h`) — numpy and OpenCV already cover raster
  and image work in Python; these are the C++ building blocks of baking and
  texturing.
- **Per-element attributes on `Mesh`** — vertex colors and normals, per-corner
  UVs and textures are carried through `load`/`save`, but `to_arrays` returns
  geometry only. The array ops take and return bare geometry.
- **`AtlasResult::faceChart` / `chartPage`** — `unwrap()` is file-based, and
  the OBJ and glTF writers regroup the faces by texture page, so a per-face
  array would index the saved faces only for a PLY output.
- **Geometry queries with a numpy one-liner** — `ComputeArea`,
  `ComputeAABBox` and `ComputeMeanEdgeLength` are a line each on
  `to_arrays()`'s output; `IsManifold` is the half-edge build's pre-check and
  belongs with the representation API below (`repair()` fixes what it flags).
- **Low-level editing and the representation API** — index-level editing
  (`RemoveFaces`, `RemoveVertices`, `ECollapse`, `RemoveFacesOutside`),
  `HalfMesh`, adjacency queries, spatial indices, the texture-layout helpers
  (`ClassifyTexLayout`, `VertexAttributesSwapPop`,
  `VertexAttributesAppendNew`), the origin-map switches (`TrackOrigins`,
  `ClearOrigins`, `ArmFaceMirror`: `return_maps` returns the maps instead), and
  the half-edge pipeline scope. Every array op builds a fresh mesh, so there is
  no persistent structure to address or keep in sync. `repair()` bundles the individual
  repair passes (duplicate vertices/faces, degenerate faces, non-manifold).
- **Knobs not listed on a function** — the remaining `RemeshParams`,
  `ParametrizeParams` and `AtlasParams` fields, Taubin's `lambda`/`mu`, the
  smoothers' vertex lock mask, `Simplify`'s `minEdgeLength`,
  `SimplifyParams::partFaces` and `RepairParams::threads` keep their C++
  defaults, and so does `CloseHolesParams::threads` in `close_holes()`
  (`decimate_piece` and `finish_seam` set it from their `threads`).
  `decimate_piece` and `finish_seam` also take no face target and no repair
  switches (`PieceParams::repair`).
- **`RepairStats`** — `repair()` returns no counts; `return_maps` shows what
  became of each element.
- **openMVS interop** (`InteropOpenMVS.h`) — a C++-side concern (conversion
  between `halfmesh::Mesh` and `MVS::Mesh`); out of scope for the Python
  package.
- **macOS / Windows wheels** — only Linux x86_64 manylinux_2_28 wheels are
  built today; no current consumer needs the others.
