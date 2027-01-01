# AGENTS.md — halfmesh

Fast, compact **C++20 half-edge triangle-mesh processing library**. Standalone, MIT,
dependency-light.

## What it does
Half-edge connectivity + mesh repair, QEM decimation, isotropic remeshing,
HC-Laplacian and Taubin smoothing, Liepa hole-filling, a triangle KD-tree, PLY/glTF/OBJ I/O, volume/watertightness queries,
and a UV pipeline (D-Charts chart
segmentation → SLIM/ARAP flattening → uniform-density + skyline-packed texture atlas).

## Standing conventions (read before editing)
- PascalCase files: `Mesh.h` / `Mesh.cpp` (headers `.h`, sources `.cpp`).
- `#pragma once` (no include-guard macros).
- Namespace `halfmesh::`; an internal utility namespace `math::` is used by the headers.
- Assertions: **`ASSERT(expr)` only** — there are deliberately *no* `ASSERT_EQ`/`_NE`/…
  comparison-variant macros (they collide with googletest). `ASSERT` is `#ifndef`-guarded
  so a host project's own `ASSERT` wins when both are compiled together.
- Formatting: the repo `.clang-format` (tabs, `ColumnLimit: 0`, opening brace on its own
  line for class/struct/function). Run `clang-format -i` before committing.
- Every source file starts with a short MIT header block (filename + copyright + MIT note).
- Topology authority: once `halfMesh` exists it is primary and `faces` is a derived snapshot.
  Native mutators keep connectivity live and invalidate/regenerate `faces`; array mutators clear
  connectivity. After editing public `faces` directly, call `InvalidateHalfMesh()` before any
  half-edge consumer. OpenMVS-style multi-stage processing uses `BeginHalfEdgePipeline()` /
  `EndHalfEdgePipeline()` to harvest `faces` once; ordinary public calls still return synced.
  Writing a new op: a half-edge-native one starts `ListHalfEdges()`, then optionally
  `InvalidateFaces()`, and ends `SyncFacesOnPublicExit()`; an array-native one starts
  `SyncFaces()` and ends `halfMesh.Clear()`; a read-only array consumer calls `SyncFaces()`
  (or `SyncFacesConst()` from a `const` context) and nothing else.
- Processing targets **untextured** meshes: half-edge mutators drop face-keyed attributes.
  A method that happens to keep them aligned is a documented bonus, never a contract —
  see the policy table in `docs/FEATURES.md`.
- Test-only code (counters, stats, validators, `*ForTest` seams) is compiled only under
  `HALFMESH_TEST_HOOKS`, which the build sets with tests / perf / bench: a shipped library
  carries none of it and pays nothing for it. `HM_STATS(...)` (`src/ChartFlattenCache.h`)
  wraps one-line stats updates.
- Vertex representatives are all even only right after a Build; in-place mutators may leave
  odd ones, which nothing reads. `AllRepresentativesEven()` scans for it and
  `GuaranteeAlwaysEven()` is a full in-place rebuild: it is never the fix for a parity problem.
- **Python bindings ship with the C++ change, not after it.** A change that adds or
  alters a user-facing feature in `include/halfmesh/` — a `Mesh` op, a parameter, a
  result field, a default, or its validation — updates the Python side in the same PR:
  `python/binding.cpp`, the re-export and `__all__` in `python/halfmesh/__init__.py`,
  `python/tests/`, the API reference in `docs/PYTHON.md`, and a **Python** note in the
  CHANGELOG entry. A feature left unbound goes in the "Deliberately absent" list in
  `docs/PYTHON.md`, with the reason. Binding conventions: numpy in, new arrays out;
  release the GIL around native work; copy per-vertex / per-face argument arrays
  rather than alias them (the exceptions are read-only views held for the duration
  of the call: the vertex / face arrays in `repair` and in a bounded or locked
  `simplify`, the float per-vertex arrays of `simplify`, `decimate_piece` and
  `finish_seam`, and the reference arrays of those three). Arrays on a GPU
  (`python/GpuArrays.h`) come in over DLPack, are all read in place, masks too, and are
  never converted; what comes out is a new `GpuArray`. An overload for them takes what
  the numpy one takes, with the same defaults, less what the GPU refuses. Raise
  `ValueError` where the C++ only warns and carries on or silently drops input; refuse
  input requiring topology repair when an argument is indexed by input vertex or
  face and cannot be carried through the repair (`RequireIndexStableBuild`:
  `remesh` `vertex_sizing`, `subdivide_faces`, `remove_vertices_and_fill`). Before a release, diff the `Mesh.h` / `*Params` /
  `AtlasResult` surface since the last tag against `binding.cpp`; 0.4.0 had to be
  re-cut because ops from 0.3.0 and 0.4.0 had shipped unbound.

## Layout
- `include/halfmesh/` — public API headers (+ `Util/` helpers). See its AGENTS.md.
- `src/` — implementation TUs (the `Mesh` class is split across several `.cpp`). See its AGENTS.md.
- `tests/` — gtest suite + reusable test infra (corpus/metrics/golden) + perf + python crosscheck. See its AGENTS.md.
- `examples/` — five example CLIs (decimate / remesh / smooth / unwrap / texturebake). See its AGENTS.md.
- `python/` — the pip-installable `halfmesh` package: pybind11 `binding.cpp`, the
  `halfmesh/__init__.py` re-export, pytest suite under `python/tests/` (built by
  `pip install '.[test]'`, `-DHALFMESH_BUILD_PYTHON=ON`). Kept in sync with the C++ API —
  see the Python-bindings convention above.
- `cmake/` — `Utils.cmake` (warning flags helper) + `halfmeshConfig.cmake.in` (install/export).
- `docs/` — `FEATURES.md` (API tour + the representation/texture contracts),
  `TESTING.md` (layered testing strategy), `BENCHMARKS.md` (atlasbench harness
  + results vs xatlas/libigl/pmp/CGAL/BFF), `ATLAS_SEGMENTATION_DESIGN.md` (D-Charts
  segmenter design), `PYTHON.md` (bindings).
- `include/halfmesh/InteropOpenMVS.h` — opt-in converters to/from
  [openMVS](https://github.com/cdcseacave/openMVS)'s `MVS::Mesh`, guarded by
  `#if __has_include(<MVS/Mesh.h>)` (no hard dependency).
- This repo ships no vcpkg port of itself. A consumer (e.g. openMVS) carries its
  own `ports/halfmesh/` pinned to a released tag; that port must never patch the
  library — a fix lands as a commit here, then a tag, then a port bump there.

## Core types
- `halfmesh::Mesh` (`Mesh.h`) — geometry container: public `vertices`, `faces`,
  `faceTexcoords`, `texturesDiffuse`, …, plus a `HalfMesh halfMesh` member for
  connectivity. This is the main user-facing class (Load/Save/Simplify/Remesh/CloseHoles/…).
- `halfmesh::HalfMesh` (`HalfMesh.h`) — the compact half-edge structure (5 index arrays;
  twin = `h^1`, edge = `h/2`); O(1) adjacency iterators; `HALFMESH_TRIS=1` (triangles).

## Build & test
Set `$VCPKG_ROOT` (the toolchain auto-loads). Deps: eigen3, bshoshany-thread-pool,
opencv4 (no default features — only core/imgproc/imgcodecs are used), tinyply,
tinygltf, fast-float (header-only, OBJ parsing).
```sh
cmake -S . -B make -DHALFMESH_BUILD_TESTS=ON -DHALFMESH_BUILD_TOOLS=ON
cmake --build make -j8
ctest --test-dir make --output-on-failure
```
Options: `HALFMESH_BUILD_TESTS`, `HALFMESH_BUILD_TOOLS`, `HALFMESH_CUDA` (the GPU decimation;
needs the CUDA toolkit, no CI job has one, so run its tests on a machine with a GPU), `HALFMESH_BUILD_PERF`
(scaling guards, Release), `HALFMESH_BUILD_CROSSCHECKS` (libigl), `HALFMESH_TEST_HOOKS`
(test-only counters/stats/validators; forced on by tests, perf and bench), `HALFMESH_SANITIZE`
(ASan+UBSan, Linux), `HALFMESH_ATLAS_DEBUG` (compile in verbose cone-Lloyd /
flip-repair / flatten-init diagnostics on stderr; off = zero cost, no runtime
gate). Opt-in perf builds (all default OFF, and each changes float results so it
breaks the bit-identical goldens): `HALFMESH_NATIVE` (`-march=native`),
`HALFMESH_ARCH=<isa>` (e.g. `x86-64-v3`), `HALFMESH_LTO` (IPO/LTO) — for the
perf / bench / tools builds only. Build dirs `make*/` are gitignored.

## Gotchas
- macOS is case-insensitive; **Linux CI is not** — keep `#include` casing exact (PascalCase).
- The `make/` build dir and `vcpkg_installed/` are gitignored.
- `.gitignore` is intentionally minimal: only build/generated artifacts are ignored;
  assume everything else is tracked.
