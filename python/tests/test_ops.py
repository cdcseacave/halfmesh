import numpy as np
import pytest

import halfmesh as hm


def _grid_mesh(n=64, noise=0.05, seed=0):
    """n x n vertex grid over [0,1]^2 with gaussian z-noise; 2*(n-1)^2 triangles."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    z = rng.normal(0.0, noise, size=xs.shape)
    v = np.stack([xs, ys, z], axis=-1).reshape(-1, 3).astype(np.float32)
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            i = r * n + c
            faces.append((i, i + 1, i + n))
            faces.append((i + 1, i + n + 1, i + n))
    return v, np.asarray(faces, dtype=np.uint32)


def _cube_mesh():
    """Unit cube, 8 vertices / 12 triangles, closed and manifold."""
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
         [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
         [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.uint32,
    )
    return v, f


def _euler_characteristic(v, f):
    edges = {
        tuple(sorted(e))
        for tri in f
        for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
    }
    return len(v) - len(edges) + len(f)


def test_repair_welds_duplicate_vertices():
    v, f = _cube_mesh()
    v2 = np.concatenate([v, v]).astype(np.float32)
    f2 = f.copy()
    f2[6:] += 8  # half the faces point at the duplicate block
    rv, rf = hm.repair(v2, f2.astype(np.uint32))
    assert rv.shape == (8, 3) and rf.shape == (12, 3)
    assert rv.dtype == np.float32 and rf.dtype == np.uint32
    assert rv.flags["C_CONTIGUOUS"] and rf.flags["C_CONTIGUOUS"]


def test_ops_accept_castable_dtypes():
    v, f = _cube_mesh()
    rv, rf = hm.repair(v.astype(np.float64), f.astype(np.int64))
    assert rv.dtype == np.float32 and rf.dtype == np.uint32


def test_repair_drops_duplicate_faces():
    v, f = _cube_mesh()
    f2 = np.concatenate([f, f[:1]])  # one exact duplicate face
    rv, rf = hm.repair(v, f2)
    assert rf.shape == (12, 3)  # one copy survives (geometry-preserving)


def test_ops_accept_empty_mesh():
    v = np.empty((0, 3), dtype=np.float32)
    f = np.empty((0, 3), dtype=np.uint32)
    rv, rf = hm.repair(v, f)
    assert rv.shape == (0, 3) and rf.shape == (0, 3)
    assert rv.dtype == np.float32 and rf.dtype == np.uint32


def test_repair_rejects_out_of_range_face_index():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 100]], dtype=np.uint32)
    with pytest.raises(ValueError):
        hm.repair(v, f)


def test_smooth_rejects_out_of_range_face_index():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 100]], dtype=np.uint32)
    with pytest.raises(ValueError):
        hm.smooth(v, f, 1, "taubin")


def test_smooth_taubin_reduces_noise_without_shrinking():
    v, f = _grid_mesh()
    sv, sf = hm.smooth(v, f, 20, "taubin")
    assert sf.shape == f.shape  # smoothing moves vertices, never topology
    assert sv[:, 2].std() < 0.5 * v[:, 2].std()
    assert abs(sv[:, 0].max() - 1.0) < 0.05


def test_smooth_rejects_unknown_method():
    v, f = _grid_mesh(n=8)
    with pytest.raises(ValueError):
        hm.smooth(v, f, 5, "banana")


def test_smooth_rejects_nonpositive_iterations():
    v, f = _grid_mesh(n=8)
    with pytest.raises(ValueError):
        hm.smooth(v, f, 0, "taubin")


def test_simplify_hits_a_ratio_target():
    v, f = _grid_mesh(noise=0.0)
    sv, sf = hm.simplify(v, f, 0.5, 0.0)
    assert len(sf) <= int(0.55 * len(f))
    assert len(sf) >= int(0.30 * len(f))


def test_simplify_hits_an_absolute_target():
    v, f = _grid_mesh(noise=0.0)
    sv, sf = hm.simplify(v, f, 500.0, 7.0)
    assert len(sf) <= 800  # fast sweep may stop above target, but nearby


def test_simplify_rejects_nonpositive_target():
    v, f = _cube_mesh()
    for target in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            hm.simplify(v, f, target)
    for aggressiveness in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            hm.simplify(v, f, 0.5, aggressiveness)


def test_simplify_vertex_max_error_bounds_the_decimation():
    # (a flat sheet would go down to two faces at no error under any bound)
    v, f = _grid_mesh(noise=0.002)
    tight = np.full(len(v), 1e-12, dtype=np.float32)
    loose = np.full(len(v), 0.01, dtype=np.float32)
    tv, tf, tb = hm.simplify(v, f, 1.0, vertex_max_error=tight)
    lv, lf, lb = hm.simplify(v, f, 1.0, vertex_max_error=loose)
    assert len(lf) < len(tf) <= len(f)
    # the bound comes back compacted onto the survivors, one entry each
    assert tb.shape == (len(tv),) and lb.shape == (len(lv),)
    assert tb.dtype == np.float32
    assert np.all(lb == np.float32(0.01))
    assert not np.shares_memory(loose, lb) and np.all(loose == np.float32(0.01))


def test_simplify_vertex_max_error_of_zero_locks_every_vertex():
    v, f = _grid_mesh(noise=0.0, n=16)
    locked = np.zeros(len(v), dtype=np.float32)
    sv, sf, sb = hm.simplify(v, f, 1.0, vertex_max_error=locked)
    assert len(sf) == len(f)
    assert len(sb) == len(sv)


def test_simplify_vertex_max_error_stops_at_whichever_comes_first():
    v, f = _grid_mesh(noise=0.0)
    loose = np.full(len(v), 0.01, dtype=np.float32)
    _, by_bound, _ = hm.simplify(v, f, 1.0, vertex_max_error=loose)
    # a target above what the bound allows is what stops the decimation
    target = (len(f) + len(by_bound)) // 2
    _, by_target, _ = hm.simplify(v, f, float(target), vertex_max_error=loose)
    assert len(by_target) <= target
    assert len(by_target) > len(by_bound)


def test_simplify_rejects_bad_vertex_max_error():
    v, f = _grid_mesh(noise=0.0, n=8)
    with pytest.raises(ValueError):  # wrong length
        hm.simplify(v, f, 1.0, vertex_max_error=np.zeros(len(v) - 1, dtype=np.float32))
    with pytest.raises(ValueError):  # wrong rank
        hm.simplify(v, f, 1.0, vertex_max_error=np.zeros((len(v), 1), dtype=np.float32))
    with pytest.raises(ValueError):  # exact mode only
        hm.simplify(v, f, 0.5, 7.0, vertex_max_error=np.full(len(v), 0.01, dtype=np.float32))


def test_simplify_vertex_max_error_follows_an_implicit_repair():
    v, f = _cube_mesh()
    duplicate_face = np.concatenate([f, f[:1]])
    bound = np.ones(len(v), dtype=np.float32)
    rv, rf, rb = hm.simplify(v, duplicate_face, 1.0, vertex_max_error=bound)
    assert len(rb) == len(rv) and len(rf) < len(f)
    with pytest.raises(ValueError, match="not manifold as indexed"):
        hm.simplify(v, duplicate_face, 1.0, vertex_max_error=bound, on_non_manifold="raise")
    with pytest.raises(ValueError, match="on_non_manifold"):
        hm.simplify(v, f, 0.5, on_non_manifold="fix")


def _bow_tie_grids(n=12):
    """Two noisy grids that touch in exactly one vertex (two faces on each side): non-manifold there."""
    v, f = _grid_mesh(n)
    shared, twin = n - 1, n * (n - 1)  # the (1, 0) corner of the first is the (0, 1) corner of the second
    v2 = np.delete(v + np.array([1.0, -1.0, 0.0], dtype=np.float32), twin, axis=0)
    f2 = np.where(f == twin, shared, np.where(f < twin, f + len(v), f + len(v) - 1)).astype(np.uint32)
    return np.concatenate([v, v2]), np.concatenate([f, f2]), shared


def _open_edge_vertices(f):
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return np.unique(unique[counts == 1])


def _positions(v):
    return {row.tobytes() for row in np.ascontiguousarray(v)}


def test_simplify_locked_vertices_stay_where_they_are():
    v, f = _grid_mesh(24)
    locked = np.zeros(len(v), dtype=bool)
    locked[np.random.default_rng(3).choice(len(v), 60, replace=False)] = True
    rv, rf, info = hm.simplify(v, f, 0.2, locked=locked, return_info=True)
    assert len(rf) < len(f)
    kept = info["vertex_map"]
    assert set(np.flatnonzero(locked)) <= set(kept[kept >= 0])
    survivors = kept >= 0
    assert np.array_equal(rv[survivors], v[kept[survivors]])  # bit for bit


def test_simplify_lock_boundary_keeps_every_open_edge_vertex():
    v, f = _grid_mesh(24)
    rv, rf = hm.simplify(v, f, 0.2, lock_boundary=True)
    assert len(rf) < len(f)
    assert _positions(v[_open_edge_vertices(f)]) <= _positions(rv)


def test_simplify_lock_boundary_mask_locks_only_the_selected_open_edges():
    v, f = _grid_mesh(24)
    boundary = _open_edge_vertices(f)
    mask = np.zeros(len(v), dtype=bool)
    mask[v[:, 0] == 0.0] = True  # one side of the square, plus nothing in the interior
    selected = boundary[mask[boundary]]
    rv, rf = hm.simplify(v, f, 0.05, lock_boundary_mask=mask)
    assert _positions(v[selected]) <= _positions(rv)
    assert not _positions(v[boundary]) <= _positions(rv)  # the other sides were free to move


def test_simplify_locks_follow_a_split_vertex_onto_its_copy():
    v, f, shared = _bow_tie_grids()
    locked = np.zeros(len(v), dtype=bool)
    locked[shared] = True
    rv, rf, info = hm.simplify(v, f, 0.3, locked=locked, return_info=True)
    at_pinch = np.all(rv == v[shared], axis=1)
    assert at_pinch.sum() == 2  # the vertex and its copy, both kept in place
    assert set(info["vertex_map"][at_pinch]) == {shared}


def test_simplify_return_info_maps_survivors_to_the_input():
    v, f = _grid_mesh(16)
    bound = np.full(len(v), 1e-4, dtype=np.float32)
    rv, rf, info = hm.simplify(v, f, 0.5, vertex_max_error=bound, return_info=True)
    assert set(info) == {"vertex_map", "face_map", "vertex_max_error", "vertex_error", "max_error"}
    assert info["vertex_map"].dtype == np.int64 and info["vertex_map"].shape == (len(rv),)
    assert info["face_map"].shape == (len(rf),) and info["vertex_max_error"].shape == (len(rv),)
    assert info["face_map"].min() >= 0 and info["face_map"].max() < len(f)
    assert len(np.unique(info["face_map"])) == len(rf)  # a face is never created, only dropped
    kept = info["vertex_map"] >= 0
    assert np.array_equal(rv[kept], v[info["vertex_map"][kept]])
    assert set(hm.simplify(v, f, 0.5, return_info=True)[2]) == {"vertex_map", "face_map"}


def test_simplify_rejects_bad_locks():
    v, f = _grid_mesh(8)
    for name in ("locked", "lock_boundary_mask"):
        with pytest.raises(ValueError, match=name):
            hm.simplify(v, f, 0.5, **{name: np.zeros(len(v) + 1, dtype=bool)})
        with pytest.raises(ValueError, match=name):  # numbers are not a mask
            hm.simplify(v, f, 0.5, **{name: np.zeros(len(v), dtype=np.uint8)})
    with pytest.raises(ValueError, match="exact-mode only"):
        hm.simplify(v, f, 0.5, 7.0, lock_boundary=True)


def test_repair_moves_nothing_and_keeps_the_order():
    v, f, shared = _bow_tie_grids()
    v = np.concatenate([v[:5], np.full((1, 3), 9.0, np.float32), v[5:]])  # an unreferenced vertex at 5
    f = np.where(f >= 5, f + 1, f).astype(np.uint32)
    rv, rf, maps = hm.repair(v, f, return_maps=True)
    vmap, fmap = maps["vertex_map"], maps["face_map"]
    assert np.array_equal(rv, v[vmap])  # every output vertex sits on its source, copies included
    assert np.array_equal(fmap, np.arange(len(f)))  # nothing dropped, nothing reordered
    assert np.array_equal(vmap[rf], f)  # each face still names the same input vertices
    survivors = vmap[: len(rv) - 1]
    assert np.all(np.diff(survivors) > 0) and 5 not in survivors  # order kept, the stray dropped
    assert vmap[-1] == shared + 1  # the copy is appended at the end
    assert hm.simplify(rv, rf, 0.5, on_non_manifold="raise")[1].shape[0] < len(rf)


def test_repair_steps_have_switches():
    v, f, shared = _bow_tie_grids()
    rv, rf = hm.repair(v, f, split_non_manifold=False, drop_unreferenced=False)
    assert np.array_equal(rv, v) and np.array_equal(rf, f)
    doubled = np.concatenate([f, f[:3], np.array([[0, 0, 1]], dtype=np.uint32)])
    assert len(hm.repair(v, doubled)[1]) == len(f)
    assert len(hm.repair(v, doubled, drop_duplicate_faces=False)[1]) == len(f) + 3
    assert len(hm.repair(v, doubled, drop_degenerate=False, drop_duplicate_faces=False)[1]) == len(doubled)
    twice = np.concatenate([v, v])
    assert len(hm.repair(twice, f, drop_unreferenced=False)[0]) == len(v) + 1  # welded, then the pinch split
    assert len(hm.repair(twice, f, weld=False, drop_unreferenced=False)[0]) == 2 * len(v) + 1
    near = v + np.float32(1e-6)
    both = np.concatenate([v, near])
    f_far = f.copy()
    f_far[1::2] += len(v)  # every other face names the shifted copies
    assert len(hm.repair(both, f_far, weld_epsilon=1e-4)[0]) < len(hm.repair(both, f_far)[0])


def test_repair_displace_moves_only_the_split_vertices():
    v, f, shared = _bow_tie_grids()
    rv, rf, maps = hm.repair(v, f, displace=0.01, return_maps=True)
    moved = np.any(rv != v[maps["vertex_map"]], axis=1)
    assert set(maps["vertex_map"][moved]) == {shared} and moved.sum() == 2
    assert np.linalg.norm(rv[moved] - v[shared], axis=1).max() < 0.01
    with pytest.raises(ValueError, match="displace"):
        hm.repair(v, f, displace=np.nan)
    with pytest.raises(ValueError, match="weld_epsilon"):
        hm.repair(v, f, weld_epsilon=-1.0)


def test_repair_does_not_alias_or_modify_its_input():
    v, f, shared = _bow_tie_grids()
    v0, f0 = v.copy(), f.copy()
    for vin, fin in ((v, f), (*_cube_mesh(),)):  # one that changes, one returned as it came
        rv, rf = hm.repair(vin, fin)
        assert not np.shares_memory(rv, vin) and not np.shares_memory(rf, fin)
        assert rv.flags["WRITEABLE"] and rf.flags["WRITEABLE"]
        rv[:] = 0
        rf[:] = 0
    assert np.array_equal(v, v0) and np.array_equal(f, f0)
    readonly_v, readonly_f = v.copy(), f.copy()
    readonly_v.setflags(write=False)
    readonly_f.setflags(write=False)
    assert len(hm.repair(readonly_v, readonly_f)[0]) == len(v) + 1


@pytest.mark.parametrize(
    "call",
    [
        lambda v, f, **kw: hm.close_holes(v, f, **kw),
        lambda v, f, **kw: hm.remove_small_components(v, f, 4, **kw),
        lambda v, f, **kw: hm.remove_spurious_components(v, f, 0.01, **kw),
        lambda v, f, **kw: hm.remove_long_edge_faces(v, f, 100.0, **kw),
        lambda v, f, **kw: hm.remove_long_edge_faces_local(v, f, 100.0, **kw),
        lambda v, f, **kw: hm.remove_long_edge_faces_capped(v, f, 100.0, **kw),
    ],
)
def test_topology_ops_return_maps_and_take_a_non_manifold_policy(call):
    v, f, shared = _bow_tie_grids()
    rv, rf, count, maps = call(v, f, return_maps=True)
    vmap, fmap = maps["vertex_map"], maps["face_map"]
    assert vmap.shape == (len(rv),) and fmap.shape == (len(rf),)
    known = vmap >= 0
    assert np.array_equal(rv[known], v[vmap[known]])  # nothing moved, the split copy included
    assert (vmap == shared).sum() == 2
    old = fmap >= 0
    assert np.array_equal(vmap[rf[old]], f[fmap[old]])  # a kept face names the same input vertices
    assert len(call(v, f)) == 3
    with pytest.raises(ValueError, match="not manifold as indexed"):
        call(v, f, on_non_manifold="raise")
    cv, cf = _cube_mesh()
    assert len(call(cv, cf, on_non_manifold="raise")) == 3


def test_remove_spikes_uses_the_input_as_indexed():
    v, f, shared = _bow_tie_grids()
    rv, rf, removed, maps = hm.remove_spikes(v, f, return_maps=True)
    assert removed == 4 and len(rv) == len(v) - 4  # the one-face corners; the pinch is not split
    assert np.array_equal(rv, v[maps["vertex_map"]])
    assert np.array_equal(maps["vertex_map"][rf], f[maps["face_map"]])
    with pytest.raises(TypeError):
        hm.remove_spikes(v, f, on_non_manifold="raise")


def test_close_holes_return_maps_marks_the_fill():
    v, f = _cube_mesh()
    rv, rf, closed, maps = hm.close_holes(v, f[2:], return_maps=True)  # the bottom is open
    assert closed == 1 and len(rf) == 12
    assert np.array_equal(maps["vertex_map"], np.arange(8))
    assert np.array_equal(maps["face_map"][:10], np.arange(10)) and np.all(maps["face_map"][10:] == -1)


def test_subdivide_and_fill_return_maps():
    v, f = _grid_mesh(6)
    selected = np.zeros(len(f), dtype=bool)
    selected[7] = True
    rv, rf, added, maps = hm.subdivide_faces(v, f, selected, return_maps=True)
    assert added == 3 and (maps["vertex_map"] == -1).sum() == 3
    assert np.array_equal(maps["vertex_map"][: len(v)], np.arange(len(v)))
    assert (maps["face_map"] == 7).sum() == 4 and maps["face_map"].min() >= 0
    interior = 6 * 2 + 2
    rv, rf, filled, maps = hm.remove_vertices_and_fill(v, f, np.array([interior]), return_maps=True)
    assert filled == 1 and interior not in maps["vertex_map"]
    known = maps["vertex_map"] >= 0
    assert np.array_equal(rv[known], v[maps["vertex_map"][known]])
    assert (maps["face_map"] == -1).sum() == 4  # a hexagonal hole takes four faces


def test_simplify_without_vertex_max_error_returns_a_pair():
    v, f = _cube_mesh()
    assert len(hm.simplify(v, f, 1.0)) == 2


def test_close_holes_makes_an_open_cube_watertight():
    v, f = _cube_mesh()
    rv, rf, closed = hm.close_holes(v, f[:-1].copy(), 4)
    assert closed == 1
    assert _euler_characteristic(rv, rf) == 2  # closed genus-0 surface


def test_close_holes_leaves_an_isolated_triangle_open():
    # its 3-loop outlines the triangle, and filling it would lay the triangle reversed on itself
    v, f = _cube_mesh()
    fv = np.array([[10, 10, 10], [11, 10, 10], [10, 11, 10]], dtype=np.float32)
    v2 = np.concatenate([v, fv])
    f2 = np.concatenate([f[:-1], np.array([[8, 9, 10]], dtype=np.uint32)])
    rv, rf, closed = hm.close_holes(v2, f2, 4)
    assert closed == 1
    assert len(rf) == len(f2) + 1


def test_remove_small_components_drops_a_floater():
    v, f = _cube_mesh()
    fv = np.array([[10, 10, 10], [11, 10, 10], [10, 11, 10]], dtype=np.float32)
    v2 = np.concatenate([v, fv])
    f2 = np.concatenate([f, np.array([[8, 9, 10]], dtype=np.uint32)])
    rv, rf, removed = hm.remove_small_components(v2, f2, 4)
    assert removed == 1
    assert len(rf) == 12


def _three_holes():
    """A 12 x 6 grid of unit cells with three holes: A, one cell (4 edges, perimeter 4,
    diagonal 1.41); B, two by two cells (8, 8, 2.83); C, one by three cells (8, 8, 3.16).
    B's centre vertex is left unreferenced, so masks must follow the repair's renumbering."""
    removed = {(1, 1), (3, 1), (4, 1), (3, 2), (4, 2), (8, 1), (8, 2), (8, 3)}
    xs, ys = np.meshgrid(np.arange(13), np.arange(7))
    v = np.stack([xs, ys, np.zeros_like(xs)], axis=-1).reshape(-1, 3).astype(np.float32)
    f = []
    for y in range(6):
        for x in range(12):
            if (x, y) not in removed:
                a = y * 13 + x
                f += [(a, a + 1, a + 14), (a, a + 14, a + 13)]
    return v, np.asarray(f, dtype=np.uint32)


def _closed_holes(rv, info):
    bounds = info["rim_offsets"]
    centres = [rv[info["rim_vertices"][a:b], 0].mean() for a, b in zip(bounds[:-1], bounds[1:])]
    return "".join(sorted("A" if x < 2.5 else "B" if x < 6 else "C" for x in centres))


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, "ABC"),
        ({"max_hole_edges": 4}, "A"),
        ({"max_hole_edges": None}, "ABC"),
        ({"max_hole_edges": 0}, ""),
        ({"max_hole_edges": None, "max_perimeter": 7.9}, "A"),
        ({"max_hole_edges": None, "max_diameter": 3.0}, "AB"),
        ({"max_hole_edges": 4, "max_perimeter": 100.0, "max_diameter": 100.0}, "A"),
    ],
)
def test_close_holes_limits(kwargs, expected):
    v, f = _three_holes()
    rv, rf, info = hm.close_holes(v, f, return_info=True, **kwargs)
    assert _closed_holes(rv, info) == expected


def test_close_holes_exclude_and_only():
    v, f = _three_holes()
    one_of_b = np.zeros(len(v), dtype=bool)
    one_of_b[3 * 13 + 5] = True
    rv, rf, info = hm.close_holes(v, f, exclude=one_of_b, return_info=True)
    assert _closed_holes(rv, info) == "AC"
    rim_of_c = (v[:, 0] >= 8) & (v[:, 0] <= 9) & (v[:, 1] >= 1) & (v[:, 1] <= 4)
    rv, rf, info = hm.close_holes(v, f, only=rim_of_c, return_info=True)
    assert _closed_holes(rv, info) == "C"
    assert hm.close_holes(v, f, only=rim_of_c, exclude=rim_of_c)[2] == 0


def test_close_holes_fill_modes_and_info():
    v, f = _three_holes()
    faces = {}
    for fill in ("triangulate", "refine", "refine_fair"):
        rv, rf, info = hm.close_holes(v, f, fill=fill, return_info=True)
        faces[fill] = len(rf)
        for name in ("vertex_map", "face_map", "fill_faces", "fill_offsets", "rim_vertices", "rim_offsets"):
            assert info[name].dtype == np.int64
        offsets, added = info["fill_offsets"], info["fill_faces"]
        assert len(offsets) == len(info["rim_offsets"]) == 4 and offsets[0] == 0 and offsets[-1] == len(added)
        assert np.array_equal(np.sort(added), np.flatnonzero(info["face_map"] == -1))
        for i in range(3):
            rim = info["rim_vertices"][info["rim_offsets"][i]:info["rim_offsets"][i + 1]]
            edges = {(t[k], t[(k + 1) % 3]) for t in rf[added[offsets[i]:offsets[i + 1]]] for k in range(3)}
            assert all((a, b) in edges for a, b in zip(rim, np.roll(rim, -1)))
    assert faces["triangulate"] == len(f) + 2 + 6 + 6
    assert faces["triangulate"] <= faces["refine"] == faces["refine_fair"]
    default = hm.close_holes(v, f)
    fair = hm.close_holes(v, f, fill="refine_fair")
    assert len(default) == 3 and np.array_equal(default[0], fair[0]) and np.array_equal(default[1], fair[1])


def test_close_holes_info_of_a_mesh_without_holes_is_empty():
    v, f = _cube_mesh()
    rv, rf, info = hm.close_holes(v, f, return_info=True)
    assert info["fill_faces"].size == 0 and info["rim_vertices"].size == 0
    assert info["fill_offsets"].tolist() == [0] and info["rim_offsets"].tolist() == [0]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fill": "smooth"}, "fill must be"),
        ({"max_perimeter": 0.0}, "max_perimeter"),
        ({"max_perimeter": float("nan")}, "max_perimeter"),
        ({"max_diameter": -1.0}, "max_diameter"),
        ({"max_diameter": float("inf")}, "max_diameter"),
        ({"exclude": np.zeros(3, dtype=bool)}, "exclude must be a boolean"),
        ({"only": np.zeros(91, dtype=np.int32)}, "only must be a boolean"),
        ({"return_info": True, "return_maps": True}, "not both"),
    ],
)
def test_close_holes_rejects_bad_arguments(kwargs, message):
    v, f = _three_holes()
    with pytest.raises(ValueError, match=message):
        hm.close_holes(v, f, **kwargs)


def _four_components():
    """An unreferenced vertex, then a 32-face sheet of area 16, one triangle of area 50,
    an 18-face patch of area 0.0009 and one triangle of area 0.00005."""
    v, f = [[-5.0, -5.0, 0.0]], []

    def grid(n, spacing, x0):
        base = len(v)
        v.extend([x0 + spacing * x, spacing * y, 0.0] for y in range(n + 1) for x in range(n + 1))
        for y in range(n):
            for x in range(n):
                a = base + y * (n + 1) + x
                f.extend([(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)])

    def triangle(size, x0):
        base = len(v)
        v.extend([[x0, 0, 0], [x0 + size, 0, 0], [x0, size, 0]])
        f.append((base, base + 1, base + 2))

    grid(4, 1.0, 0.0)
    triangle(10.0, 20.0)
    grid(3, 0.01, 40.0)
    triangle(0.01, 60.0)
    return np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.uint32)


@pytest.mark.parametrize(
    "kwargs, removed, left",
    [
        ({}, 0, 52),
        ({"min_faces": 2}, 2, 50),
        ({"min_area": 1.0}, 2, 33),
        ({"min_faces": 2, "min_area": 1.0}, 1, 51),
    ],
)
def test_remove_small_components_limits(kwargs, removed, left):
    v, f = _four_components()
    rv, rf, count = hm.remove_small_components(v, f, **kwargs)
    assert (count, len(rf)) == (removed, left)


def test_remove_small_components_keep():
    v, f = _four_components()
    keep = np.zeros(len(v), dtype=bool)
    keep[45] = True  # a vertex of the speck, as numbered before the repair
    rv, rf, removed, maps = hm.remove_small_components(v, f, 100, keep=keep, return_maps=True)
    assert removed == 3 and len(rf) == 1
    assert 45 in maps["vertex_map"] and maps["face_map"].tolist() == [51]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"min_area": -1.0}, "min_area"),
        ({"min_area": 0.0}, "min_area"),
        ({"min_area": float("nan")}, "min_area"),
        ({"keep": np.zeros(3, dtype=bool)}, "keep must be a boolean"),
        ({"keep": np.zeros(48)}, "keep must be a boolean"),
    ],
)
def test_remove_small_components_rejects_bad_arguments(kwargs, message):
    v, f = _four_components()
    with pytest.raises(ValueError, match=message):
        hm.remove_small_components(v, f, 2, **kwargs)


def test_remove_spurious_components_drops_debris_relative_to_the_sampling():
    """The cutoff is percentile55(edge) * factor ~ 2/63, so a 0.01-wide triangle is
    debris beside the fine grid while a unit cube, far coarser than the cutoff, stays."""
    gv, gf = _grid_mesh(n=64, noise=0.0)
    cv, cf = _cube_mesh()
    dv = np.array([[3, 3, 3], [3.01, 3, 3], [3, 3.01, 3]], dtype=np.float32)
    v = np.concatenate([gv, cv + np.float32(5), dv])
    f = np.concatenate(
        [gf, cf + np.uint32(len(gv)), np.array([[0, 1, 2]], dtype=np.uint32) + np.uint32(len(gv) + 8)]
    )
    rv, rf, removed = hm.remove_spurious_components(v, f)
    assert removed == 1  # counted in faces, unlike remove_small_components
    assert len(rf) == len(gf) + len(cf)
    assert len(rv) == len(gv) + len(cv)  # the debris vertices go with it


def test_remove_spurious_components_is_a_noop_at_factor_zero():
    v, f = _cube_mesh()
    rv, rf, removed = hm.remove_spurious_components(v, f, 0.0)
    assert removed == 0 and len(rf) == len(f)


def _cube_with_spikes():
    """Unit cube, plus an isolated vertex and a detached two-triangle strip: the strip's
    two tips have one face each, and dropping them leaves its middle edge's two
    vertices with none, so the sweep needs a second round."""
    v, f = _cube_mesh()
    extra = np.array(
        [[9, 9, 9], [5, 0, 0], [6, 0, 0], [5, 1, 0], [6, 1, 0]], dtype=np.float32
    )
    strip = np.array([[9, 10, 11], [10, 12, 11]], dtype=np.uint32)
    return np.concatenate([v, extra]), np.concatenate([f, strip])


def test_remove_spikes_cascades_until_stable():
    v, f = _cube_with_spikes()
    rv, rf, removed = hm.remove_spikes(v, f)
    assert removed == 5  # counted in vertices: isolated one, two tips, then two starved
    assert len(rv) == 8 and len(rf) == 12


def test_remove_spikes_stops_at_max_iterations():
    v, f = _cube_with_spikes()
    rv, rf, removed = hm.remove_spikes(v, f, max_iterations=1)
    assert removed == 3  # the strip's middle vertices only become spikes in round 2
    assert len(rv) == 10 and len(rf) == 12


def test_remove_vertices_and_fill_patches_the_hole_it_creates():
    v, f = _grid_mesh(n=16, noise=0.0)
    interior = 5 * 16 + 5  # valence 6: six faces go, a four-triangle patch comes back
    rv, rf, filled = hm.remove_vertices_and_fill(v, f, np.array([interior]))
    assert filled == 1
    assert len(rv) == len(v) - 1  # no refinement, so the vertex count only shrinks
    assert len(rf) == len(f) - 2
    assert _euler_characteristic(rv, rf) == 1  # still one disk: the hole was closed


def test_remove_vertices_and_fill_leaves_a_boundary_region_open():
    v, f = _grid_mesh(n=16, noise=0.0)
    rv, rf, filled = hm.remove_vertices_and_fill(v, f, np.array([5], dtype=np.uint32))
    assert filled == 0
    assert len(rv) == len(v) - 1 and len(rf) < len(f)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_remove_vertices_and_fill_accepts_integer_dtypes(dtype):
    v, f = _grid_mesh(n=8, noise=0.0)
    _, _, filled = hm.remove_vertices_and_fill(v, f, np.array([3 * 8 + 3], dtype=dtype))
    assert filled == 1


def test_remove_vertices_and_fill_rejects_bad_indices():
    v, f = _grid_mesh(n=8, noise=0.0)
    with pytest.raises(ValueError, match="flatnonzero"):  # a mask read as indices 0 and 1
        hm.remove_vertices_and_fill(v, f, np.zeros(len(v), dtype=bool))
    with pytest.raises(ValueError):  # truncating floats
        hm.remove_vertices_and_fill(v, f, np.array([3.0]))
    with pytest.raises(ValueError):  # wrong rank
        hm.remove_vertices_and_fill(v, f, np.array([[3]]))
    for bad in (len(v), -1):
        with pytest.raises(ValueError, match="out of range"):
            hm.remove_vertices_and_fill(v, f, np.array([bad]))


def test_remove_vertices_and_fill_rejects_input_requiring_repair():
    v, f = _cube_mesh()
    duplicate_face = np.concatenate([f, f[:1]])
    with pytest.raises(ValueError, match="requires topology repair"):
        hm.remove_vertices_and_fill(v, duplicate_face, np.array([0]))


def test_remesh_coarsens_toward_target_edge_length():
    v, f = _grid_mesh(noise=0.0)  # grid spacing 1/63
    rv, rf = hm.remesh(v, f, 4.0 / 63.0, 3)
    assert 0 < len(rf) < 0.5 * len(f)  # ~4x longer edges => far fewer faces
    assert _euler_characteristic(rv, rf) == 1  # still one disk-topology patch


def test_remesh_rejects_nonpositive_edge_length():
    v, f = _cube_mesh()
    for edge_length in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            hm.remesh(v, f, edge_length)


def _mean_edge_len(v, f, left):
    """Mean length of the edges whose midpoint falls in the requested half of x."""
    tri = v[f]
    a = tri[:, [0, 1, 2]].reshape(-1, 3)
    b = tri[:, [1, 2, 0]].reshape(-1, 3)
    keep = (0.5 * (a[:, 0] + b[:, 0]) < 0.5) == left
    return float(np.linalg.norm(a[keep] - b[keep], axis=1).mean())


def test_remesh_vertex_sizing_grades_the_result():
    v, f = _grid_mesh(noise=0.0)  # flat, so curvature would leave it uniform
    base = 4.0 / 63.0
    sizing = np.where(v[:, 0] < 0.5, 0.5 * base, 2.0 * base).astype(np.float32)
    gv, gf = hm.remesh(v, f, base, 6, vertex_sizing=sizing)
    uv, uf = hm.remesh(v, f, base, 6)
    # the field asked for a 4x edge ratio across the midline; the uniform run must not
    left, right = _mean_edge_len(gv, gf, True), _mean_edge_len(gv, gf, False)
    assert right > 1.5 * left
    u_left, u_right = _mean_edge_len(uv, uf, True), _mean_edge_len(uv, uf, False)
    assert abs(u_right - u_left) < 0.35 * u_left
    assert len(gf) > len(uf)  # the fine half dominates the face count
    assert sizing.dtype == np.float32  # read-only: the input is never mutated


def test_remesh_vertex_sizing_returns_a_pair():
    v, f = _cube_mesh()
    sizing = np.full(len(v), 0.5, dtype=np.float32)
    assert len(hm.remesh(v, f, 0.5, 3, vertex_sizing=sizing)) == 2


def test_remesh_rejects_bad_vertex_sizing():
    v, f = _grid_mesh(noise=0.0, n=8)
    base = np.full(len(v), 0.25, dtype=np.float32)
    with pytest.raises(ValueError):  # wrong length
        hm.remesh(v, f, 0.25, 3, vertex_sizing=base[:-1].copy())
    with pytest.raises(ValueError):  # wrong rank
        hm.remesh(v, f, 0.25, 3, vertex_sizing=base.reshape(-1, 1))
    for bad in (0.0, -1.0, np.inf, np.nan):
        field = base.copy()
        field[len(field) // 2] = bad
        with pytest.raises(ValueError):  # non-positive or non-finite target
            hm.remesh(v, f, 0.25, 3, vertex_sizing=field)


def test_remesh_vertex_sizing_rejects_input_requiring_repair():
    v, f = _cube_mesh()
    duplicate_face = np.concatenate([f, f[:1]])
    with pytest.raises(ValueError, match="requires topology repair"):
        hm.remesh(v, duplicate_face, 0.5, 3, vertex_sizing=np.full(len(v), 0.5, dtype=np.float32))


def _uv_sphere(rings=24, sectors=48):
    """Closed UV sphere: curvature is uniform, so an adaptive field is fine everywhere."""
    phi = np.linspace(0, np.pi, rings)
    theta = np.linspace(0, 2 * np.pi, sectors, endpoint=False)
    p, t = np.meshgrid(phi, theta, indexing="ij")
    v = np.stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)], -1)
    v = v.reshape(-1, 3).astype(np.float32)
    f = []
    for r in range(rings - 1):
        for c in range(sectors):
            a, b = r * sectors + c, r * sectors + (c + 1) % sectors
            f.append((a, b, a + sectors))
            f.append((b, b + sectors, a + sectors))
    return v, np.asarray(f, dtype=np.uint32)


def test_remesh_approx_error_controls_density():
    v, f = _uv_sphere()
    loose = len(hm.remesh(v, f, 0.25, 5, adapt=True, approx_error=1e-2)[1])
    tight = len(hm.remesh(v, f, 0.25, 5, adapt=True, approx_error=1e-3)[1])
    # a tighter deviation tolerance buys fidelity with triangles
    assert tight > 2 * loose


def test_remesh_adaptive_mult_clamps_the_field():
    v, f = _uv_sphere()
    uniform = len(hm.remesh(v, f, 0.25, 5)[1])
    kw = dict(adapt=True, approx_error=1e-5)  # tight enough to saturate the lower clamp
    floored = len(hm.remesh(v, f, 0.25, 5, min_adaptive_mult=1.0, **kw)[1])
    half = len(hm.remesh(v, f, 0.25, 5, min_adaptive_mult=0.5, **kw)[1])
    quarter = len(hm.remesh(v, f, 0.25, 5, min_adaptive_mult=0.25, **kw)[1])
    # the clamp is what makes adapt usable: the struct defaults it to 1, which pins the
    # field at the base length, so a binding that set adapt without it would be a no-op
    assert floored == uniform
    assert quarter > half > floored


def test_remesh_adapt_intersects_vertex_sizing():
    v, f = _uv_sphere()
    kw = dict(adapt=True, approx_error=0.0)
    curvature_only = len(hm.remesh(v, f, 0.25, 5, **kw)[1])
    coarse = np.full(len(v), 4.0 * 0.25, dtype=np.float32)
    fine = np.full(len(v), 0.5 * 0.25, dtype=np.float32)
    with_coarse = len(hm.remesh(v, f, 0.25, 5, vertex_sizing=coarse, **kw)[1])
    with_fine = len(hm.remesh(v, f, 0.25, 5, vertex_sizing=fine, **kw)[1])
    # the fields intersect: a coarser caller field is not the binding constraint and
    # must leave the curvature result alone, a finer one must take over. Both bounds
    # are needed -- a field that REPLACED the curvature one would collapse the coarse
    # case to a small fraction of these faces, which an upper bound alone would pass.
    assert curvature_only * 3 // 4 < with_coarse < curvature_only * 4 // 3
    assert with_fine > curvature_only * 3 // 2


def test_remesh_approx_error_merges_crowded_creases():
    # a rough sheet: creases everywhere, each locking its neighbours. Without adapt the
    # tolerance decides whether they may merge, so a loose one coarsens what a tight one pins
    n = 32
    ij = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"), -1).reshape(-1, 2)
    z = np.random.default_rng(7).uniform(-0.2, 0.2, len(ij))
    v = np.column_stack([ij, z]).astype(np.float32)
    a = (ij[:, 0] < n) & (ij[:, 1] < n)
    i0 = np.flatnonzero(a)
    f = np.concatenate([np.column_stack([i0, i0 + n + 1, i0 + n + 2]), np.column_stack([i0, i0 + n + 2, i0 + 1])]).astype(np.uint32)
    tight = len(hm.remesh(v, f, 2.0, 5, approx_error=1e-6)[0])
    loose = len(hm.remesh(v, f, 2.0, 5, approx_error=2.0)[0])
    assert loose < tight


def test_remesh_rejects_bad_adaptive_params():
    v, f = _cube_mesh()
    for adapt in (False, True):  # negative or non-finite tolerance, in either mode
        with pytest.raises(ValueError):
            hm.remesh(v, f, 0.5, 3, adapt=adapt, approx_error=-1.0)
        with pytest.raises(ValueError):
            hm.remesh(v, f, 0.5, 3, adapt=adapt, approx_error=float("nan"))
    with pytest.raises(ValueError):  # non-positive lower clamp
        hm.remesh(v, f, 0.5, 3, adapt=True, min_adaptive_mult=0.0)
    with pytest.raises(ValueError):  # inverted range
        hm.remesh(v, f, 0.5, 3, adapt=True, min_adaptive_mult=4.0, max_adaptive_mult=0.25)


# --- long-edge face filters -----------------------------------------------------------


def _two_sheets():
    """A fine grid (edge ~1/63) and, beside it, a coarse grid (edge ~1/7) as a second
    component: the same surface sampled at two densities. Returns (v, f, n_coarse)."""
    fv, ff = _grid_mesh(n=64, noise=0.0)
    cv, cf = _grid_mesh(n=8, noise=0.0)
    cv = cv + np.array([2.0, 0.0, 0.0], dtype=np.float32)
    v = np.concatenate([fv, cv])
    f = np.concatenate([ff, cf + np.uint32(len(fv))]).astype(np.uint32)
    return v, f, len(cf)


def test_remove_long_edge_faces_uses_one_global_threshold():
    """percentile95 of every edge is a fine-grid edge, so the coarse sheet goes whole."""
    v, f, n_coarse = _two_sheets()
    rv, rf, removed = hm.remove_long_edge_faces(v, f, 2.0)
    assert removed == n_coarse
    assert len(rf) == len(f) - n_coarse


def test_remove_long_edge_faces_local_keeps_a_uniformly_coarse_sheet():
    v, f, _ = _two_sheets()
    rv, rf, removed = hm.remove_long_edge_faces_local(v, f, 2.0)
    assert removed == 0
    assert len(rf) == len(f)


def test_remove_long_edge_faces_local_drops_a_strip_spanning_two_dense_sheets():
    """Two triangles bridging the fine grid's right boundary edge (63, 127) to the
    coarse grid's left boundary edge, oriented to match both sheets: every vertex
    of the strip sits in a dense ring, so its ~1.0 edges are many times the local
    scale on either side."""
    v, f, _ = _two_sheets()
    a, b = 63, 127  # fine grid, x = 1: (1, 0) and (1, 1/63)
    c, d = 64 * 64 + 0, 64 * 64 + 8  # coarse grid, x = 2: (2, 0) and (2, 1/7)
    strip = np.array([[b, a, d], [d, a, c]], dtype=np.uint32)
    rv, rf, removed = hm.remove_long_edge_faces_local(v, np.concatenate([f, strip]), 2.0)
    assert removed == 2
    assert len(rf) == len(f)


def test_remove_long_edge_faces_capped_drops_a_lid_over_a_floor():
    """A two-triangle lid 0.5 above a fine floor has surface behind it along its
    normal within the probe cone; the floor's own faces are not long-edged and stay."""
    fv, ff = _grid_mesh(n=32, noise=0.0)
    lid_v = np.array(
        [[0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5], [0, 1, 0.5]], dtype=np.float32
    )
    lid_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32) + np.uint32(len(fv))
    v = np.concatenate([fv, lid_v])
    f = np.concatenate([ff, lid_f])
    rv, rf, removed = hm.remove_long_edge_faces_capped(v, f)
    assert removed == 2
    assert len(rf) == len(ff)


def test_remove_long_edge_faces_capped_keeps_a_coarse_sheet_with_nothing_behind_it():
    v, f, _ = _two_sheets()
    rv, rf, removed = hm.remove_long_edge_faces_capped(v, f)
    assert removed == 0
    assert len(rf) == len(f)


def test_long_edge_filters_are_noops_at_factor_zero():
    v, f, _ = _two_sheets()
    for rv, rf, removed in (
        hm.remove_long_edge_faces(v, f, 0.0),
        hm.remove_long_edge_faces_local(v, f, 0.0),
        hm.remove_long_edge_faces_capped(v, f, factor=0.0),
    ):
        assert removed == 0
        assert len(rf) == len(f)


@pytest.mark.parametrize(
    "bad",
    [
        {"cone": 1.0},  # the face's own plane sits at exactly one probe distance
        {"cone": 1.5},
        {"cone": np.nan},
        {"factor": np.nan},
        {"factor": np.inf},
        {"reach": np.nan},
        {"reach": np.inf},
    ],
)
def test_remove_long_edge_faces_capped_refuses_unusable_parameters(bad):
    v, f, _ = _two_sheets()
    with pytest.raises(ValueError):
        hm.remove_long_edge_faces_capped(v, f, **bad)


def test_subdivide_faces_splits_selected_faces_conforming():
    v, f = _grid_mesh(n=8, noise=0.0)
    selected = np.zeros(len(f), bool)
    selected[::3] = True
    v2, f2, added = hm.subdivide_faces(v, f, selected)
    assert added > 0 and len(v2) == len(v) + added
    assert len(f2) >= len(f) + 3 * selected.sum()
    # conforming: every interior edge is shared by exactly two faces
    edges = np.sort(np.concatenate([f2[:, [0, 1]], f2[:, [1, 2]], f2[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert counts.max() <= 2
    with pytest.raises(ValueError):
        hm.subdivide_faces(v, f, selected[:-1])
    with pytest.raises(ValueError):  # a number is not a selection
        hm.subdivide_faces(v, f, selected.astype(np.int32))


def test_sample_points_follows_area_and_seed():
    v, f = _grid_mesh(n=8, noise=0.0)  # the unit square
    a = hm.sample_points(v, f, 1000.0, seed=3)
    b = hm.sample_points(v, f, 1000.0, seed=3)
    assert a.shape[1] == 3 and abs(len(a) - 1000) <= len(f)
    assert np.array_equal(a, b)
    assert (a[:, :2] >= 0).all() and (a[:, :2] <= 1).all()
    with pytest.raises(ValueError):
        hm.sample_points(v, f, -1.0)


def test_is_watertight_and_compute_volume():
    v, f = _cube_mesh()
    assert hm.is_watertight(v, f)
    assert not hm.is_watertight(v, f[:-1])
    assert hm.compute_volume(v, f) == pytest.approx(1.0, abs=1e-12)
    # far from the origin: the box-center reference keeps it exact
    assert hm.compute_volume(v + np.float32(4e6), f) == pytest.approx(1.0, abs=1e-9)
    # against a plane, normalized here: z = 0.25 with a scaled normal
    above, below = hm.compute_volume(v, f, plane=np.array([0, 0, 2, -0.5]))
    assert above == pytest.approx(0.75, abs=1e-12) and below == pytest.approx(0.25, abs=1e-12)
    with pytest.raises(ValueError):
        hm.compute_volume(v, f, plane=np.array([0, 0, 0, 1.0]))
    with pytest.raises(ValueError):
        hm.compute_volume(v, f, plane=np.array([0, 0, 1.0]))


def test_sub_mesh_keeps_first_reference_order():
    v, f = _grid_mesh(n=8)
    sv, sf, vmap = hm.sub_mesh(v, f, np.array([5, 2]))
    assert sf.shape == (2, 3) and sf.dtype == np.uint32
    expected = []
    for idx in (5, 2):
        for vi in f[idx]:
            if vi not in expected:
                expected.append(vi)
    np.testing.assert_array_equal(vmap, expected)
    np.testing.assert_array_equal(sv, v[vmap])
    np.testing.assert_array_equal(vmap[sf], f[[5, 2]])
    with pytest.raises(ValueError):
        hm.sub_mesh(v, f, np.array([len(f)]))


def test_nonfinite_and_large_uint_validation():
    v, f = _grid_mesh(n=4)
    with pytest.raises(ValueError):
        hm.remove_long_edge_faces(v, f, float("nan"))
    with pytest.raises(ValueError):
        hm.remove_long_edge_faces_local(v, f, float("inf"))
    with pytest.raises(ValueError):
        hm.remove_long_edge_faces_capped(v, f, reach=float("nan"))
    with pytest.raises(ValueError):
        hm.remove_spurious_components(v, f, float("nan"))
    with pytest.raises(ValueError):
        hm.sample_points(v, f, float("inf"))
    with pytest.raises(ValueError):
        hm.remesh(v, f, 0.25, adapt=True, max_adaptive_mult=float("inf"))
    with pytest.raises(ValueError):
        hm.unwrap("in.ply", "out.ply", resolution=1024, padding=2**31)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_factor_and_density_ops_refuse_nonfinite(bad):
    v, f = _grid_mesh(n=4)
    for call in (
        lambda: hm.remove_spurious_components(v, f, bad),
        lambda: hm.remove_long_edge_faces(v, f, bad),
        lambda: hm.remove_long_edge_faces_local(v, f, bad),
        lambda: hm.sample_points(v, f, bad),
        lambda: hm.remesh(v, f, 0.25, adapt=True, min_adaptive_mult=bad, max_adaptive_mult=float("inf")),
        lambda: hm.remesh(v, f, 0.25, adapt=True, max_adaptive_mult=bad),
    ):
        with pytest.raises(ValueError):
            call()


def test_subdivide_faces_names_faces_when_input_needs_repair():
    v, f = _grid_mesh(n=4)
    f = np.concatenate([f, f[:1]])  # a duplicated face makes the half-edge build fail
    with pytest.raises(ValueError, match="faces"):
        hm.subdivide_faces(v, f, np.ones(len(f), bool))
