"""decimate_piece (the four stages of a tile in one call) and finish_seam."""

import numpy as np
import pytest

import halfmesh as hm


def _wavy_grid(n=64, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    z = 0.02 * np.sin(9 * xs) * np.cos(7 * ys) + rng.normal(0.0, 2e-4, size=xs.shape)
    v = np.stack([xs, ys, z], axis=-1).reshape(-1, 3).astype(np.float32)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]).astype(np.uint32)
    return v, f


def _piece_with_defects(n=61, seed=0):
    """A wavy sheet with a hole in the middle and a loose pair of faces above it."""
    v, f = _wavy_grid(n, seed)
    centroid = v[f].mean(axis=1)
    f = f[np.hypot(centroid[:, 0] - 0.5, centroid[:, 1] - 0.5) >= 2.5 / n]
    base = len(v)
    loose = np.array([[0.2, 0.2, 0.3], [0.21, 0.2, 0.3], [0.2, 0.21, 0.3], [0.21, 0.21, 0.3]], np.float32)
    v = np.concatenate([v, loose])
    f = np.concatenate([f, np.array([[base, base + 1, base + 2], [base + 1, base + 3, base + 2]], np.uint32)])
    return v, f


def _open_edges(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    unique, count = np.unique(e, axis=0, return_counts=True)
    return unique[count == 1]


def test_decimate_piece_equals_the_four_calls():
    v, f = _piece_with_defects()
    bound = np.full(len(v), 4e-6, np.float32)
    pv, pf, pb = hm.decimate_piece(v, f, bound, max_hole_edges=40, fill="triangulate", min_component_faces=8)
    rv, rf = hm.repair(v, f)
    cv, cf, closed = hm.close_holes(rv, rf, 40, fill="triangulate")
    kv, kf, removed = hm.remove_small_components(cv, cf, 8)
    sv, sf, sb = hm.simplify(kv, kf, vertex_max_error=np.full(len(kv), 4e-6, np.float32))
    assert (closed, removed) == (1, 1)
    assert len(pf) < len(f) // 2
    assert np.array_equal(pv, sv) and np.array_equal(pf, sf) and np.array_equal(pb, sb)
    assert pv.dtype == np.float32 and pf.dtype == np.uint32 and pb.dtype == np.float32


def test_decimate_piece_arguments_follow_their_vertices():
    v, f = _piece_with_defects()
    n = len(v)
    bound = np.full(n, 4e-6, np.float32)
    locked = v[:, 0] == np.float32(0.25)  # a line of the sheet, clear of the hole
    assert locked.sum() == 61
    keep = np.zeros(n, bool)
    keep[-1] = True  # a vertex of the loose pair
    ov, of, info = hm.decimate_piece(v, f, bound, locked=locked, keep=keep, max_hole_edges=40, min_component_faces=8, return_info=True)
    assert set(info) == {"vertex_map", "face_map", "vertex_max_error", "vertex_error", "max_error", "holes_closed", "components_removed"}
    assert (info["holes_closed"], info["components_removed"]) == (1, 0)
    assert (ov[:, 2] > 0.2).sum() == 4  # the loose pair, kept by its mask
    vmap, fmap = info["vertex_map"], info["face_map"]
    assert vmap.dtype == np.int64 and vmap.shape == (len(ov),) and fmap.shape == (len(of),)
    assert np.array_equal(ov[vmap >= 0], v[vmap[vmap >= 0]])
    assert np.isin(np.nonzero(locked)[0], vmap).all()  # every locked vertex is in the output, where it was
    assert fmap.max() < len(f)
    assert info["vertex_max_error"].shape == (len(ov),) and info["vertex_error"].shape == (len(ov),)
    assert (info["vertex_max_error"] == np.float32(4e-6)).all()  # a fill vertex took the bound of its rim

    # a rim vertex in exclude holds the hole open; without keep the loose pair goes
    rim = _open_edges(f)
    rim = rim[np.hypot(v[rim[:, 0], 0] - 0.5, v[rim[:, 0], 1] - 0.5) < 0.1]
    exclude = np.zeros(n, bool)
    exclude[rim[0]] = True
    ov, of, info = hm.decimate_piece(v, f, bound, exclude=exclude, max_hole_edges=40, min_component_faces=8, return_info=True)
    assert (info["holes_closed"], info["components_removed"]) == (0, 1)
    assert (ov[:, 2] < 0.2).all()
    # stages switched off
    ov, of, info = hm.decimate_piece(v, f, bound, close_holes=False, return_info=True)
    assert (info["holes_closed"], info["components_removed"]) == (0, 0)
    assert hm.decimate_piece(v, f, bound, max_hole_edges=0, return_info=True)[2]["holes_closed"] == 0


def test_decimate_piece_distance_bound_and_locked_everything():
    v, f = _piece_with_defects(41)
    bound = np.full(len(v), 4e-6, np.float32)
    ov, of, info = hm.decimate_piece(v, f, bound, bound="distance", max_hole_edges=40, return_info=True)
    assert len(of) < len(f) and 0 < info["max_error"] <= 1
    assert (info["vertex_error"] <= 4e-6 * 1.001).all()
    # every vertex locked: only the fill and the cleanup change the mesh
    ov, of, info = hm.decimate_piece(v, f, np.zeros(len(v), np.float32), max_hole_edges=40, min_component_faces=8, return_info=True)
    fill = info["face_map"] < 0
    assert fill.sum() >= 3 and len(of) == len(f) - 2 + fill.sum()
    assert (np.hypot(ov[of[fill]][..., 0] - 0.5, ov[of[fill]][..., 1] - 0.5) < 0.1).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(bound="hausdorff"), "bound must be"),
        (dict(vertex_error=np.zeros(3, np.float32)), "vertex_error must have shape"),
        (dict(locked=np.zeros(3, bool)), "locked must be a boolean array"),
        (dict(exclude=np.zeros(3, bool)), "exclude must be a boolean array"),
        (dict(only=np.ones(3, np.int32)), "only must be a boolean array"),
        (dict(keep=np.zeros(3, bool)), "keep must be a boolean array"),
        (dict(fill="smooth"), "fill must be"),
        (dict(max_perimeter=-1.0), "max_perimeter"),
        (dict(min_component_area=0.0), "min_component_area"),
        (dict(min_angle=70.0), "min_angle"),
        (dict(regularize=-1.0), "regularize"),
    ],
)
def test_decimate_piece_rejects_bad_arguments(kwargs, match):
    v, f = _piece_with_defects(21)
    with pytest.raises(ValueError, match=match):
        hm.decimate_piece(v, f, np.full(len(v), 4e-6, np.float32), **kwargs)
    with pytest.raises(ValueError, match="vertex_max_error must have shape"):
        hm.decimate_piece(v, f, np.full(len(v) - 1, 4e-6, np.float32))


def _distance_to_vertices_of(points, v, f, chunk=128):
    """Distance of each point to the surface (v, f), by the triangles' planes and edges."""
    a, b, c = (v[f[:, k]].astype(np.float64) for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    out = np.empty(len(points))
    for s in range(0, len(points), chunk):
        p = points[s : s + chunk, None, :].astype(np.float64)
        off = ((p - a) * n).sum(-1)
        q = p - off[..., None] * n
        inside = np.ones(off.shape, bool)
        best = np.full(off.shape, np.inf)
        for u, w in ((a, b), (b, c), (c, a)):
            inside &= (np.cross(w - u, q - u) * n).sum(-1) >= 0
            t = np.clip(((p - u) * (w - u)).sum(-1) / np.maximum(((w - u) ** 2).sum(-1), 1e-30), 0, 1)
            best = np.minimum(best, np.linalg.norm(p - (u + t[..., None] * (w - u)), axis=-1))
        out[s : s + chunk] = np.where(inside, np.abs(off), best).min(1)
    return out


def test_finish_seam_decimates_the_cut_within_the_bound_of_both_passes():
    v, f = _wavy_grid(49, seed=7)
    full = 4e-6
    cut = v[:, 0] == np.float32(0.5)
    assert cut.sum() == 49
    side = v[f][..., 0].mean(axis=1) < 0.5
    pieces = []
    for faces in (f[side], f[~side]):
        # half the distance for the pieces' own pass, the cut locked
        pieces.append(hm.simplify(v, faces, vertex_max_error=np.full(len(v), full / 4, np.float32), lock_boundary_mask=cut,
                                  bound="distance", return_info=True))
    # weld along the cut: its vertices are in both pieces, where they were
    (av, af, ainfo), (bv, bf, binfo) = pieces
    a_cut = {tuple(p): i for i, p in enumerate(av) if p[0] == np.float32(0.5)}
    index = np.empty(len(bv), np.int64)
    extra = []
    for i, p in enumerate(bv):
        index[i] = a_cut[tuple(p)] if tuple(p) in a_cut else len(av) + len(extra)
        if tuple(p) not in a_cut:
            extra.append(i)
    assert len(a_cut) == 49 and len(extra) == len(bv) - 49
    sv = np.concatenate([av, bv[extra]])
    sf = np.concatenate([af, index[bf].astype(np.uint32)])
    spent = np.concatenate([ainfo["vertex_error"], binfo["vertex_error"][extra]])
    # the strip here is the whole mesh; its outline away from the cut is held
    rim = np.unique(_open_edges(sf))
    held = np.zeros(len(sv), bool)
    held[rim] = True
    held[sv[:, 0] == np.float32(0.5)] = False
    ov, of, info = hm.finish_seam(sv, sf, np.full(len(sv), full, np.float32), vertex_error=spent, held=held,
                                  bound="distance", return_info=True)
    assert len(of) < len(sf)
    assert (ov[:, 0] == np.float32(0.5)).sum() < 49 // 2  # the cut was decimated
    assert np.isin(np.nonzero(held)[0], info["vertex_map"]).all()  # the held vertices are all there
    assert np.array_equal(ov[info["vertex_map"] >= 0], sv[info["vertex_map"][info["vertex_map"] >= 0]])
    assert len(_open_edges(of)) <= len(_open_edges(sf))  # nothing opened along the cut
    limit = np.sqrt(full) * 1.001
    assert _distance_to_vertices_of(v, ov, of).max() <= limit  # against the mesh the pieces were cut from
    assert _distance_to_vertices_of(ov, v, f).max() <= limit
    assert (info["vertex_error"] <= full * 1.001).all() and info["max_error"] <= 1
    # with the spent error forgotten the strip is decimated further, past the bound of the two passes
    fv, ff, _ = hm.finish_seam(sv, sf, np.full(len(sv), full, np.float32), held=held, bound="distance")
    assert len(ff) < len(of)


def test_finish_seam_closes_only_holes_off_the_held_vertices():
    v, f = _piece_with_defects()
    n = len(v)
    bound = np.zeros(n, np.float32)  # nothing is decimated: the holes alone
    rim = _open_edges(f)
    hole = rim[np.hypot(v[rim[:, 0], 0] - 0.5, v[rim[:, 0], 1] - 0.5) < 0.1]
    free = hm.finish_seam(v, f, bound, max_hole_edges=40, return_info=True)[2]
    assert free["holes_closed"] == 1
    held = np.zeros(n, bool)
    held[hole[0, 0]] = True
    assert hm.finish_seam(v, f, bound, held=held, max_hole_edges=40, return_info=True)[2]["holes_closed"] == 0
    with pytest.raises(ValueError, match="held must be a boolean array"):
        hm.finish_seam(v, f, bound, held=np.zeros(n, np.uint8))


@pytest.mark.parametrize("call", [hm.decimate_piece, hm.finish_seam])
def test_piece_calls_reject_what_is_no_mesh_and_no_distance(call):
    v, f = _piece_with_defects(21)
    bound = np.full(len(v), 4e-6, np.float32)
    for bad in (-1e-6, float("nan"), float("inf")):
        spent = np.zeros(len(v), np.float32)
        spent[5] = bad
        with pytest.raises(ValueError, match="vertex_error must be finite"):
            call(v, f, bound, vertex_error=spent)
    for vertices in (np.float32(0.5), np.zeros(9, np.float32), np.zeros((4, 2), np.float32)):
        with pytest.raises(ValueError, match="vertices must have shape"):
            call(vertices, f, bound)


def test_decimate_piece_does_not_weld_coincident_vertices():
    # a sheet cut down the middle: the right half uses copies of the cut's vertices
    n = 41
    v, f = _wavy_grid(n)
    cut = np.arange(n) * n + n // 2
    copy = len(v) + np.arange(n)
    right = v[f].mean(axis=1)[:, 0] > v[cut[0], 0]
    remap = np.arange(len(v))
    remap[cut] = copy
    f = np.where(right[:, None], remap[f], f).astype(np.uint32)
    v = np.concatenate([v, v[cut]])
    locked = np.zeros(len(v), bool)
    locked[copy] = True  # one side of the cut only
    bound = np.full(len(v), 4e-6, np.float32)
    ov, of, info = hm.decimate_piece(v, f, bound, locked=locked, return_info=True)
    assert len(of) < len(f) // 2
    kept = info["vertex_map"]
    assert np.isin(copy, kept).all()  # the locked side is whole
    assert not np.isin(cut, kept).all()  # the other side was free to go
    # the halves still share no vertex: every face stays on its own side of the cut
    side = np.zeros(len(ov), np.int8)
    side[of[ov[of].mean(axis=1)[:, 0] > v[cut[0], 0]]] += 1
    side[of[ov[of].mean(axis=1)[:, 0] <= v[cut[0], 0]]] += 2
    assert (side != 3).all()
