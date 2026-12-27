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
        (dict(max_step=-1.0), "max_step"),
        (dict(max_step=1.0, bound="distance"), "max_step limits a collapse under bound='quadric'"),
        (dict(whole_faces=True), "whole_faces holds the inside of each new face"),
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


def _welded_pieces(v, f, piece_bound):
    """The two halves of the grid at x = 0.5, each decimated with the cut locked, welded along it again.

    Returns the strip (here the whole mesh), what the pieces spent at its vertices, and its outline away from the cut.
    """
    cut = v[:, 0] == np.float32(0.5)
    side = v[f][..., 0].mean(axis=1) < 0.5
    pieces = [hm.simplify(v, faces, vertex_max_error=np.full(len(v), piece_bound, np.float32), lock_boundary_mask=cut,
                          bound="distance", return_info=True) for faces in (f[side], f[~side])]
    # its vertices are in both pieces, where they were
    (av, af, ainfo), (bv, bf, binfo) = pieces
    a_cut = {tuple(p): i for i, p in enumerate(av) if p[0] == np.float32(0.5)}
    index = np.empty(len(bv), np.int64)
    extra = []
    for i, p in enumerate(bv):
        index[i] = a_cut[tuple(p)] if tuple(p) in a_cut else len(av) + len(extra)
        if tuple(p) not in a_cut:
            extra.append(i)
    assert len(a_cut) == cut.sum() and len(extra) == len(bv) - cut.sum()
    sv = np.concatenate([av, bv[extra]])
    sf = np.concatenate([af, index[bf].astype(np.uint32)])
    spent = np.concatenate([ainfo["vertex_error"], binfo["vertex_error"][extra]])
    held = np.zeros(len(sv), bool)
    held[np.unique(_open_edges(sf))] = True
    held[sv[:, 0] == np.float32(0.5)] = False
    return sv, sf, spent, held


def test_finish_seam_decimates_the_cut_within_the_bound_of_both_passes():
    v, f = _wavy_grid(49, seed=7)
    full = 4e-6
    # half the distance for the pieces' own pass
    sv, sf, spent, held = _welded_pieces(v, f, full / 4)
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


def test_finish_seam_against_the_pieces_input_has_the_whole_bound():
    v, f = _wavy_grid(49, seed=7)
    full = 1e-6
    bound = np.full(len(v), full, np.float32)
    # the pieces spend the whole bound: by subtraction nothing is left for the cut
    sv, sf, spent, held = _welded_pieces(v, f, full)
    strip_bound = np.full(len(sv), full, np.float32)
    on_cut = lambda vertices: (vertices[:, 0] == np.float32(0.5)).sum()
    subtracted = hm.finish_seam(sv, sf, strip_bound, vertex_error=spent, held=held, bound="distance")
    assert on_cut(subtracted[0]) > 49 // 2
    ov, of, info = hm.finish_seam(sv, sf, strip_bound, held=held, bound="distance", reference_vertices=v, reference_faces=f,
                                  reference_max_error=bound, return_info=True)
    assert len(of) < len(subtracted[1])
    assert on_cut(ov) < 49 // 2
    assert np.isin(np.nonzero(held)[0], info["vertex_map"]).all()
    limit = np.sqrt(full) * 1.001
    assert _distance_to_vertices_of(v, ov, of).max() <= limit
    assert _distance_to_vertices_of(ov, v, f).max() <= limit
    assert (info["vertex_error"] <= full * 1.001).all() and 0 < info["max_error"] <= 1
    # the same through the other two calls, which close no hole here
    piece = hm.decimate_piece(sv, sf, strip_bound, locked=held, bound="distance", close_holes=False, reference_vertices=v,
                              reference_faces=f, reference_max_error=bound)
    plain = hm.simplify(sv, sf, vertex_max_error=strip_bound, locked=held, bound="distance", reference_vertices=v,
                        reference_faces=f, reference_max_error=bound)
    for other in (piece, plain):
        assert np.array_equal(other[0], ov) and np.array_equal(other[1], of)
    # the two pieces' inputs side by side, not welded along the cut, are a reference too
    side = v[f][..., 0].mean(axis=1) < 0.5
    halves = hm.finish_seam(sv, sf, strip_bound, held=held, bound="distance", reference_vertices=np.concatenate([v, v]),
                            reference_faces=np.concatenate([f[side], f[~side] + len(v)]),
                            reference_max_error=np.concatenate([bound, bound]))
    assert on_cut(halves[0]) < 49 // 2
    assert _distance_to_vertices_of(v, halves[0], halves[1]).max() <= limit
    assert _distance_to_vertices_of(halves[0], v, f).max() <= limit
    # the reference is read as it comes: float64 and int64 are converted for the call
    wide = hm.finish_seam(sv, sf, strip_bound, held=held, bound="distance", reference_vertices=v.astype(np.float64),
                          reference_faces=f.astype(np.int64), reference_max_error=bound.astype(np.float64))
    assert np.array_equal(wide[0], ov) and np.array_equal(wide[1], of)


@pytest.mark.parametrize("call", [hm.simplify, hm.decimate_piece, hm.finish_seam])
def test_a_reference_that_does_not_fit_is_rejected(call):
    v, f = _wavy_grid(17, seed=3)
    bound = np.full(len(v), 4e-6, np.float32)
    reference = dict(reference_vertices=v, reference_faces=f, reference_max_error=bound)
    run = lambda **kwargs: call(v, f, vertex_max_error=bound, **kwargs)
    for missing in reference:
        with pytest.raises(ValueError, match="all three or none"):
            run(bound="distance", **{name: value for name, value in reference.items() if name != missing})
    with pytest.raises(ValueError, match="bound='distance'"):
        run(**reference)
    with pytest.raises(ValueError, match="a reference or vertex_error, not both"):
        run(bound="distance", vertex_error=np.zeros(len(v), np.float32), **reference)
    with pytest.raises(ValueError, match="reference_vertices must have shape"):
        run(bound="distance", **{**reference, "reference_vertices": v[:, :2]})
    with pytest.raises(ValueError, match="reference_vertices must have shape"):
        run(bound="distance", **{**reference, "reference_faces": f[:0]})
    with pytest.raises(ValueError, match="reference_max_error must have shape"):
        run(bound="distance", **{**reference, "reference_max_error": bound[:-1]})
    outside = f.copy()
    outside[-1, 1] = len(v)
    with pytest.raises(ValueError, match="reference face index"):
        run(bound="distance", **{**reference, "reference_faces": outside})
    if call is hm.simplify:
        with pytest.raises(ValueError, match="bound='distance'"):
            hm.simplify(v, f, 0.5, **reference)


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


def test_piece_calls_pass_max_step_on_to_the_decimation():
    v, f = _wavy_grid(48)
    bound = np.full(len(v), 1e-5, np.float32)
    sv, sf = hm.simplify(v, f, vertex_max_error=bound, max_step=1.0)[:2]
    pv, pf = hm.decimate_piece(v, f, bound, max_step=1.0, close_holes=False)[:2]
    assert np.array_equal(pv, sv) and np.array_equal(pf, sf)
    assert len(pf) > len(hm.decimate_piece(v, f, bound, close_holes=False)[1])
    assert np.array_equal(hm.finish_seam(v, f, bound, max_step=1.0, max_hole_edges=0)[1], pf)


def test_piece_calls_pass_whole_faces_on_to_the_decimation():
    v, f = _wavy_grid(48)
    bound = np.full(len(v), 1e-5, np.float32)
    sv, sf, simplified = hm.simplify(v, f, vertex_max_error=bound, bound="distance", whole_faces=True, return_info=True)
    plain = hm.simplify(v, f, vertex_max_error=bound, bound="distance", return_info=True)[2]
    # (the option shows in the faces kept or in the error the vertices carry)
    spent, without = simplified["vertex_error"], plain["vertex_error"]
    assert len(spent) != len(without) or not np.array_equal(spent, without)
    for call in (lambda **more: hm.decimate_piece(v, f, bound, bound="distance", close_holes=False, return_info=True, **more),
                 lambda **more: hm.finish_seam(v, f, bound, bound="distance", max_hole_edges=0, return_info=True, **more)):
        pv, pf, info = call(whole_faces=True)
        assert np.array_equal(pv, sv) and np.array_equal(pf, sf)
        assert np.array_equal(info["vertex_error"], spent)
    with pytest.raises(ValueError, match="whole_faces holds the inside of each new face"):
        hm.finish_seam(v, f, bound, whole_faces=True)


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
