"""simplify: the distance bound, the spent error of an earlier pass, the shape guards and threads."""

import numpy as np
import pytest

import halfmesh as hm


def _wavy_grid(n=64, seed=0):
    """n x n vertex grid over [0,1]^2 on a smooth wave with a little noise."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    z = 0.02 * np.sin(9 * xs) * np.cos(7 * ys) + rng.normal(0.0, 2e-4, size=xs.shape)
    v = np.stack([xs, ys, z], axis=-1).reshape(-1, 3).astype(np.float32)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]).astype(np.uint32)
    return v, f


def _point_triangle_distance(p, a, b, c):
    """Distance of the points p [P,3] to the triangles (a, b, c) [T,3]: [P,T], by projection
    onto the plane and the three edges (enough for a test on a small mesh)."""
    p = p[:, None, :].astype(np.float64)
    a, b, c = (x[None].astype(np.float64) for x in (a, b, c))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-30)
    off = ((p - a) * n).sum(-1, keepdims=True)
    q = p - off * n
    inside = np.ones(q.shape[:2], bool)
    best = np.full(q.shape[:2], np.inf)
    for u, w in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(w - u, q - u) * n).sum(-1) >= 0
        t = np.clip(((p - u) * (w - u)).sum(-1) / np.maximum(((w - u) ** 2).sum(-1), 1e-30), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - (u + t[..., None] * (w - u)), axis=-1))
    return np.where(inside, np.abs(off[..., 0]), best)


def _distance_to_surface(points, v, f):
    out = np.empty(len(points))
    for s in range(0, len(points), 256):
        out[s : s + 256] = _point_triangle_distance(points[s : s + 256], v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]).min(1)
    return out


def test_simplify_distance_bound_holds_both_ways():
    v, f = _wavy_grid(48)
    bound = np.full(len(v), 1e-5, np.float32)
    ov, of, info = hm.simplify(v, f, vertex_max_error=bound, bound="distance", return_info=True)
    assert len(of) < len(f) // 2
    limit = np.sqrt(1e-5) * 1.001
    # every input vertex is within its bound of the output, and every output vertex of the input
    assert _distance_to_surface(v, ov, of).max() <= limit
    assert _distance_to_surface(ov, v, f).max() <= limit
    assert 0 < info["max_error"] <= 1
    assert info["vertex_error"].shape == (len(ov),) and info["vertex_error"].dtype == np.float32
    assert (info["vertex_error"] <= 1e-5 * 1.001).all()
    # the quadric bound is the fast path and does not hold the distance
    qv, qf = hm.simplify(v, f, vertex_max_error=bound)[:2]
    assert len(qf) < len(of)
    assert _distance_to_surface(v, qv, qf).max() > np.sqrt(1e-5)


def test_simplify_vertex_error_carries_what_a_pass_spent():
    v, f = _wavy_grid(48, seed=1)
    full = 1e-5
    v1, f1, info1 = hm.simplify(v, f, vertex_max_error=np.full(len(v), full / 4, np.float32), bound="distance", return_info=True)
    bound1 = np.full(len(v1), full, np.float32)
    v2, f2, info2 = hm.simplify(v1, f1, vertex_max_error=bound1, vertex_error=info1["vertex_error"], bound="distance", return_info=True)
    assert len(f2) < len(f1)
    limit = np.sqrt(full) * 1.001
    assert _distance_to_surface(v, v2, f2).max() <= limit  # against the FIRST input
    assert _distance_to_surface(v2, v, f).max() <= limit
    assert (info2["vertex_error"] <= full * 1.001).all()
    # forgetting what was spent, the second pass takes the whole bound again
    f3 = hm.simplify(v1, f1, vertex_max_error=bound1, bound="distance")[1]
    assert len(f3) < len(f2)
    # the quadric bound carries its own measure the same way
    spent = np.full(len(v), 0.75 * full, np.float32)
    fresh = hm.simplify(v, f, vertex_max_error=np.full(len(v), full, np.float32))[1]
    carried = hm.simplify(v, f, vertex_max_error=np.full(len(v), full, np.float32), vertex_error=spent)[1]
    assert len(carried) > len(fresh)


def test_simplify_info_reports_spent_error_only_with_a_bound():
    v, f = _wavy_grid(24)
    info = hm.simplify(v, f, 0.5, locked=np.zeros(len(v), bool), lock_boundary=True, return_info=True)[2]
    assert "vertex_error" not in info and "max_error" not in info
    info = hm.simplify(v, f, vertex_max_error=np.full(len(v), 1e-5, np.float32), return_info=True)[2]
    assert info["vertex_error"].shape == info["vertex_max_error"].shape
    assert info["max_error"] == 0.0  # measured under the distance bound only
    # nothing to do: the spent error passed in comes back
    locked = np.zeros(len(v), np.float32)
    spent = np.linspace(0, 1e-6, len(v)).astype(np.float32)
    ov, of, info = hm.simplify(v, f, vertex_max_error=locked, vertex_error=spent, return_info=True)
    assert len(of) == len(f)
    # (a distance inside, plus the rounding of the vertex's own quadric: equal as distances)
    back = info["vertex_error"][np.argsort(info["vertex_map"])]
    assert np.abs(np.sqrt(back) - np.sqrt(spent)).max() < 1e-6


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(bound="hausdorff"), "bound must be"),
        (dict(bound="distance", bare=True), "need vertex_max_error"),
        (dict(vertex_error=np.zeros(5, np.float32), bare=True), "need vertex_max_error"),
        (dict(vertex_error=np.zeros(5, np.float32)), "vertex_error must have shape"),
        (dict(min_angle=60.0), "min_angle"),
        (dict(min_angle=-1.0), "min_angle"),
        (dict(max_normal_change=181.0), "max_normal_change"),
        (dict(regularize=-1.0), "regularize"),
        (dict(regularize=float("nan")), "regularize"),
        (dict(max_step=-1.0), "max_step"),
        (dict(max_step=float("inf")), "max_step"),
        (dict(max_step=1.0, bound="distance"), "max_step limits a collapse under bound='quadric'"),
        (dict(whole_faces=True), "whole_faces holds the inside of each new face"),
    ],
)
def test_simplify_rejects_bad_bound_arguments(kwargs, match):
    v, f = _wavy_grid(16)
    kwargs = dict(kwargs)
    if not kwargs.pop("bare", False):
        kwargs["vertex_max_error"] = np.full(len(v), 1e-5, np.float32)
    with pytest.raises(ValueError, match=match):
        hm.simplify(v, f, 0.5 if "vertex_max_error" not in kwargs else 1.0, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [dict(min_angle=10.0), dict(max_normal_change=30.0), dict(max_step=1.0), dict(regularize=0.0), dict(threads=2)],
)
def test_simplify_rejects_guard_arguments_without_a_bound_or_lock(kwargs):
    v, f = _wavy_grid(16)
    with pytest.raises(ValueError, match="apply only to a call with vertex_max_error or a lock"):
        hm.simplify(v, f, 0.5, **kwargs)
    # spelled out at their defaults they say nothing
    assert len(hm.simplify(v, f, 0.5, min_angle=5.0, max_normal_change=75.0, max_step=0.0, regularize=1e-3, threads=0)[1]) < len(f)


def test_simplify_locked_vertex_returns_the_tightest_bound_merged_onto_it():
    # a flat 9 x 9 grid: everything collapses onto the corners and the locked middle
    n = 9
    xs, ys = np.meshgrid(np.arange(n), np.arange(n))
    v = np.stack([xs, ys, np.zeros_like(xs)], axis=-1).reshape(-1, 3).astype(np.float32)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]).astype(np.uint32)
    middle = (n // 2) * n + n // 2
    bound = np.ones(len(v), np.float32)
    bound[middle] = 4.0
    bound[0] = 0.0  # locked by its own bound
    locked = np.zeros(len(v), bool)
    locked[middle] = True
    ov, of, info = hm.simplify(v, f, vertex_max_error=bound, locked=locked, return_info=True)
    assert len(of) < len(f) // 4
    out = {int(origin): k for k, origin in enumerate(info["vertex_map"])}
    assert np.array_equal(ov[out[middle]], v[middle])
    assert info["vertex_max_error"][out[middle]] == 1.0
    assert info["vertex_max_error"][out[0]] == 0.0


def _smallest_angle(v, f):
    p = v[f].astype(np.float64)
    worst = 180.0
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        worst = min(worst, np.degrees(np.arccos(np.clip(cos, -1, 1))).min())
    return worst


def test_simplify_min_angle_guard_holds_its_angle():
    v, f = _wavy_grid(64, seed=2)
    bound = np.full(len(v), 1e-5, np.float32)
    guarded = hm.simplify(v, f, vertex_max_error=bound, min_angle=20.0)[:2]
    free = hm.simplify(v, f, vertex_max_error=bound, min_angle=0.0, max_normal_change=0.0)[:2]
    assert len(guarded[1]) < len(f) // 2
    assert _smallest_angle(*guarded) >= 20.0 - 1e-3  # the grid's own angles are 45 and 90
    assert _smallest_angle(*free) < _smallest_angle(*guarded)
    assert len(free[1]) < len(guarded[1])  # the guard costs faces


def test_simplify_max_step_shortens_the_tail_of_the_quadric_bound():
    v, f = _wavy_grid(48)
    bound = np.full(len(v), 1e-5, np.float32)
    plain = hm.simplify(v, f, vertex_max_error=bound)[:2]
    limited = hm.simplify(v, f, vertex_max_error=bound, max_step=1.0)[:2]
    # no collapse moves the surface further than the tolerance: the largest errors go, for some faces
    assert len(plain[1]) < len(limited[1]) < len(f) // 2
    assert _distance_to_surface(v, *limited).max() < _distance_to_surface(v, *plain).max()
    assert np.array_equal(hm.simplify(v, f, vertex_max_error=bound, max_step=0.0)[1], plain[1])


def test_simplify_whole_faces_holds_the_inside_of_each_face():
    v, f = _wavy_grid(48)
    bound = np.full(len(v), 1e-5, np.float32)
    pv, pf, plain = hm.simplify(v, f, vertex_max_error=bound, bound="distance", return_info=True)
    ov, of, info = hm.simplify(v, f, vertex_max_error=bound, bound="distance", whole_faces=True, return_info=True)
    assert len(pf) <= len(of) < len(f) // 2
    # each face is measured all over: a collapse the edges alone let through is refused, or the
    # same mesh carries the error of the inside of its faces too
    if np.array_equal(of, pf):
        assert (info["vertex_error"] >= plain["vertex_error"]).all()
        assert (info["vertex_error"] > plain["vertex_error"]).any()
    steps = 8
    weights = np.array([(i, j, steps - i - j) for i in range(steps + 1) for j in range(steps + 1 - i)], np.float64) / steps
    points = np.einsum("sk,fkc->fsc", weights, ov[of].astype(np.float64)).reshape(-1, 3)
    limit = np.sqrt(1e-5) * 1.001
    assert _distance_to_surface(points, v, f).max() <= limit
    assert _distance_to_surface(v, ov, of).max() <= limit
    assert 0 < info["max_error"] <= 1
    assert (info["vertex_error"] <= 1e-5 * 1.001).all()
    assert np.array_equal(hm.simplify(v, f, vertex_max_error=bound, bound="distance", whole_faces=False)[1], pf)


def test_simplify_regularizer_decides_where_flat_ground_has_no_optimum():
    # a flat sheet with its outline locked keeps inner vertices, and its planes say nothing about where
    # a merged one goes: the regularizer does, so switching it off gives another mesh
    v, f = _wavy_grid(40)
    v[:, 2] = 0
    bound = np.full(len(v), 1e-6, np.float32)
    regular = hm.simplify(v, f, vertex_max_error=bound, lock_boundary=True)[:2]
    plain = hm.simplify(v, f, vertex_max_error=bound, lock_boundary=True, regularize=0.0)[:2]
    for ov, of in (regular, plain):
        assert len(of) < len(f) // 4
        assert np.abs(ov[:, 2]).max() <= 1e-6
        assert ov[:, :2].min() >= -1e-6 and ov[:, :2].max() <= 1 + 1e-6  # nothing slides off the sheet
        assert _smallest_angle(ov, of) >= 5.0 - 1e-3
    assert regular[0].shape != plain[0].shape or not np.array_equal(regular[0], plain[0])


def test_simplify_threads_change_the_time_not_the_result():
    # large enough to be cut into parts: the parts run in parallel, the result is the same
    v, f = _wavy_grid(300, seed=3)
    bound = np.full(len(v), 1e-6, np.float32)
    for mode in ("quadric", "distance"):
        one = hm.simplify(v, f, vertex_max_error=bound, bound=mode, threads=1, return_info=True)
        four = hm.simplify(v, f, vertex_max_error=bound, bound=mode, threads=4, return_info=True)
        assert len(one[1]) < len(f)
        assert np.array_equal(one[0], four[0]) and np.array_equal(one[1], four[1])
        assert np.array_equal(one[2]["vertex_error"], four[2]["vertex_error"])
        assert np.array_equal(one[2]["vertex_map"], four[2]["vertex_map"])


def test_simplify_open_boundary_vertices_do_not_move():
    v, f = _wavy_grid(48, seed=4)
    bound = np.full(len(v), 1e-5, np.float32)
    for mode in ("quadric", "distance"):
        ov, of, info = hm.simplify(v, f, vertex_max_error=bound, bound=mode, return_info=True)
        edges = np.sort(np.concatenate([of[:, [0, 1]], of[:, [1, 2]], of[:, [2, 0]]]), axis=1)
        unique, count = np.unique(edges, axis=0, return_counts=True)
        rim = np.unique(unique[count == 1])
        assert (info["vertex_map"][rim] >= 0).all()  # each is an input vertex, where it was
        assert np.array_equal(ov[rim], v[info["vertex_map"][rim]])
        # and the outline is decimated all the same
        assert len(rim) < 4 * 47


@pytest.mark.parametrize("bad", [-1e-6, float("nan"), float("inf")])
def test_simplify_rejects_a_spent_error_that_is_no_distance(bad):
    v, f = _wavy_grid(16)
    spent = np.zeros(len(v), np.float32)
    spent[7] = bad
    with pytest.raises(ValueError, match="vertex_error must be finite"):
        hm.simplify(v, f, vertex_max_error=np.full(len(v), 1e-5, np.float32), vertex_error=spent)


@pytest.mark.parametrize("vertices", [np.float32(0.5), np.zeros(9, np.float32), np.zeros((4, 2), np.float32)])
def test_simplify_rejects_vertices_of_another_shape(vertices):
    f = np.array([[0, 1, 2]], np.uint32)
    with pytest.raises(ValueError, match=r"vertices must have shape"):
        hm.simplify(vertices, f, vertex_max_error=np.full(4, 1e-5, np.float32), locked=np.zeros(4, bool))
