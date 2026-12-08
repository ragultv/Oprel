"""
Smooth merged solids: a merged group with "smooth": r comes out as one organic casting, its parts blended
by fillets r wide and their outer edges rounded, the look of a topology-optimised bracket, instead of
boxes fused with sharp creases.

How: every box, cylinder and sphere in the group is a signed distance field (exact, in its own frame),
the fields are joined with a smooth minimum and the surface is meshed by manifold3d's level set. The
holes, slots and pockets are then cut back exactly with the parts' own cutters, so a 10 mm pin hole stays
10 mm. Parts of other shapes (a bolt, a gear) are fused on unchanged.
"""

from __future__ import annotations

from typing import Any

import manifold3d as m3
import numpy as np
import trimesh
from shapely.geometry import Polygon

from oprel.integrations.scene3d.engine import cuts
from oprel.integrations.scene3d.engine.cuts import as_solid, to_trimesh
from oprel.integrations.scene3d.engine.outline import FLAT_TO_GROUND
from oprel.integrations.scene3d.engine.shapes.primitives import box_outline

SOFT_SHAPES = {"box", "cylinder", "sphere", "extrude", "web"}
# Samples of the distance field; the level set's own grid is the same size. ~1M keeps a compile near 2 s.
_MAX_SAMPLES = 1_000_000


def _prism(p: np.ndarray, ring: np.ndarray, depth: float, edge: float, holes: list[np.ndarray] = ()) -> np.ndarray:
    """An outline in the x-y plane, `depth` thick centred on z = 0, its edges rounded by `edge`."""
    d2 = _polygon(p[:, :2], [ring, *holes]) + edge
    dz = np.abs(p[:, 2]) - (depth / 2 - edge)
    qq = np.stack([d2, dz], axis=1)
    return np.linalg.norm(np.maximum(qq, 0), axis=1) + np.minimum(qq.max(axis=1), 0) - edge


def _box(p: np.ndarray, params: dict[str, Any], edge: float) -> np.ndarray:
    ring = box_outline(params)
    if ring is not None:  # a lug's round eye, a half-round boss, a tapered arm: its front view, extruded
        return _prism(p, np.asarray(ring, float), params["depth"], edge)
    half = np.array([params["width"], params["height"], params["depth"]]) / 2
    q = np.abs(p - [0, half[1], 0]) - (half - edge)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - edge


def _cylinder(p: np.ndarray, params: dict[str, Any], edge: float) -> np.ndarray:
    h = params["height"]
    rb = params.get("radius_bottom") or params.get("radius")
    rt = params.get("radius_top") or params.get("radius")
    r = rb + (rt - rb) * np.clip(p[:, 1] / h, 0, 1)
    q = np.stack([np.hypot(p[:, 0], p[:, 2]) - (r - edge), np.abs(p[:, 1] - h / 2) - (h / 2 - edge)], axis=1)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - edge


def _sphere(p: np.ndarray, params: dict[str, Any], edge: float) -> np.ndarray:
    return np.linalg.norm(p - [0, params["radius"], 0], axis=1) - params["radius"]


def _polygon(xy: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """Signed distance to a polygon with holes (negative inside): nearest edge, inside by crossings."""
    dist = np.full(len(xy), np.inf)
    inside = np.zeros(len(xy), bool)
    for ring in rings:
        for p, q in zip(ring, np.roll(ring, -1, axis=0)):
            e = q - p
            t = np.clip(((xy - p) @ e) / max(float(e @ e), 1e-18), 0, 1)
            dist = np.minimum(dist, np.linalg.norm(xy - (p + t[:, None] * e), axis=1))
            crosses = (p[1] > xy[:, 1]) != (q[1] > xy[:, 1])
            x_at = p[0] + (xy[:, 1] - p[1]) * e[0] / np.where(e[1] == 0, 1e-18, e[1])
            inside ^= crosses & (xy[:, 0] < x_at)
    return np.where(inside, -dist, dist)


def _extrude(p: np.ndarray, params: dict[str, Any], edge: float) -> np.ndarray:
    """An extruded outline in its anchored frame (bottom-centre at the origin, as the compiler puts it)."""
    turn = FLAT_TO_GROUND if params.get("plane", "ground") == "ground" else np.eye(4)
    raw = np.asarray(params["points"], float)
    corners = np.array([[x, y, z] for x, y in raw for z in (0, params["thickness"])])
    corners = trimesh.transform_points(corners, turn)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    anchor = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    q = trimesh.transform_points(p - anchor, np.linalg.inv(turn))
    t = params["thickness"]
    q = q - [0, 0, t / 2]
    return _prism(q, raw, t, edge, [np.asarray(h, float) for h in params.get("holes") or []])


_FIELDS = {"box": _box, "cylinder": _cylinder, "sphere": _sphere, "extrude": _extrude}


def thinnest(shape: str, params: dict[str, Any]) -> float:
    """A soft part's smallest size (a plate's thickness, a rod's diameter)."""
    if shape == "box":
        return float(min(params["width"], params["height"] * float(params.get("taper") or 1), params["depth"]))
    if shape == "cylinder":
        r = min(v for v in (params.get("radius"), params.get("radius_top"), params.get("radius_bottom")) if v)
        return float(min(2 * r, params["height"]))
    if shape in ("extrude", "web"):
        return float(params.get("thickness") or 0.01)
    return float(2 * params["radius"])


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Smooth minimum of two distance fields: the union, with a fillet about k wide where they meet."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _sampler(values: np.ndarray, origin: np.ndarray, step: float):
    """f(x, y, z) for the level set: the field interpolated from the grid, positive inside."""
    nx, ny, nz = values.shape
    flat = (-values).ravel().tolist()
    ox, oy, oz = (float(v) for v in origin)
    inv, nyz = 1.0 / step, ny * nz

    def f(x: float, y: float, z: float) -> float:
        fx, fy, fz = (x - ox) * inv, (y - oy) * inv, (z - oz) * inv
        i, j, k = int(fx), int(fy), int(fz)
        if i < 0 or j < 0 or k < 0 or i >= nx - 1 or j >= ny - 1 or k >= nz - 1:
            return -1.0
        tx, ty, tz = fx - i, fy - j, fz - k
        b = (i * ny + j) * nz + k
        c00 = flat[b] + (flat[b + nyz] - flat[b]) * tx
        c01 = flat[b + 1] + (flat[b + nyz + 1] - flat[b + 1]) * tx
        c10 = flat[b + nz] + (flat[b + nyz + nz] - flat[b + nz]) * tx
        c11 = flat[b + nz + 1] + (flat[b + nyz + nz + 1] - flat[b + nz + 1]) * tx
        c0 = c00 + (c10 - c00) * ty
        c1 = c01 + (c11 - c01) * ty
        return c0 + (c1 - c0) * tz

    return f


def _windows(params: dict[str, Any], uncut: trimesh.Trimesh, radius: float) -> list[m3.Manifold]:
    """An extrude's holes as solids through it and its fillets, in its anchored frame."""
    turn = FLAT_TO_GROUND if params.get("plane", "ground") == "ground" else np.eye(4)
    t = params["thickness"]
    raw = np.array([[x, y, z] for x, y in params["points"] for z in (0, t)], float)
    corners = trimesh.transform_points(raw, turn)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    anchor = trimesh.transformations.translation_matrix([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    out = []
    for hole in params["holes"]:
        prism = trimesh.creation.extrude_polygon(Polygon(hole), t + 4 * radius, engine="manifold")
        prism.apply_translation([0, 0, -2 * radius]).apply_transform(anchor @ turn)
        out.append(as_solid(prism, "A web window"))
    return out


def _boxes(soft: list[tuple]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each part's world bounding box."""
    corners = (trimesh.transform_points(trimesh.bounds.corners(p[3].bounds), p[5]) for p in soft)
    return [(c.min(axis=0), c.max(axis=0)) for c in corners]


def _hulls_field(grid: np.ndarray, soft: list[tuple], radius: float) -> np.ndarray:
    """
    Distance (negative inside) to the union of the parts' hulls and the hulls of each two parts that meet:
    the largest of a hull's face planes' distances, exact inside, a little short outside (enough here).
    """
    world = [trimesh.transform_points(np.asarray(p[3].vertices), p[5]) for p in soft]
    boxes = _boxes(soft)
    clouds = list(world)
    for i, (alo, ahi) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            blo, bhi = boxes[j]
            if np.all(np.maximum(blo - ahi, alo - bhi) < 2 * radius):
                clouds.append(np.vstack([world[i], world[j]]))
    out = np.full(len(grid), 1.0)  # far from every hull: well outside (finite, for the blend's arithmetic)
    for cloud in clouds:
        hull = to_trimesh(m3.Manifold.hull_points(cloud))
        normals = np.asarray(hull.face_normals)
        offsets = np.einsum("ij,ij->i", normals, np.asarray(hull.vertices)[hull.faces[:, 0]])
        lo, hi = hull.bounds
        near = np.flatnonzero(np.all((grid >= lo - 2 * radius) & (grid <= hi + 2 * radius), axis=1))
        for chunk in np.array_split(near, max(1, len(near) // 200_000)):
            d = (grid[chunk] @ normals.T - offsets).max(axis=1)
            out[chunk] = np.minimum(out[chunk], d)
    return out


def smooth_union(parts: list[tuple[str, dict[str, Any], list[dict[str, Any]], trimesh.Trimesh, trimesh.Trimesh,
                                   np.ndarray]], radius: float) -> tuple[trimesh.Trimesh, int]:
    """
    One smooth solid from `parts`: (shape, params, cuts, uncut mesh, cut mesh, world matrix) for each copy of
    each part. Returns the mesh (world coordinates) and how many separate bodies it is.
    """
    soft = [p for p in parts if p[0] in SOFT_SHAPES]
    hard = [p for p in parts if p[0] not in SOFT_SHAPES]
    if not soft:
        raise ValueError("nothing to smooth")
    thin = min(thinnest(p[0], p[1]) for p in soft)
    corners = np.vstack([trimesh.transform_points(trimesh.bounds.corners(p[3].bounds), p[5]) for p in soft])
    lo, hi = corners.min(axis=0) - radius - thin, corners.max(axis=0) + radius + thin
    step = max(thin / 3, float(np.prod(hi - lo) / _MAX_SAMPLES) ** (1 / 3))
    axes = [np.arange(a, b + step, step) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    field = np.full(len(grid), np.inf)
    for (shape, params, _, uncut, _, matrix), (plo, phi) in zip(soft, _boxes(soft)):
        # Only near the part (its box grown by the fillet): far off it changes nothing, and a web's outline
        # costs a pass over the points per edge.
        near = np.all((grid >= plo - 2 * radius) & (grid <= phi + 2 * radius), axis=1)
        local = trimesh.transform_points(grid[near], np.linalg.inv(matrix))
        edge = min(radius / 2, 0.2 * thinnest(shape, params))  # cast edges, rounded a little
        d = np.full(len(grid), np.inf)
        d[near] = _FIELDS[shape](local, params, edge)
        far = ~near
        d[far] = np.linalg.norm(np.maximum(np.maximum(plo - grid[far], grid[far] - phi), 0), axis=1)
        first = np.isinf(field)
        field[first] = d[first]
        field[~first] = _smin(field[~first], d[~first], radius)
    # Fillets fill inside corners only: within the hull of two parts that meet. Where two meet flush (a clevis
    # lug on the end of an arm as thick as it) or face to face a little apart (a hub's face over an arm's) the
    # blend swelled a bead out past both. A smooth intersection, so where it trims the edge stays round.
    field = -_smin(-field, -_hulls_field(grid, soft, radius), radius / 4)
    values = field.reshape(len(axes[0]), len(axes[1]), len(axes[2]))
    inner = [float(a[1]) for a in axes] + [float(a[-2]) for a in axes]
    body = m3.Manifold.level_set(_sampler(values, lo, step), inner, step)
    # Blending fills between the parts, never past their outline: the ground under a bracket lying flat, the
    # back of a 5 mm mounting plate (a 20 mm fillet bulged 6 mm through both).
    olo, ohi = corners.min(axis=0), corners.max(axis=0)
    body = body ^ m3.Manifold.cube(ohi - olo).translate(olo)

    solids = [as_solid(p[4].copy().apply_transform(p[5]), "A merged part") for p in parts]

    def guard(but: int | None = None) -> m3.Manifold | None:
        """The parts' own material (all, or all but one): what carving may not take."""
        keep = [s for j, s in enumerate(solids) if parts[j] is not (soft[but] if but is not None else None)]
        return m3.Manifold.batch_boolean(keep, m3.OpType.Add) if keep else None

    # Parts put apart stay apart: the space between two facing parts closer than two fillets (the 10 mm gap
    # between a clevis's lugs) is carved out again, or the blend would close it.
    removed = []
    boxes = _boxes(soft)
    for i, (alo, ahi) in enumerate(boxes):
        for blo, bhi in boxes[i + 1:]:
            gap = np.maximum(blo - ahi, alo - bhi)
            apart = [a for a in range(3) if gap[a] > 1e-6]
            if len(apart) != 1 or gap[apart[0]] >= 2 * radius:
                continue
            a = apart[0]
            lo_, hi_ = np.maximum(alo, blo), np.minimum(ahi, bhi)
            lo_[a], hi_[a] = min(ahi[a], bhi[a]), max(alo[a], blo[a])
            if np.all(hi_ > lo_):
                removed.append(m3.Manifold.cube(hi_ - lo_).translate(lo_))
    if removed:
        whole = guard()
        removed = [r - whole for r in removed] if whole is not None else removed

    # A web's windows, opened again: blending with the bars round them would fill them in.
    for i, (shape, params, _, uncut, _, matrix) in enumerate(soft):
        if shape != "extrude" or not params.get("holes"):
            continue
        others = guard(but=i)
        for window in _windows(params, uncut, radius):
            world = window.transform(np.asarray(matrix)[:3, :])
            removed.append(world - others if others is not None else world)

    # The holes, cut again: each part's cutters, kept to that part and its fillets (a hole in the hub must
    # not widen the hole of the lobe standing on it), and off the other parts' own material.
    for i, (shape, params, part_cuts, uncut, cut_mesh, matrix) in enumerate(soft):
        if not part_cuts:
            continue
        blo, bhi = uncut.bounds
        keep = as_solid(trimesh.creation.box(bounds=[blo - radius, bhi + radius]).apply_transform(matrix), "A fillet")
        others = guard(but=i)
        for c in cuts.cutters(uncut, part_cuts):
            world = c.transform(np.asarray(matrix)[:3, :]) ^ keep
            removed.append(world - others if others is not None else world)
    if removed:
        body = body - m3.Manifold.batch_boolean(removed, m3.OpType.Add)
    if hard:
        body = m3.Manifold.batch_boolean([body, *(s for s, p in zip(solids, parts) if p[0] not in SOFT_SHAPES)],
                                         m3.OpType.Add)
    # Cutting back can leave flat slivers of no volume where a cut meets a fillet: not separate pieces.
    pieces = [b for b in body.decompose() if b.volume() > 1e-6 * max(body.volume(), 1e-12)]
    if len(pieces) != len(body.decompose()):
        body = m3.Manifold.compose(pieces)
    return to_trimesh(body), len(pieces)
