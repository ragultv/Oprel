"""
Webs: the plate filling the space between two bars (the struts of a bracket), with lightening windows,
the look of a topology-optimised casting. The model only names the bars ("web" placed "between" them);
the outline is worked out here from where the bars ended up, so the web follows them when they move.

The web is drawn as an `extrude` standing in the bars' upright front plane: its outline runs along the
bars' centre lines (so it reaches into them and fuses), and its windows are that outline shrunk back from
the bars by a rib, split into `windows` pieces by ribs across, with rounded corners.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from oprel.tools.validation import ToolArgumentError


def _centre_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start, end, axis) of a bar from its points: the long way through it."""
    c = pts.mean(axis=0)
    axis = np.linalg.svd(pts - c, full_matrices=False)[2][0]
    t = (pts - c) @ axis
    return c + t.min() * axis, c + t.max() * axis, axis


def _across(pts: np.ndarray, axis: np.ndarray, normal: np.ndarray) -> float:
    """A bar's size across its length within the web's plane (how far its sides are from its centre line x 2)."""
    side = np.cross(normal, axis)
    side /= np.linalg.norm(side)
    s = pts @ side
    return float(s.max() - s.min())


def _ring(poly: Polygon) -> list[list[float]]:
    return [[round(float(x), 6), round(float(y), 6)] for x, y in list(poly.exterior.coords)[:-1]]


def _footprint(pts: np.ndarray) -> Polygon | None:
    """A part's front view: the outline round its points seen along z."""
    hull = MultiPoint([tuple(p) for p in np.round(pts[:, :2], 9)]).convex_hull
    return hull if hull.geom_type == "Polygon" else None


def _truss(inner: Polygon, windows: int, rib: float) -> list[Polygon]:
    """
    The open space split into `windows` windows by ribs slanting one way then the other (a truss: the
    windows come out triangles and rounded wedges, as a topology-optimised casting's do), each window of
    equal area, its corners rounded a rib wide.
    """
    lo, hi = np.array(inner.bounds[:2]), np.array(inner.bounds[2:])
    u = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1  # ribs cross the long way
    v = 1 - u
    far = float(np.ptp([lo, hi]) + 1.0)
    lean = 0.35 * (hi[v] - lo[v])  # how far a rib's ends sit either side of its middle

    def point(along: float, across: float) -> tuple[float, float]:
        return (along, across) if u == 0 else (across, along)

    def behind(c: float, tilt: float) -> Polygon:
        """Everything before the rib through c (along u), leaning by tilt."""
        top, bottom = c + tilt, c - tilt
        return Polygon([point(lo[u] - far, lo[v] - far), point(bottom - 2 * tilt, lo[v] - far),
                        point(bottom, lo[v]), point(top, hi[v]), point(top + 2 * tilt, hi[v] + far),
                        point(lo[u] - far, hi[v] + far)])

    def at_area(share: float, tilt: float) -> float:
        a, b = lo[u] - abs(tilt), hi[u] + abs(tilt)
        for _ in range(40):
            m = (a + b) / 2
            a, b = (m, b) if inner.intersection(behind(m, tilt)).area < share * inner.area else (a, m)
        return (a + b) / 2

    tilts = [lean * (1 if k % 2 else -1) for k in range(1, windows)]
    ribs = [(at_area(k / windows, t), t) for k, t in zip(range(1, windows), tilts)]
    out = []
    for i in range(windows):
        piece = inner
        if i > 0:
            piece = piece.difference(behind(*ribs[i - 1]))
        if i < windows - 1:
            piece = piece.intersection(behind(*ribs[i]))
        # Cast windows: half a rib off each side, corners rounded generously, a sharp triangle's tip too.
        piece = piece.buffer(-rib / 2, join_style="mitre").buffer(-rib).buffer(rib, quad_segs=6)
        if piece.geom_type == "MultiPolygon":
            piece = max(piece.geoms, key=lambda g: g.area)
        if piece.geom_type == "Polygon" and piece.area > rib * rib:
            out.append(piece)
    return out


def outline(a: np.ndarray, b: np.ndarray, windows: int = 2, thickness: float | None = None,
            others: list[np.ndarray] = ()) -> tuple[dict[str, Any], list[float]]:
    """
    The web between bars with points `a` and `b` (in one frame): extrude params and the position of its
    bottom-centre in that frame. `others`: the points of the parts around (the hub, the plate the bars
    join); the windows open in the space the bars and they leave, so they reach as far as the casting
    allows (a triangle where the bars meet, rounded where they meet the hub). Raises ToolArgumentError
    when the bars aren't in one upright front plane.
    """
    a0, a1, ua = _centre_line(a)
    b0, b1, ub = _centre_line(b)
    normal = np.cross(ua, ub)
    if np.linalg.norm(normal) < 1e-6:  # parallel bars: the plane through both
        normal = np.cross(ua, (b0 + b1) / 2 - (a0 + a1) / 2)
    if np.linalg.norm(normal) < 1e-9:
        raise ToolArgumentError("a web needs two bars side by side, not one inside the other")
    normal /= np.linalg.norm(normal)
    if abs(normal[2]) < 0.9:
        raise ToolArgumentError("a web fills between two bars seen from the front (both running left-right or "
                                "up-down, at the same depth); these two are not in one such plane")
    if np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1) > np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0):
        b0, b1 = b1, b0
    quad = Polygon([tuple(p[:2]) for p in (a0, a1, b1, b0)])
    if not quad.is_valid or quad.area <= 0:
        quad = quad.buffer(0)
    if quad.is_empty or quad.geom_type != "Polygon":
        raise ToolArgumentError("the two bars cross each other, so there is no space between them to fill")
    across = [_across(a, ua, normal), _across(b, ub, normal)]
    rib = 0.3 * min(across)
    holes = []
    zlo = min(float(a[:, 2].min()), float(b[:, 2].min()))
    zhi = max(float(a[:, 2].max()), float(b[:, 2].max()))
    solid = [f for f in (_footprint(p) for p in (a, b, *(o for o in others if len(o) and o[:, 2].max() > zlo
                                                       and o[:, 2].min() < zhi))) if f is not None]
    # Walls a rib thick round the open space, and ribs between the windows a rib thick (each window shrinks
    # by half a rib on every side below).
    inner = quad.difference(unary_union(solid).buffer(rib / 2, join_style="mitre")) if solid else quad
    if inner.geom_type == "MultiPolygon":  # the open space proper; slivers between a bar and the hub go
        inner = max(inner.geoms, key=lambda g: g.area)
    if windows > 0 and not inner.is_empty and inner.geom_type == "Polygon" and inner.area > (2 * rib) ** 2:
        for piece in _truss(inner, windows, rib):
            holes.append(_ring(orient(piece.simplify(rib / 20))))
    zc = float(np.mean([a[:, 2].mean(), b[:, 2].mean()]))
    depth = min(float(np.ptp(a[:, 2])), float(np.ptp(b[:, 2])))
    t = float(thickness) if thickness else round(0.5 * depth, 6)
    xmin, ymin, xmax, _ = quad.bounds
    params = {"points": _ring(orient(quad)), "holes": holes, "thickness": t, "plane": "front"}
    return params, [round((xmin + xmax) / 2, 6), round(ymin, 6), zc]
