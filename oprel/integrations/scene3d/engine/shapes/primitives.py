"""
Row 1: primitives. Builders return a mesh in any position; the compiler moves it so its
bottom-centre sits at the origin, so builders don't need to care about anchoring.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh

from oprel.integrations.scene3d.engine.frame import Z_UP_TO_Y_UP
from oprel.integrations.scene3d.engine.registry import (
    ToolArgumentError, integer, length, register_meshless, shape,
)

SEGMENTS = integer("Smoothness of round surfaces", 3, 128, 48)
THIN = 0.002  # default thickness of flat shapes, so they are visible and solid


def _y_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return mesh.apply_transform(Z_UP_TO_Y_UP)


def _solid_of_revolution(profile: list[list[float]], segments: int) -> trimesh.Trimesh:
    """Spin a (radius, height) profile around the Y axis."""
    mesh = trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=segments)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    # Revolve keeps the winding consistent; only the direction depends on the profile order.
    # (fix_normals() would do this too but needs scipy.)
    if mesh.volume < 0:
        mesh.invert()
    return _y_up(mesh)


ROUNDED = ("right", "left", "both", "top")


def box_outline(p: dict[str, Any]) -> list[tuple[float, float]] | None:
    """
    A box's front view (x, y), bottom-centre at the origin, when it is shaped: `rounded` ends (a lug's eye:
    right / left / both; a half-round boss: top) and `taper` (the height at the right end, as a share; the
    bottom stays straight, the top slopes, an arm narrowing toward its end), `eye` (a boss that wide round
    each rounded end), `roof` (the top edge this long, both ends sloping in: a car's cabin, a hopper upside
    down), `corner` (front-view corners rounded to this radius). None for a plain block.
    """
    out = _shaped_outline(p)
    corner = float(p.get("corner") or 0)
    if corner <= 0:
        return out
    from shapely.geometry import Polygon
    w, h = float(p["width"]), float(p["height"])
    ring = Polygon(out if out is not None else [(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    # opening then closing by the radius rounds every convex corner and keeps the size; bounded so the shape
    # survives (a radius over half the thinnest size would eat it)
    c = min(corner, 0.45 * min(w, h))
    soft = ring.buffer(-c, quad_segs=8, join_style="round").buffer(c, quad_segs=8, join_style="round")
    if soft.is_empty or soft.geom_type != "Polygon":
        return out
    minx, miny, maxx, _ = soft.bounds
    return [(round(x - (minx + maxx) / 2, 9), round(y - miny, 9)) for x, y in list(soft.exterior.coords)[:-1]]


def _shaped_outline(p: dict[str, Any]) -> list[tuple[float, float]] | None:
    rounded, taper = p.get("rounded"), p.get("taper")
    taper = float(taper) if taper not in (None, 1, 1.0) else 1.0
    roof = float(p.get("roof") or 0)
    if not rounded and taper >= 1.0 and not roof:
        return None
    w, h = float(p["width"]), float(p["height"])
    x0, x1, h0, h1 = -w / 2, w / 2, h, h * taper
    if roof and not rounded:
        if roof >= w:
            raise ToolArgumentError(f"box: a roof {roof:g} long must be shorter than the box ({w:g} wide)")
        return [(x0, 0.0), (x1, 0.0), (roof / 2, h1), (-roof / 2, h0)]

    def arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 25) -> list[tuple[float, float]]:
        # odd: the middle point is the tip (an eye reaches the full width, a half-round its full height)
        return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(a0, a1, n)]

    if rounded == "top":
        # The cap fits the width and rises at most half of it: a half-disc when height >= width / 2, a lower
        # arc (a segment of a bigger circle) when the box is flatter than that.
        rise = min(w / 2, h)
        r = (w * w / 4 + rise * rise) / (2 * rise)
        cy = h - r
        a = float(np.arcsin(min(1.0, (w / 2) / r)))
        if h - rise > 1e-9:
            return [(x0, 0), (x1, 0), *arc(0, cy, r, np.pi / 2 - a, np.pi / 2 + a)]
        return [(x0, 0), (x1, 0), *arc(0, cy, r, np.pi / 2 - a, np.pi / 2 + a)[1:-1]]
    right = rounded in ("right", "both")
    left = rounded in ("left", "both")
    r1, r0 = (h1 / 2 if right else 0.0), (h0 / 2 if left else 0.0)
    if r0 + r1 > w:
        raise ToolArgumentError(f"box: rounded ends need a width of at least the height ({w:g} < {r0 + r1:g})")
    pts: list[tuple[float, float]] = [(x0 + r0, 0), (x1 - r1, 0)]
    pts += arc(x1 - r1, r1, r1, -np.pi / 2, np.pi / 2)[1:-1] if right else [(x1, 0)]
    pts += [(x1 - r1, h1)] if right else [(x1, h1)]
    pts += [(x0 + r0, h0)] if left else [(x0, h0)]
    pts += arc(x0 + r0, r0, r0, np.pi / 2, 3 * np.pi / 2)[1:-1] if left else []
    if not left:
        pts.append((x0, 0))
    out = []
    for q in pts:
        if not out or np.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-9:
            out.append((float(q[0]), float(q[1])))
    if np.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 1e-9:
        out.pop()
    eye = float(p.get("eye") or 0)
    if not (right or left) or eye <= min([h1] * right + [h0] * left):
        return out  # no eye boss, or one no wider than the bar: its round end is the eye
    # A boss round each eye, wider than the bar (a clevis lug's eye): the bar runs into its middle, and the
    # outline is moved back to have its bottom-centre at the origin.
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    centres, shift = _eye_centres(p, w, h0, h1, right, left, eye)
    body = unary_union([Polygon([(x, y + shift) for x, y in out]),
                        *(Point(cx, cy).buffer(eye / 2, quad_segs=12) for cx, cy in centres)])
    minx, miny, maxx, _ = body.bounds
    return [(round(x - (minx + maxx) / 2, 9), round(y - miny, 9)) for x, y in list(body.exterior.coords)[:-1]]


def _eye_centres(p: dict[str, Any], w: float, h0: float, h1: float, right: bool, left: bool,
                 eye: float) -> tuple[list[tuple[float, float]], float]:
    """Where the eye bosses go before re-anchoring (flush with the ends), and how far the bar moves up."""
    if eye > w:
        raise ToolArgumentError(f"box: an eye {eye:g} across does not fit a box {w:g} wide")
    ends = [(1, h1)] * right + [(-1, h0)] * left
    shift = max(0.0, (eye - min(hs for _, hs in ends)) / 2)
    return [(s * (w / 2 - eye / 2), hs / 2 + shift) for s, hs in ends], shift


def box_eyes(p: dict[str, Any]) -> list[tuple[int, float, float, float]]:
    """A rounded box's eyes in its anchored frame (bottom-centre at the origin): (side, x, y, radius)."""
    rounded = p.get("rounded")
    if rounded not in ("right", "left", "both"):
        return []
    w, h = float(p["width"]), float(p["height"])
    h1 = h * float(p.get("taper") or 1)
    right, left = rounded in ("right", "both"), rounded in ("left", "both")
    eye = float(p.get("eye") or 0)
    if eye <= min([h1] * right + [h] * left):
        return [(s, s * (w / 2 - hs / 2), hs / 2, hs / 2) for s, hs in [(1, h1)] * right + [(-1, h)] * left]
    # Flush with the ends and standing on the ground (the bar moved up to their middle), the bosses leave
    # the outline's bottom-centre where it was: no move back.
    centres, _ = _eye_centres(p, w, h, h1, right, left, eye)
    return [(s, cx, cy, max(eye, hs) / 2)
            for s, hs, (cx, cy) in zip([1] * right + [-1] * left, [h1] * right + [h] * left, centres)]


@shape("box", "Rectangular block: width (X) x height (Y) x depth (Z).",
       {"width": length("Size along X"), "height": length("Size along Y"), "depth": length("Size along Z"),
        "rounded": {"type": "string", "enum": list(ROUNDED),
                    "description": "Round ends seen from the front: right/left/both (a lug's eye), top (half-round)"},
        "taper": {"type": "number", "minimum": 0.1, "maximum": 1,
                  "description": "Height at the right end as a share of height (an arm narrowing to its end)"},
        "eye": length("With rounded ends: a round boss this wide at each (an eye wider than the bar)"),
        "roof": length("Top edge this long, both ends sloping in (a car cabin: windscreen and rear window)"),
        "corner": length("Front-view corners rounded to this radius")},
       required=("width", "height", "depth"))
def box(p: dict[str, Any]) -> trimesh.Trimesh:
    ring = box_outline(p)
    if ring is None:
        return trimesh.creation.box(extents=[p["width"], p["height"], p["depth"]])
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    mesh = trimesh.creation.extrude_polygon(orient(Polygon(ring)), p["depth"], engine="manifold")
    mesh.apply_translation([0, 0, -p["depth"] / 2])
    if mesh.volume < 0:
        mesh.invert()
    return mesh


@shape("cylinder", "Upright; radius, or radius_top + radius_bottom = tapered.",
       {"radius": length("Radius"), "radius_top": length("Top radius (tapered)"),
        "radius_bottom": length("Bottom radius (tapered)"), "height": length("Height"), "segments": SEGMENTS},
       required=("height",))
def cylinder(p: dict[str, Any]) -> trimesh.Trimesh:
    top = p.get("radius_top", p.get("radius"))
    bottom = p.get("radius_bottom", p.get("radius"))
    if top is None or bottom is None:
        raise ToolArgumentError("cylinder needs 'radius' (or both 'radius_top' and 'radius_bottom')")
    if abs(top - bottom) < 1e-9:
        return _y_up(trimesh.creation.cylinder(radius=top, height=p["height"], sections=p["segments"]))
    return _solid_of_revolution([[0, 0], [bottom, 0], [top, p["height"]], [0, p["height"]]], p["segments"])


@shape("cone", "Upright, point at the top; radius_top = cut off (funnel, pouring cup: top wider).",
       {"radius": length("Bottom radius"), "radius_top": {"type": "number", "minimum": 0, "maximum": 1000},
        "height": length("Height"), "radius_bottom": length("Bottom radius"), "segments": SEGMENTS},
       required=("height",))
def cone(p: dict[str, Any]) -> trimesh.Trimesh:
    # Qwen3-8B drew "a pouring cup cone from radius 1.5 cm to 5 cm" as a spike: a cone had no top radius.
    bottom = p.get("radius_bottom", p.get("radius"))
    if bottom is None:
        raise ToolArgumentError("cone needs 'radius' (its bottom); add 'radius_top' to cut the point off")
    top = p.get("radius_top") or 0.0
    if top <= 1e-9:
        return _y_up(trimesh.creation.cone(radius=bottom, height=p["height"], sections=p["segments"]))
    return _solid_of_revolution([[0, 0], [bottom, 0], [top, p["height"]], [0, p["height"]]], p["segments"])


@shape("sphere", "",
       {"radius": length("Radius"), "segments": integer("Smoothness", 6, 128, 32)},
       required=("radius",))
def sphere(p: dict[str, Any]) -> trimesh.Trimesh:
    return trimesh.creation.uv_sphere(radius=p["radius"], count=[p["segments"], p["segments"]])


@shape("capsule", "Upright pill; height includes the round ends.",
       {"radius": length("Radius"), "height": length("Total height"), "segments": integer("Smoothness", 6, 128, 32)},
       required=("radius", "height"))
def capsule(p: dict[str, Any]) -> trimesh.Trimesh:
    if p["height"] < 2 * p["radius"]:
        raise ToolArgumentError("capsule 'height' must be at least 2 x radius (it includes both round ends)")
    mesh = trimesh.creation.capsule(height=p["height"] - 2 * p["radius"], radius=p["radius"],
                                    count=[p["segments"], p["segments"]])
    return _y_up(mesh)


@shape("torus", "Ring (donut) lying flat on the ground.",
       {"major_radius": length("Radius from the centre to the middle of the tube"),
        "minor_radius": length("Radius of the tube"), "segments": SEGMENTS},
       required=("major_radius", "minor_radius"))
def torus(p: dict[str, Any]) -> trimesh.Trimesh:
    if p["minor_radius"] >= p["major_radius"]:
        raise ToolArgumentError("torus 'minor_radius' must be smaller than 'major_radius'")
    mesh = trimesh.creation.torus(major_radius=p["major_radius"], minor_radius=p["minor_radius"],
                                  major_sections=p["segments"], minor_sections=max(12, p["segments"] // 2))
    return _y_up(mesh)


@shape("rectangle", "Thin plate lying flat: width (X) x depth (Z).",
       {"width": length("Size along X"), "depth": length("Size along Z"),
        "thickness": length("Thickness", THIN)},
       required=("width", "depth"))
def rectangle(p: dict[str, Any]) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=[p["width"], p["thickness"], p["depth"]])


@shape("circle", "Flat disc lying on the ground.",
       {"radius": length("Radius"), "thickness": length("Thickness", THIN), "segments": SEGMENTS},
       required=("radius",))
def circle(p: dict[str, Any]) -> trimesh.Trimesh:
    return _y_up(trimesh.creation.cylinder(radius=p["radius"], height=p["thickness"], sections=p["segments"]))


register_meshless("group", "Empty container. Give parts `parent: <group id>` so they move together. "
                           "Merged, `smooth` blends its parts with fillets that wide (organic / topology-optimised).",
                  {"smooth": length("Fillet radius where merged parts meet")})
