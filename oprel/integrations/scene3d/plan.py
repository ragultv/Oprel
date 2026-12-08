"""
Tidy the planner's text before the tool step draws it.

The plan is written by a small local model and drawn "exactly", so its slips become geometry.
Seen live with Qwen3-8B (casting: sprue well, sprue, pouring cup, "make everything one solid"):

    6. pouring_cup | cone | radius 0.015 height 0.1 | on top of sprue at its front end
    7. pouring_cup | cone | radius_bottom 0.015 radius_top 0.05 height 0.1 | on top of pouring_cup at its front end
    8. merge everything into one solid

Line 7 corrects line 6 (a pointed cone) but was drawn as a second cup standing on the first one's
tip; touching at a point, the two never fused, so "make everything one solid" kept failing. And the
merge, numbered instead of "after:", ran in the same call and merged only the new parts.
"""

from __future__ import annotations

import re

_LINE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.*)$")
_AFTER = re.compile(r"^\s*after\s*:", re.IGNORECASE)
_STEP_WORDS = re.compile(r"^\s*(merge|fuse|combine|weld|make (everything|it all|all)|delete|remove|move)\b",
                         re.IGNORECASE)
# "at the front end of runner" on a box has no open end to join: it means flush against that end.
_AT_END_OF = re.compile(r"^\s*at the (left|right|front|back) end of\s+(\S+)(.*)$", re.IGNORECASE)
_BESIDE = {"left": "left of", "right": "right of", "front": "in front of", "back": "behind"}
_PARAM = re.compile(r"([A-Za-z_]+)\s+(\S+)")
# "at the end of arm" when arm is a box: only these have open ends to join (engine/shapes/paths.py PORTED).
_AT_THE_END = re.compile(r"^\s*(?:at|on) the end of\s+(\S+)(.*)$", re.IGNORECASE)
_ON_AT_END = re.compile(r"^\s*on (?:the )?(?!top\b)(\w+) at its (left|right|front|back) end", re.IGNORECASE)
_PORTED = {"pipe", "elbow", "tee", "reducer", "beam", "sweep", "flange"}


_SIDE_OF = re.compile(r"\bon (?:the )?(right|left|front|back) side of\b", re.IGNORECASE)
_GAP_FROM = re.compile(r"^(.*?),\s*gap\s+([\d.]+)\s+from\s+(\w+)\s*$", re.IGNORECASE)
_IN_BOTH = re.compile(r"^\s*(?:in|through)\s+(\w+)\s+and\s+(\w+)(.*)$", re.IGNORECASE)
_HOLE_ID = re.compile(r"hole|bore|cut", re.IGNORECASE)


def _params(text: str) -> dict[str, str]:
    return {k: v for k, v in _PARAM.findall(text)}


def _reworded(where: str, by_id: dict[str, list[str]]) -> str:
    """
    The planner's own phrasings (Qwen3-8B, live, a bracket spec) in the plan's words:
      "on right side of hub at its right end"                  -> "right of hub"
      "on top of mounting_plate at ..., on top of hub at ..."  -> "between mounting_plate and hub"
      "on right side of main_arm ..., gap 10 from lug1"         -> "in front of lug1, gap 10"
    """
    gap = _GAP_FROM.match(where)
    if gap and gap.group(3).lower() in by_id:
        return f"in front of {gap.group(3)}, gap {gap.group(2)}"
    # two objects already planned, named in separate parts of one "where": it joins them
    named = []
    for part in where.split(","):
        ids = [w for w in re.findall(r"\w+", part) if w.lower() in by_id]
        if ids and ids[0] not in named and not part.strip().lower().startswith("gap"):
            named.append(ids[0])
    if len(named) >= 2:
        return f"between {named[0]} and {named[1]}"
    side = _SIDE_OF.search(where)
    if side:
        word = {"right": "right of", "left": "left of", "front": "in front of", "back": "behind"}[side.group(1).lower()]
        ref = re.match(r"\s*(\w+)", where[side.end():])
        if ref:
            return f"{word} {ref.group(1)}"
    return where


_ID = r"([A-Za-z_][\w]*)"
_END = {"top": "top", "bottom": "bottom", "middle": "center"}
_GAP = r"(?:,?\s*gap\s+(-?[\d.]+))?"
_AT_ITS = r"(?:,?\s*at its (left|right|front|back) end)?"
# On an end face (side left/right) "at its left end" can only mean one edge of that face: left the back edge.
_ACROSS_END = {"left": "back", "right": "front", "front": "front", "back": "back"}


def _beside(ref: str, side: str, at: str | None, gap: str | None) -> dict:
    side = {"in front of": "front", "in back of": "back", "behind": "back"}.get(side.lower(), side.lower())
    align = None
    if at:
        at = at.lower()
        align = _ACROSS_END[at] if side in ("left", "right") else (at if side in ("front", "back") and at in ("left", "right") else None)
    return {"relative_to": ref, "side": side, **({"align": align} if align else {}), "gap": gap}


_WHERE = [
    (re.compile(rf"^on top of {_ID}(?:\s+at its (left|right|front|back) end)?{_GAP}", re.I),
     lambda m: {"relative_to": m[1], "side": "top", **({"align": m[2].lower()} if m[2] else {}), "gap": m[3]}),
    (re.compile(rf"^(left|right) of {_ID}{_AT_ITS}{_GAP}", re.I), lambda m: _beside(m[2], m[1], m[3], m[4])),
    (re.compile(rf"^(in front of|in back of|behind) {_ID}{_AT_ITS}{_GAP}", re.I), lambda m: _beside(m[2], m[1], m[3], m[4])),
    # "on the right end of body", "on the front side of cabin": against that face
    (re.compile(rf"^(?:on|at|against) (?:the )?(left|right|front|back) (?:end|side|face) of {_ID}{_AT_ITS}{_GAP}", re.I),
     lambda m: _beside(m[2], m[1], m[3], m[4])),
    (re.compile(rf"^between {_ID} and {_ID}(,? at the top)?(?:,? from (top|bottom|middle) to (top|bottom|middle))?", re.I),
     lambda m: {"between": [m[1], m[2]], **({"vertical": "top"} if m[3] else {}),
                **({"ends": [_END[m[4].lower()], _END[m[5].lower()]]} if m[4] else {})}),
    (re.compile(rf"^(?:at|on) the end of {_ID}", re.I), lambda m: {"relative_to": m[1], "side": "end"}),
    (re.compile(rf"^(?:in|inside|through|at the (?:middle|centre|center) of|in the (?:middle|centre|center) of) {_ID}", re.I),
     lambda m: {"relative_to": m[1], "side": "center"}),
]


def where_to_placement(where: str) -> dict | None:
    """A plan's "where" as a placement ("right of hub, gap 0.01" -> side right of hub, gap 0.01); None if on the ground."""
    text = where.strip().strip(".")
    for pattern, build in _WHERE:
        m = pattern.match(text)
        if m:
            out = build(m)
            if out.get("gap") is not None:
                out["gap"] = float(out["gap"])
            else:
                out.pop("gap", None)
            return out
    return None


_AT_XZ = re.compile(r"\bat x\s*=?\s*(-?[\d.]+)\s*,?\s*z\s*=?\s*(-?[\d.]+)", re.IGNORECASE)
_HOLE_IN = re.compile(r"^hole in\s+(\w+)", re.IGNORECASE)


def _value(v: str) -> float | str:
    v = v.strip().rstrip(",;")
    try:
        f = float(v)
    except ValueError:
        return v.strip("\"'")
    return int(f) if f.is_integer() else f  # gear teeth, counts: integers


def plan_objects(plan: str | None) -> list[dict]:
    """
    The plan's object lines as scene objects: id, shape, params, and a placement from "where" (or a
    position from "on the ground at x, z"). [] when a line can't be read: the model draws it then.
    """
    objects = []
    for raw in (plan or "").splitlines():
        m = _LINE.match(raw)
        if not m or _AFTER.match(m.group(2)):
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) < 4:
            return []
        oid, shape, params, where = cells[:4]
        hole = _HOLE_IN.match(oid)
        if hole:
            oid, where = f"hole_in_{hole.group(1)}", where if where.lower().startswith(("in ", "through ")) \
                else f"in {hole.group(1)}"
        oid = re.sub(r"\W+", "_", oid).strip("_")
        shape = re.sub(r"\s+", "_", shape.strip().lower())
        if not oid or not re.fullmatch(r"[a-z_][a-z0-9_]*", shape):
            return []
        obj: dict = {"id": oid, "shape": shape}
        values = {k: _value(v) for k, v in _params(params).items()}
        if values:
            obj["params"] = values
        placement = where_to_placement(where)
        at = _AT_XZ.search(where)
        if placement:
            obj["placement"] = placement
        elif at:
            obj["position"] = [float(at.group(1)), 0.0, float(at.group(2))]
        objects.append(obj)
    _half_rounds(objects)
    _wheel_layout(objects)
    _discs(objects)
    _wheel_holes(objects)
    _holes_between(objects)
    _webs(objects)
    _spanning_bars(objects)
    _paired(objects)
    return objects


def _holes_between(objects: list[dict]) -> None:
    """
    "hole | cylinder | radius 4 height 40 | between clevis_upper and clevis_lower" (Qwen3-8B, live, a pin
    through two stacked eyes): one hole, placed between them, drilled only the first. A hole goes in each.
    """
    by_id = {o["id"] for o in objects}
    for hole in list(objects):
        pair = (hole.get("placement") or {}).get("between") or []
        if len(pair) != 2 or not (hole["shape"] in ("hole", "cut") or _HOLE_ID.search(hole["id"])):
            continue
        a, b = pair
        hole["placement"] = {"relative_to": a, "side": "center"}
        twin_id = f"{hole['id']}_in_{b}" if f"{hole['id']}_in_{b}" not in by_id else f"{hole['id']}_{b}"
        objects.insert(objects.index(hole) + 1, {**hole, "id": twin_id, "params": dict(hole.get("params") or {}),
                                                  "placement": {"relative_to": b, "side": "center"}})
        by_id.add(twin_id)


_WHEEL = re.compile(r"wheel|tyre|tire|roller|caster|castor", re.IGNORECASE)
_FACE_TURN = {"front": [90, 0, 0], "back": [90, 0, 0], "left": [0, 0, 90], "right": [0, 0, 90]}


_FRONT_BACK = re.compile(r"(?:^|_)(front|back|rear)(?=_|$)", re.IGNORECASE)
_LEFT_RIGHT = re.compile(r"(?:^|_)(left|right)(?=_|$)", re.IGNORECASE)
_CORNERS = [("front", "left"), ("front", "right"), ("back", "left"), ("back", "right")]


def _is_wheel(o: dict) -> bool:
    return o["shape"] == "cylinder" and bool(_WHEEL.search(o["id"])) and not _HOLE_ID.search(o["id"])


def _wheel_layout(objects: list[dict]) -> None:
    """
    Wheels go where their names say, whatever the planner wrote for "where". Qwen3-8B (live, one car spec, two
    runs): "in front of body at its left end" once, "left of body at x 0 z 180" the next, which stood the
    wheels on the body's ends facing sideways. "front_left_wheel": in front of the body, at its left end;
    four wheels with no such words take the corners in order. The body is what they are placed against, or
    else the biggest box.
    """
    wheels = [o for o in objects if _is_wheel(o)]
    if not wheels:
        return
    by_id = {o["id"]: o for o in objects}
    boxes = [o for o in objects if o["shape"] == "box" and not _HOLE_ID.search(o["id"])]

    def footprint(o: dict) -> float:
        p = o.get("params") or {}
        return float(p.get("width") or 0) * float(p.get("depth") or 0) if all(_is_num(p.get(k)) for k in ("width", "depth")) else 0.0

    biggest = max(boxes, key=footprint)["id"] if boxes else None
    unnamed = [w for w in wheels if not (_FRONT_BACK.search(w["id"]) and _LEFT_RIGHT.search(w["id"]))]
    corners = dict(zip((w["id"] for w in unnamed), _CORNERS)) if len(unnamed) == 4 == len(wheels) else {}
    for w in wheels:
        fb, lr = _FRONT_BACK.search(w["id"]), _LEFT_RIGHT.search(w["id"])
        corner = (fb[1].lower(), lr[1].lower()) if fb and lr else corners.get(w["id"])
        ref = (w.get("placement") or {}).get("relative_to")
        if ref not in by_id or _is_wheel(by_id[ref]):
            ref = biggest
        if not corner or not ref:
            continue
        w["placement"] = {"relative_to": ref, "side": "front" if corner[0] == "front" else "back", "align": corner[1]}
        w.pop("position", None)
        w.pop("rotation", None)


def _wheel_holes(objects: list[dict]) -> None:
    """
    A hub hole in some wheels goes in each of the alike ones. Qwen3-8B (live): four wheels, "a hole through the
    middle of each wheel", planned as two holes in two of them.
    """
    wheels = [o for o in objects if _is_wheel(o)]
    taken = {o["id"] for o in objects}
    holes = [o for o in objects if (o["shape"] in ("hole", "cut") or _HOLE_ID.search(o["id"]))
             and (o.get("placement") or {}).get("relative_to") in {w["id"] for w in wheels}]
    drilled = {(h.get("placement") or {}).get("relative_to") for h in holes}
    for h in holes:
        host = next(w for w in wheels if w["id"] == h["placement"]["relative_to"])
        for w in wheels:
            if w["id"] in drilled or w.get("params") != host.get("params"):
                continue
            hid = f"{w['id']}_hole"
            while hid in taken:
                hid += "_"
            objects.insert(objects.index(h) + 1, {**h, "id": hid, "params": dict(h.get("params") or {}),
                                                  "placement": {**h["placement"], "relative_to": w["id"]}})
            taken.add(hid)
            drilled.add(w["id"])


def _discs(objects: list[dict]) -> None:
    """
    A disc (a cylinder no thicker than it is wide) against a side of something faces out from it: a wheel
    on a car's side, a lamp on its end, a knob on a panel. Qwen3-8B (live, a car): four wheels "in front of
    body at its left end" etc. drawn lying flat on the ground, all in one spot, and the headlights inside
    the body. Wheels stand with their centres on the body's bottom edge, a little in from its ends, and
    a body on the ground is lifted onto them; anything else is centred up the face.
    """
    by_id = {o["id"]: o for o in objects}
    for obj in objects:
        pl, p = obj.get("placement") or {}, obj.get("params") or {}
        side = pl.get("side")
        r = p.get("radius") if _is_num(p.get("radius")) else (p["diameter"] / 2 if _is_num(p.get("diameter")) else None)
        thick = next((p[k] for k in ("height", "thickness", "width", "length", "depth") if _is_num(p.get(k))), None)
        if obj["shape"] != "cylinder" or side not in _FACE_TURN or r is None or obj.get("rotation") \
                or (thick is not None and thick > 2 * r) or _HOLE_ID.search(obj["id"]):
            continue
        obj["rotation"] = list(_FACE_TURN[side])
        lr = _LEFT_RIGHT.search(obj["id"])
        if lr and not pl.get("align"):
            # "front_left_headlight" / "front_right_headlight" on the nose (Qwen3-8B, live: both "at x 400 z 0",
            # one inside the other): one at each edge, as their names say
            pl["align"] = _ACROSS_END[lr[1].lower()] if side in ("left", "right") else lr[1].lower()
        off = list(pl.get("offset") or [0, 0, 0])
        ref = by_id.get(pl.get("relative_to")) or {}
        wheel = bool(_WHEEL.search(obj["id"]))
        inset = (0.5 if wheel else 1.0) * r  # in from the edge it is aligned to
        along = 0 if side in ("front", "back") else 2
        if pl.get("align") in ("left", "back"):
            off[along] += inset
        elif pl.get("align") in ("right", "front"):
            off[along] -= inset
        if wheel:
            off[1] -= r  # centre on the bottom edge
            if not ref.get("placement") and ref.get("shape") != "group":
                pos = list(ref.get("position") or [0.0, 0.0, 0.0])
                pos[1] = max(float(pos[1]), float(r))
                ref["position"] = pos
            sink = _wheel_arch(ref, side, pl.get("align"), off, r, thick if thick is not None else 0.6 * r)
            if sink:
                off[2] += -sink if side == "front" else sink
        else:
            pl["vertical"] = "center"
        if any(off):
            pl["offset"] = [round(v, 6) for v in off]
        obj["placement"] = pl


def _wheel_arch(body: dict, side: str, align: str | None, off: list[float], r: float, thick: float) -> float:
    """
    A wheel on the front or back side of a box body sits in an arch cut into it, its outer face just proud of
    the side, as on a car; bolted on outside the body it read as a cart. The arch: a half-round notch a
    little bigger than the wheel, flush with the bottom and that side, around the wheel's centre. Returns
    how far the wheel goes in (0: no arch, the body too low or not a box).
    """
    p = body.get("params") or {}
    if body.get("shape") != "box" or side not in ("front", "back") or not all(_is_num(p.get(k)) for k in ("width", "height", "depth")):
        return 0.0
    big, sink = 1.15 * r, 0.8 * thick
    deep = sink + 0.1 * r
    if big >= 0.9 * p["height"] or 2 * deep >= p["depth"] or 2 * big >= 0.5 * p["width"]:
        return 0.0
    x = {"left": -p["width"] / 2 + r, "right": p["width"] / 2 - r}.get(align or "", 0.0) + off[0]
    arch = {"shape": "box", "params": {"width": round(2 * big, 6), "height": round(big, 6), "depth": round(deep, 6),
                                       "rounded": "top"},
            "position": [round(x, 6), 0, 0], "side": f"bottom {side}"}
    if arch not in (body.get("cuts") or []):
        body["cuts"] = list(body.get("cuts") or []) + [arch]
    return sink


def _half_rounds(objects: list[dict]) -> None:
    """
    "lobe | half_cylinder | radius 20 height 20": no such shape; it is a box rounded on top, as wide as the
    circle and half as tall, its height the thickness.
    """
    for obj in objects:
        if obj["shape"] not in _HALF_SHAPES:
            continue
        p = obj.get("params") or {}
        r = p.get("radius") if _is_num(p.get("radius")) else (p["diameter"] / 2 if _is_num(p.get("diameter")) else None)
        deep = next((p[k] for k in ("depth", "thickness", "length") if _is_num(p.get(k))), None)
        if r is not None and deep is None and _is_num(p.get("height")):
            deep = p["height"]
        width = p.get("width") if _is_num(p.get("width")) else (2 * r if r is not None else None)
        height = r if r is not None else p.get("height")
        if not (_is_num(width) and _is_num(height) and _is_num(deep)):
            continue
        obj["shape"] = "box"
        obj["params"] = {"width": width, "height": height, "depth": deep, "rounded": "top"}


def _webs(objects: list[dict]) -> None:
    """
    A "web" between two bars that themselves join things (the struts) is the web shape, whatever shape the
    planner wrote: a box there would be one more bar on top of them. Its thinnest size is its thickness.
    """
    by_id = {o["id"]: o for o in objects}
    for obj in objects:
        pair = (obj.get("placement") or {}).get("between") or []
        if obj["shape"] == "web" or not re.search(r"web|gusset|rib", obj["id"], re.IGNORECASE) or len(pair) != 2:
            continue
        if not all("between" in (by_id.get(ref, {}).get("placement") or {}) for ref in pair):
            continue
        p = obj.get("params") or {}
        sizes = [v for k, v in p.items() if _is_num(v) and k != "windows"]
        obj["shape"] = "web"
        obj["params"] = {**({"thickness": min(sizes)} if sizes else {}),
                         **({"windows": int(p["windows"])} if _is_num(p.get("windows")) else {})}


def _spanning_bars(objects: list[dict]) -> None:
    """
    A box between two things reaches from one to the other only without a width. Qwen3-8B (live): struts
    "20 wide, 15 thick" planned as width 20 between the plate and the hub, a 20 mm block in the air
    halfway. Its width was the bar's breadth (depth); a width far longer than the rest was a length.
    """
    for obj in objects:
        p = obj.get("params") or {}
        if obj["shape"] != "box" or "between" not in (obj.get("placement") or {}) or not _is_num(p.get("width")):
            continue
        width = p.pop("width")
        if width <= 3 * max([v for k, v in p.items() if k in ("height", "depth") and _is_num(v)] or [0]):
            p["depth"] = width


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


_BESIDE_SIDES = {"left": 2, "right": 2, "front": 0, "back": 0}  # side -> the axis a pair stands apart on


def _paired(objects: list[dict]) -> None:
    """
    "Two lugs at the right end of the arm with a 10 gap between them" (Qwen3-8B, live): the second lug
    planned "right of" the first, gap 10, floated off the end of the arm, and the model spent five calls
    failing to move it. Two alike parts, the second against the first with a gap, the first beside
    something: they stand side by side on it, the gap centred. A hole in one goes through both (a pin).
    """
    by_id = {o["id"]: o for o in objects}
    for b in list(objects):
        pl = b.get("placement") or {}
        a = by_id.get(pl.get("relative_to"))
        if not a or a is b or not _is_num(pl.get("gap")) or pl["gap"] <= 0 or a["shape"] != b["shape"]:
            continue
        if b.get("params") and b["params"] != a.get("params"):
            continue
        held = a.get("placement") or {}
        if pl.get("side") == "top":
            # "stacked one above the other": a fork split in the front view, the pair centred on the end of
            # what holds it (a tapered arm's narrow end), never below the ground it rests on.
            size = (a.get("params") or {}).get("height")
            eye = (a.get("params") or {}).get("eye")
            if _is_num(size) and _is_num(eye):
                size = max(size, eye)  # its eye bosses stand taller than the bar
            ref = by_id.get(held.get("relative_to")) or {}
            if held.get("side") not in _BESIDE_SIDES or not _is_num(size):
                continue
            rp = ref.get("params") or {}
            end = rp.get("height") if _is_num(rp.get("height")) else None
            if end is not None and _is_num(rp.get("taper")) and held.get("side") == "right":
                end *= rp["taper"]
            base = max(0.0, (end - 2 * size - pl["gap"]) / 2) if end is not None else 0.0
            a["placement"] = {**held, "offset": [0, round(base, 6), 0]}
            b["placement"] = {**held, "offset": [0, round(base + size + pl["gap"], 6), 0]}
        else:
            axis = _BESIDE_SIDES.get(held.get("side"))
            size = (a.get("params") or {}).get("depth" if axis == 2 else "width")
            if axis is None or not held.get("relative_to") or not _is_num(size):
                continue
            d = (pl["gap"] + size) / 2
            a["placement"] = {**held, "offset": [0, 0, -d] if axis == 2 else [-d, 0, 0]}
            b["placement"] = {**held, "offset": [0, 0, d] if axis == 2 else [d, 0, 0]}
        def holes_in(part: dict) -> list[dict]:
            return [o for o in objects if (o.get("placement") or {}).get("relative_to") == part["id"]
                    and (o["shape"] in ("hole", "cut") or _HOLE_ID.search(o["id"])) and o not in (a, b)]

        for this, other in ((a, b), (b, a)):  # Qwen3-8B (live) put the one pin hole in either lug
            if holes_in(other):
                continue
            for hole in holes_in(this):
                hid = hole["id"].replace(this["id"], other["id"]) if this["id"] in hole["id"] else f"hole_in_{other['id']}"
                if hid not in by_id:
                    twin = {**hole, "id": hid, "params": dict(hole.get("params") or {}),
                            "placement": {**hole["placement"], "relative_to": other["id"]}}
                    objects.insert(objects.index(hole) + 1, twin)
                    by_id[hid] = twin


def plan_rows(plan: str | None) -> list[list[str]]:
    """The plan's object lines as [id, shape, params, where], in order (holes and steps left out)."""
    rows = []
    for raw in (plan or "").splitlines():
        m = _LINE.match(raw)
        cells = [c.strip() for c in m.group(2).split("|")] if m else []
        if len(cells) >= 4 and not cells[0].lower().startswith("hole in"):
            rows.append(cells[:4])
    return rows


_SPEC_ITEM = re.compile(r"^\s*\d+\s*[.)]\s*(.+)$", re.MULTILINE)
_SIZE_WORD = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mm|cm|m)?\s+(long|wide|thick|tall|high|deep)\b", re.IGNORECASE)
_SPEC_GAP = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mm|cm|m)?\s+gap|gap of (\d+(?:\.\d+)?)", re.IGNORECASE)
_RECESS = re.compile(r"pocket|slot|recess|groove", re.IGNORECASE)
_NOT_NOUNS = {"left", "right", "front", "back", "top", "bottom", "upper", "lower", "inner", "outer", "main"}
_SPEC_SIDE = re.compile(r"\b(?:at|on|to|against) the (right|left|front|back) (?:side|end|face) of (?:the )?(\w+)",
                        re.IGNORECASE)
_SPEC_ON_TOP = re.compile(r"\bon (?:the )?top of (?:the )?(\w+)(?:,? at its (left|right|front|back) end)?",
                          re.IGNORECASE)
_SPEC_FACE = re.compile(r"\b(?:in|into|on) the (front|back)(?: face| side)? of (?:the )?(\w+)", re.IGNORECASE)
_SPEC_JOINS = re.compile(r"\btouching both\b|\bjoining\b|\bbetween\b|\bfrom\b.*\bto\b", re.IGNORECASE)


def _words(text: str) -> set[str]:
    # one word for one or many: "Windows" names front_window, "Headlights" front_left_headlight (Qwen3-8B, live)
    return {(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
            for w in re.split(r"[_\W]+", text.lower()) if w and w not in ("a", "an", "the", "two", "and")}


def _named_by_id(body: str, ids: list[str]) -> str:
    """The user's names for planned parts as their ids: "the mounting plate", "the plate" -> mounting_plate."""
    for oid in sorted(ids, key=len, reverse=True):
        body = re.sub(rf"(?<![\w]){re.escape(oid.replace('_', ' '))}s?(?![\w])", oid, body, flags=re.IGNORECASE)
    last: dict[str, list[str]] = {}
    for oid in ids:
        if "_" in oid:
            last.setdefault(oid.rsplit("_", 1)[1].lower(), []).append(oid)
    for word, owners in last.items():
        if len(owners) == 1 and word not in _NOT_NOUNS and word not in {i.lower() for i in ids}:
            body = re.sub(rf"\bthe {word}\b", f"the {owners[0]}", body, flags=re.IGNORECASE)
    return body


def _spec_sizes(body: str, recess: bool) -> dict[str, float] | None:
    """A box's sizes in the user's words: "180 long, 30 wide, 20 tall" = width, depth, height."""
    s: dict[str, float] = {}
    for n, w in _SIZE_WORD.findall(body):  # the first: "40 tall, ... tapering to 30 tall" is 40 tall
        s.setdefault(w.lower(), float(n))
    tall = s.get("tall", s.get("high", s.get("deep") if recess else None))
    across = [s[k] for k in ("wide", "thick", *(() if recess else ("deep",))) if k in s]
    if "long" in s and tall is not None and len(across) == 1:
        return {"width": s["long"], "height": tall, "depth": across[0]}
    if ("long" not in s and tall is not None and "wide" in s and "thick" in s
            and re.search(r"\bplate\b", body, re.IGNORECASE) and re.search(r"\b(left|right) end\b", body, re.IGNORECASE)):
        # "a thin upright plate at the left end, 80 tall, 60 wide, 5 thick": it faces along the part
        return {"width": s["thick"], "height": tall, "depth": s["wide"]}
    if recess and "long" in s and ("tall" in s or "high" in s) and "deep" in s:
        # "a pocket 100 long, 16 tall, 5 deep in the front of the arm": sunk into the front face
        return {"width": s["long"], "height": s.get("tall", s.get("high")), "depth": s["deep"]}
    if "long" not in s and tall is not None and "wide" in s and "thick" in s:
        return {"width": s["wide"], "height": tall, "depth": s["thick"]}  # "a half-round boss 40 wide, 20 tall"
    return None


_HALF_ROUND = re.compile(r"\bhalf[- ]?(?:round|disc|circle|cylinder|moon)\w*|\bsemi[- ]?circ\w*|\brounded top\b|"
                         r"\bD[- ]shaped?\b", re.IGNORECASE)
_ROUND_END = re.compile(r"\bround(?:ed)?\s+(?:\w+\s+)?(?:eyes?|ends?|tips?)\b|\beyes?\b|\bends? rounded\b",
                        re.IGNORECASE)
_TAPER = re.compile(r"\btaper\w*\b(?:[^.;]*?\bto\s+(\d+(?:\.\d+)?))?", re.IGNORECASE)
_STACKED = re.compile(r"\bstacked\b|\bone (?:above|over|on top of) the other\b|\babove each other\b", re.IGNORECASE)
_HALF_SHAPES = {"half_cylinder", "half_round", "half_disc", "half_disk", "semicylinder", "semi_cylinder",
                "semicircle", "d_shape"}


_EYE_SIZE = re.compile(r"\beyes?\b[^.;]*?(\d+(?:\.\d+)?)\s*(?:mm\s*)?(?:across|diameter|wide)\b|"
                       r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?(?:across|diameter) (?:round )?eyes?\b", re.IGNORECASE)


def _shape_words(body: str, where: str, height: float | None, unit: float = 0.0) -> dict[str, str]:
    """
    A box's shaping in the user's words: half-round (rounded top), rounded eyes / ends ("eyes 13 across": a
    boss that wide), tapering to N.
    """
    out: dict[str, str] = {}
    if _HALF_ROUND.search(body):
        out["rounded"] = "top"
    elif _ROUND_END.search(body):
        out["rounded"] = ("both" if re.search(r"\bboth ends\b", body, re.IGNORECASE)
                          else "left" if re.match(r"\s*left of\b", where, re.IGNORECASE) else "right")
    eye = _EYE_SIZE.search(body) if out.get("rounded") in ("right", "left", "both") else None
    if eye and unit:
        out["eye"] = _num_text(float(eye.group(1) or eye.group(2)) * unit)
    taper = _TAPER.search(body)
    if taper:
        share = float(taper.group(1)) / height if taper.group(1) and height else 0.6
        out["taper"] = _num_text(min(1.0, max(0.1, share)))
    roof, corner = _ROOF.search(body), _CORNER.search(body)
    if roof and unit and not out.get("rounded"):
        out["roof"] = _num_text(float(roof.group(1)) * unit)
    if corner and unit:
        out["corner"] = _num_text(float(corner.group(1) or corner.group(2)) * unit)
    return out


# "its roof 130 long" (a car's cabin: the windscreen and rear window slope in); "rounded corners 25"
_ROOF = re.compile(r"\b(?:roof|top edge|top face)\b[^.;]*?(\d+(?:\.\d+)?)\s*(?:mm\s*)?long\b", re.IGNORECASE)
_CORNER = re.compile(r"\brounded (?:corners?|edges?)(?: of)?\s+(\d+(?:\.\d+)?)|"
                     r"\b(?:corners?|edges?) rounded(?: to| by)?\s+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _spec_ends(body: str, a: str, b: str) -> str:
    """
    ", from top to bottom": the heights a joining bar's ends meet, from "running from the top of a down to the
    top of b". An end the words don't give ("the left side of the hub") takes the other end's height.
    """
    def at(oid: str) -> str | None:
        m = re.search(rf"\b(top|bottom|middle|centre|center)\s+of\s+(?:the\s+)?{re.escape(oid)}(?!\w)", body,
                      re.IGNORECASE)
        return None if not m else {"centre": "middle", "center": "middle"}.get(m[1].lower(), m[1].lower())

    ea, eb = at(a), at(b)
    if not (ea or eb):
        return ""
    return f", from {ea or eb} to {eb or ea}"


def _num_text(v: float) -> str:
    return f"{round(v, 6):g}"


def follow_spec(plan: str, text: str) -> str:
    """
    Where the request is a numbered spec ("6. Main arm: ... starting at the right side of the hub"), its
    own words for each planned part override the planner's. Qwen3-8B (live, an 11-item bracket spec) put
    the arm "on top of hub" 180 deep, both struts on top of the plate, and the second clevis lug "right
    of" the first. Reads only plain phrasings: on top of X [at its E end]; at the right side / end of X;
    from A to B / touching both (between); "N long, M wide, K tall"; "two ... with a G gap between them".
    """
    items: list[tuple[set[str], str, bool]] = []
    for m in _SPEC_ITEM.finditer(text or ""):
        label, colon, body = m.group(1).partition(":")
        if colon and body.strip() and len(label) <= 40:
            items.append((_words(label), body, True))
        else:
            items.append((_words(m.group(1)), m.group(1), False))
    if len(items) < 3:
        return plan
    lines = plan.splitlines()
    rows: list[tuple[int, list[str]]] = []
    for i, raw in enumerate(lines):
        m = _LINE.match(raw)
        cells = [c.strip() for c in m.group(2).split("|")] if m else []
        if len(cells) >= 4 and not _HOLE_ID.search(cells[0]) and cells[1].lower() not in ("hole", "cut"):
            rows.append((i, cells))
    ids = [c[0] for _, c in rows]
    first_of: dict[int, str] = {}  # item -> the first row drawn from it
    unit = 0.0  # plan number per spec number (1: the plan kept mm; 0.001: it went to metres), once sizes agree
    for i, cells in rows:
        oid, shape = cells[0], cells[1].lower()
        mine = _words(oid)
        found = [k for k, (w, _, labelled) in enumerate(items) if labelled and (mine <= w or w <= mine)]
        if not found:
            found = [k for k, (w, _, labelled) in enumerate(items) if not labelled and mine <= w]
        if len(found) != 1:
            continue
        k = found[0]
        body = _named_by_id(items[k][1], ids)
        others = sorted((o for o in ids if o != oid and re.search(rf"(?<!\w){o}(?!\w)", body)),
                        key=lambda o: re.search(rf"(?<!\w){o}(?!\w)", body).start())
        where = None
        top, side = _SPEC_ON_TOP.search(body), _SPEC_SIDE.search(body)
        half = shape != "box" and bool(_HALF_ROUND.search(body)) and shape not in ("hole", "cut")
        want = _spec_sizes(body, bool(_RECESS.search(oid))) if shape == "box" or half else None
        p = _params(cells[2])
        try:
            have = [float(p[key]) for key in ("width", "height", "depth")]
        except (KeyError, ValueError):
            have = None
        if want and half and unit:
            # "Lobe: a half-round boss 40 wide, 20 tall, 20 thick" planned as a cylinder: a box, rounded on top
            shape, cells[1], p = "box", "box", {key: _num_text(v * unit) for key, v in want.items()}
        elif want and have:
            f = sum(have) / sum(want.values())
            spec = sorted(v * f for v in want.values())
            if all(abs(a - b) <= 0.02 * max(a, b) for a, b in zip(sorted(have), spec)):
                unit = f
            elif unit:
                # Qwen3-8B (live): "A pocket 120 long, 18 wide, 8 deep" planned as 18 x 12 x 8: the spec's own sizes
                f = unit
            else:
                f = 0.0
            if f:
                p.update({key: _num_text(v * f) for key, v in want.items()})
        if shape == "box" and not _RECESS.search(oid):
            p.update(_shape_words(body, cells[3], (want or {}).get("height"), unit))
        if shape == "box":
            cells[2] = " ".join(f"{key} {v}" for key, v in p.items())
        recess = bool(_RECESS.search(oid) or _RECESS.search(shape))
        # "a pocket in the front of the cabin (front_window), and the same in the back of the cabin": the face
        # the row's own name says, else the first named
        faces = [f for f in _SPEC_FACE.finditer(body) if f.group(2) in ids]
        face = next((f for f in faces if f.group(1).lower() in mine), faces[0] if faces else None)
        if k in first_of:
            gap = _SPEC_GAP.search(body)
            planned = re.search(r"\bgap\s+([\d.]+)", cells[3])
            beside = "on top of" if _STACKED.search(body) else "in front of"  # "stacked one above the other"
            if planned:
                where = f"{beside} {first_of[k]}, gap {planned.group(1)}"
            elif gap and unit:
                # Qwen3-8B (live): both lugs planned "right of main_arm", no gap: drawn one inside the other.
                where = f"{beside} {first_of[k]}, gap {_num_text(float(gap.group(1) or gap.group(2)) * unit)}"
        if where:
            pass
        elif len(others) >= 2 and _SPEC_JOINS.search(body):
            where = f"between {others[0]} and {others[1]}" + _spec_ends(body, others[0], others[1])
        elif face and recess:
            where = f"{_BESIDE[face.group(1).lower()]} {face.group(2)}"
        elif top and top.group(1) in ids and top.group(1) != oid:
            where = f"on top of {top.group(1)}" + (f" at its {top.group(2).lower()} end" if top.group(2) else "")
        elif side and side.group(2) in ids and side.group(2) != oid:
            where = f"{_BESIDE[side.group(1).lower()]} {side.group(2)}"
        first_of.setdefault(k, oid)
        if where:
            cells[3] = where
        thick = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?thick\b", body)
        if re.search(r"web|gusset", oid, re.IGNORECASE) and thick and unit:
            # Qwen3-8B (live): "Web: a plate 8 thick ..." planned "width 20 height 15 depth 5"
            cells[2] = f"thickness {_num_text(float(thick.group(1)) * unit)}"
            count = re.search(r"\b(\d)\s+(?:\w+\s+)?(?:windows|openings|cut-?outs|holes)\b", body, re.IGNORECASE)
            if count:
                cells[2] += f" windows {count.group(1)}"
        lines[i] = f"{_LINE.match(lines[i]).group(1)}. " + " | ".join(cells)
    return "\n".join(lines)


def _mentions(where: str, oid: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(oid)}(?![\w])", where, re.IGNORECASE) is not None


def clean_plan(plan: str) -> str:
    """
    - an object listed twice under one id is one object: the later line's shape and params win (it is
      the correction), its "where" too unless that names the object itself ("on top of pouring_cup");
    - numbered steps on what is drawn ("8. merge everything") become "after:" lines at the end;
    - "at the front end of X" (beside an object, not a pipe's open end) becomes "in front of X".
    Lines it does not understand are kept as they are.
    """
    # an object: [id, shape, params, where, *rest]; a numbered line it can't read: str; other text: (str,)
    rows: list[list[str] | str | tuple[str]] = []
    by_id: dict[str, list[str]] = {}
    after: list[str] = []
    for raw in plan.splitlines():
        m = _LINE.match(raw)
        if _AFTER.match(raw):
            after.append(raw.strip())
            continue
        if not m:
            if raw.strip():
                rows.append((raw.rstrip(),))
            continue
        body = m.group(2).strip()
        if _AFTER.match(body):
            # "13. after: merge everything" (Qwen3-8B, live): a step, not an object; it was kept as one and the
            # merge step then added again.
            after.append(body)
            continue
        cells = [c.strip() for c in body.split("|")]
        if len(cells) < 4:
            if _STEP_WORDS.match(body):
                after.append(f"after: {body}")
            else:
                rows.append(body)
            continue
        oid, shape, params, where, *rest = cells
        end = _AT_END_OF.match(where)
        if end:
            where = f"{_BESIDE[end.group(1).lower()]} {end.group(2)}{end.group(3)}"
        where = _reworded(where, by_id)
        both = _IN_BOTH.match(where)
        if both and (_HOLE_ID.search(oid) or shape.lower() in ("hole", "cut", "cylinder")):
            # "hole1 | hole | diameter 10 | in lug1 and lug2" (Qwen3-8B, live): one hole in each.
            for ref in (both.group(1), both.group(2)):
                row = [f"{oid}_{ref}", shape, params, f"in {ref}{both.group(3)}", *rest]
                by_id[row[0].lower()] = row
                rows.append(row)
            continue
        on = _ON_AT_END.match(where)
        if on:
            # "on the main_arm at its right end" (Qwen3-8B, live): resting on it, as "on top of" says.
            where = f"on top of {on.group(1)} at its {on.group(2).lower()} end"
        tail = _AT_THE_END.match(where)
        if tail and (ref := by_id.get(tail.group(1).lower())) and ref[1].lower() not in _PORTED:
            # Qwen3-4B (live): lugs "at the end of arm", a box; the engine refused both.
            where = f"right of {tail.group(1)}{tail.group(2)}"
        if shape.lower() == "rectangle" and "height" in _params(params):
            shape = "box"  # Qwen3-4B (live): "an upright plate" as a rectangle with a height: flat on the ground
        key = oid.lower()
        if key in by_id and not key.startswith("hole in"):
            prev = by_id[key]
            merged = {**_params(prev[2]), **_params(params)}
            prev[1] = shape or prev[1]
            prev[2] = " ".join(f"{k} {v}" for k, v in merged.items())
            if where and not _mentions(where, oid):
                prev[3] = where
            continue
        row = [oid, shape, params, where, *rest]
        by_id[key] = row
        rows.append(row)

    out, n = [], 0
    for row in rows:
        if isinstance(row, tuple):
            out.append(row[0])
            continue
        n += 1
        out.append(f"{n}. " + (" | ".join(row).replace("|  |", "| |") if isinstance(row, list) else row))
    return "\n".join(out + after)
