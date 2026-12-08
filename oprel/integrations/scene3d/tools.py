"""
The scene_* tools. Every change is compiled before it is saved, so a bad call changes nothing
and the model gets a list of what to fix. Results are compact: ids, exact bounds, warnings.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from typing import Any

import numpy as np

from oprel.integrations.scene3d import store
from oprel.integrations.scene3d.plan import plan_rows, where_to_placement
from oprel.integrations.scene3d.repair import repair
from oprel.integrations.scene3d.engine import CompiledScene, SceneError, compile_scene
from oprel.integrations.scene3d.engine.compiler import CompiledObject
from oprel.integrations.scene3d.engine.frame import vec3
from oprel.integrations.scene3d.engine.registry import MAX_LEN, all_shapes, get_shape
from oprel.integrations.scene3d.engine import intent, organic
from oprel.integrations.scene3d.engine.shapes.primitives import box_eyes
from oprel.integrations.scene3d.engine.cuts import CUTTERS, THROUGH
from oprel.integrations.scene3d.engine.schema import PORT_SIDES, lean, object_schema, update_schema
from oprel.integrations.scene3d.engine.shapes import parts
from oprel.integrations.scene3d.engine.shapes.paths import PORTED
from oprel.tools.base import Tool, ToolContext, ToolError
from oprel.tools.validation import ToolArgumentError

MAX_OBJECTS_PER_CALL = 60
MAX_LISTED = 60  # objects described in one result (keeps it under the executor's size cap)
REMOVABLE = ["placement", "position", "rotation", "pattern", "cuts", "merge", "parent", "color", "opacity", "label"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _conversation(ctx: ToolContext) -> str:
    if not ctx.conversation_id:
        raise ToolError("The 3D scene needs a conversation to store the drawing in.")
    return ctx.conversation_id


def _round(v: np.ndarray) -> list[float]:
    return [round(float(x), 4) + 0.0 for x in v]  # + 0.0 turns -0.0 into 0.0


def _describe(co: CompiledObject, *, with_params: bool = False) -> dict[str, Any]:
    lo, hi = co.bbox
    d: dict[str, Any] = {"id": co.id, "shape": co.spec["shape"], "min": _round(lo), "max": _round(hi),
                         "size": _round(hi - lo)}
    if co.spec.get("parent"):
        d["parent"] = co.spec["parent"]
    if len(co.instances) > 1:
        d["copies"] = len(co.instances)
    if with_params:
        if co.spec.get("params"):
            d["params"] = co.spec["params"]
        d["position"] = _round(co.position)
        for key in ("rotation", "placement", "pattern", "color", "label"):
            if co.spec.get(key):
                d[key] = co.spec[key]
    return d


def _summary(verb: str, items: list[dict[str, Any]]) -> str:
    names = [f"{o['shape']} '{o['id']}'" for o in items[:8]]
    more = f" and {len(items) - 8} more" if len(items) > 8 else ""
    return f"{verb} {', '.join(names)}{more}" if names else f"{verb} nothing"


def _clean_id(raw: Any) -> str:
    text = re.sub(r"\s+", "_", str(raw or "").strip())
    return text.replace("#", "")[:64]


async def _compile(objects: list[dict[str, Any]]) -> CompiledScene:
    try:
        # CPU-bound: keep it off the event loop.
        return await asyncio.to_thread(compile_scene, objects)
    except SceneError as exc:
        raise ToolError("Nothing was changed. Fix these and call again: " + " | ".join(exc.errors)) from exc


async def _compile_and_repair(objects: list[dict[str, Any]]) -> tuple[CompiledScene, list[str]]:
    """Compile, apply the deterministic fixes in repair.py (editing `objects`), recompile."""
    dropped: dict[str, list[float]] = {}
    for o in objects:
        if o.get("placement") and "position" in o:
            # Placement decides where it goes; warning about the unused position cost Qwen3-8B a whole
            # extra round per draw ("both position and placement were given") at 4k context.
            dropped[o["id"]] = list(vec3(o.pop("position")))
    compiled = await _compile(objects)
    notes: list[str] = _gap_slips(objects, compiled, dropped)
    if notes:
        compiled = await _compile(objects)
    for _ in range(3):  # fitting legs can expose a gap, which the next round closes
        fixes = repair(objects, compiled)
        if not fixes:
            break
        notes += fixes
        compiled = await _compile(objects)
    return compiled, notes


_SIDE_AXES = {"left": (0, 0), "right": (0, 1), "back": (2, 0), "front": (2, 1), "bottom": (1, 0), "top": (1, 1)}


def _gap_slips(objects: list[dict[str, Any]], scene: CompiledScene, dropped: dict[str, list[float]]) -> list[str]:
    """
    A gap in a placement whose (dropped) position sits right on the face it is placed against: the
    position says "touching", so the gap was a slip. Seen with Qwen3-8B: an ingate "at the middle of
    the casting's right end" with position x = 0.1 (the casting's right face) and gap 0.1.
    """
    notes: list[str] = []
    for o in objects:
        pl = o.get("placement") or {}
        ref = scene.objects.get(pl.get("relative_to", ""))
        if o["id"] not in dropped or not pl.get("gap") or pl.get("side") not in _SIDE_AXES or ref is None:
            continue
        if o.get("parent") != ref.spec.get("parent"):
            continue  # positions in a different frame
        axis, hi = _SIDE_AXES[pl["side"]]
        face = ref.bbox[1 if hi else 0][axis]
        if abs(dropped[o["id"]][axis] - face) <= 0.002:
            notes.append(f"'{o['id']}' touches '{ref.id}' (its position was on that face; gap {pl['gap']:g} dropped).")
            pl.pop("gap")
    return notes


def _result(version: int, scene: CompiledScene, touched: list[str], verb: str) -> dict[str, Any]:
    described = [_describe(scene.objects[i]) for i in touched if i in scene.objects][:MAX_LISTED]
    return {
        "scene_version": version,
        "summary": _summary(verb, described),
        "objects": described,
        "total_objects": len(scene.objects),
        "warnings": scene.warnings,
    }


def _descendants(ids: set[str], objects: list[dict[str, Any]]) -> set[str]:
    out = set(ids)
    changed = True
    while changed:
        changed = False
        for o in objects:
            if o["id"] not in out and o.get("parent") in out:
                out.add(o["id"])
                changed = True
    return out


# Standard parts read their own millimetres (an M10 bolt "length": 50 is 50 mm).
_MM_SELF = {"bolt", "nut", "washer", "gear", "flange"}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _length_keys(shape: Any) -> set[str]:
    sd = get_shape(str(shape or "").lower())
    return {k for k, s in sd.params.items() if s.get("type") == "number" and s.get("maximum") == MAX_LEN} if sd else set()


def _sizes(obj: dict[str, Any], shape: Any) -> list[float]:
    """The lengths an object (and its cuts) is given in its params."""
    out: list[float] = []
    for s, p in [(shape, obj.get("params"))] + [(c.get("shape"), c.get("params")) for c in obj.get("cuts") or []
                                                 if isinstance(c, dict)]:
        if s in _MM_SELF or not isinstance(p, dict):
            continue
        keys = _length_keys(s)
        out += [float(v) for k, v in p.items() if k in keys and _num(v)]
    return out


def _millimetres(objs: list[Any], existing: list[dict[str, Any]], shape_of: Any) -> list[str]:
    """
    Sizes in millimetres on a scene in metres. Seen with Qwen3-8B, "bracket, mm": "width": 60,
    "depth": 180, a 180 m arm. Read a call as mm when its sizes are big numbers (largest 20 or
    more, none under 1: a 25 m floor 0.2 m thick is metres) on a scene that isn't drawn in big
    numbers, or all 2 or more and
    50 times the biggest thing already drawn (a 10 mm hole in a 0.18 m arm). Positions, offsets,
    gaps and steps over 1 go with them; under 1 they were metres already.
    """
    objs = [o for o in objs if isinstance(o, dict)]
    vals = [v for o in objs for v in _sizes(o, shape_of(o))]
    have = [v for o in existing for v in _sizes(o, o.get("shape"))]
    if not vals or (have and max(have) >= 20):
        return []
    big = max(vals) >= 20 and min(vals) >= 1
    beside = bool(have) and min(vals) >= 2 and max(vals) >= 50 * max(have)
    if not (big or beside):
        return []

    def mm(v: Any) -> Any:
        if _num(v):
            return round(v / 1000, 6)
        return [mm(x) for x in v] if isinstance(v, list) else v

    def far(v: Any) -> bool:
        flat = v if isinstance(v, list) else [v]
        flat = [x for y in flat for x in (y if isinstance(y, list) else [y])]
        return any(_num(x) and abs(x) > 1 for x in flat)

    def scale(o: dict[str, Any], shape: Any) -> None:
        p = o.get("params")
        if isinstance(p, dict) and shape not in _MM_SELF:
            sd = get_shape(str(shape or "").lower())
            keys = _length_keys(shape)
            for k, v in list(p.items()):
                if k in keys and _num(v):
                    p[k] = mm(v)
                elif sd and (sd.params.get(k) or {}).get("type") == "array" and far(v):
                    p[k] = mm(v)  # outline points, paths, profiles
        if far(o.get("position")):
            o["position"] = mm(o["position"])
        for key, fields in (("placement", ("offset", "gap")), ("pattern", ("step", "spacing", "radius", "gap"))):
            d = o.get(key)
            if isinstance(d, dict):
                for f in fields:
                    if far(d.get(f)):
                        d[f] = mm(d[f])

    for o in objs:
        scale(o, shape_of(o))
        for c in o.get("cuts") or []:
            if isinstance(c, dict):
                scale(c, c.get("shape"))
    top = max(vals)
    return [f"Read the sizes as millimetres ({top:g} = {top / 1000:g} m): the scene is in metres."]


def _follow_plan(new: list[Any], plan: str | None, taken: set[str]) -> list[str]:
    """
    What a small model drops between the plan and its call. Live with Qwen3-4B (bracket, ten-line
    plan): no ids at all while placing against the plan's ("relative_to": "bracket_plate"), so
    nine of ten were refused; and "gap": 0.1 on every placement, from the hint's example, where
    the plan gave none. Objects without an id take the id of the plan line at their place in the
    call when the shapes agree; a gap the plan line doesn't give is left out.
    """
    rows = plan_rows(plan)
    if not rows:
        return []
    notes: list[str] = []
    named, fixed = [], []
    for obj, (pid, shape, _, where) in zip(new, rows):
        if not isinstance(obj, dict):
            continue
        same = {"shape": shape}
        intent.normalize_shape(same)
        pid = _clean_id(pid)
        if not obj.get("id") and pid and pid not in taken and str(obj.get("shape", "")).lower() == str(same["shape"]).lower():
            obj["id"] = pid
            taken.add(pid)
            named.append(pid)
        pl = obj.get("placement")
        planned = where_to_placement(where) if obj.get("id") == pid else None
        unref = isinstance(pl, dict) and not (pl.get("relative_to") or pl.get("between"))
        if obj.get("id") == pid and not planned and unref:
            obj.pop("placement")  # "on the ground at x, z": its position says where
            continue
        if planned and (unref or not isinstance(pl, dict)):
            # Qwen3-8B (live, a twelve-line bracket plan): every placement sent as {"side": "top", "align":
            # "right"} with no object, so all were dropped and the parts stood at made-up positions.
            obj["placement"] = planned
            obj.pop("position", None)
            fixed.append(pid)
            continue
        if obj.get("id") == pid and isinstance(pl, dict) and pl.get("gap") and "gap" not in where.lower():
            pl.pop("gap")
            notes.append(f"Left out the gap on '{pid}': the plan puts it right against "
                         f"'{pl.get('relative_to') or 'its neighbour'}'.")
    if named:
        notes.insert(0, f"Named the objects after the plan: {', '.join(repr(n) for n in named)}.")
    if fixed:
        notes.append(f"Placed {', '.join(repr(f) for f in fixed)} as the plan says (their placements named no object).")
    return notes


_PLAN_MERGE = re.compile(r"^\s*after\s*:.*\b(merge|fuse|combine|weld|one solid)", re.IGNORECASE | re.MULTILINE)


def _merge_as_planned(new: list[Any], plan: str | None, existing: list[dict[str, Any]], taken: set[str]) -> list[str]:
    """
    The plan's "after: merge everything into one solid", done with the drawing: live with Qwen3-4B
    and Qwen3-8B at 4k the first call fills the context, so the merge step never came. The call's
    one group becomes the merged group; with none, a merged group "part" takes everything.
    """
    if not _PLAN_MERGE.search(plan or "") or any(o.get("shape") == "group" and o.get("merge") for o in existing):
        return []
    objs = [o for o in new if isinstance(o, dict)]
    if any(str(o.get("shape", "")).lower() == "group" and o.get("merge") for o in objs):
        return []
    # "merge everything into one smooth solid" (a topology-optimised / organic request): blended, not creased
    line = _PLAN_MERGE.search(plan)
    smooth = ({"params": {"smooth": True}} if _SMOOTH_WORDS.search(plan[line.start():].split("\n", 1)[0].strip())
              else {})
    groups = [o for o in objs if str(o.get("shape", "")).lower() == "group"]
    if len(groups) == 1:
        groups[0]["merge"] = True
        if smooth:
            groups[0]["params"] = {**(groups[0].get("params") or {}), "smooth": True}
        return [f"Made group '{groups[0].get('id')}' one solid, as the plan says."]
    if groups:
        return []
    gid, n = "part", 1
    while gid in taken:
        n += 1
        gid = f"part{n}"
    taken.add(gid)
    new.insert(0, {"id": gid, "shape": "group", "merge": True, **smooth})
    # "after: merge body cabin into one solid" (a car, Qwen3-8B live): only those; everything merged took the
    # wheels and lamps in too, and the loose wheels made it "3 separate bodies".
    words = set(re.findall(r"\w+", plan[line.start():].split("\n", 1)[0].lower()))
    parts = [o for o in objs if o.get("id") and str(o.get("id")).lower() != gid and str(o.get("shape", "")).lower() != "group"]
    named = [o for o in parts if _clean_id(o.get("id")).lower() in words and not o.get("parent")]
    if len(named) >= 2 and len(named) < len(parts):
        for o in named:
            o["parent"] = gid
        return [f"Merged {', '.join(repr(_clean_id(o['id'])) for o in named)} into one solid '{gid}', as the plan says; "
                f"the rest stay separate parts."]
    return [f"Merged the drawing into one solid '{gid}', as the plan says."]


_SMOOTH_WORDS = re.compile(r"smooth|organic|topolog|fillet|blend", re.IGNORECASE)


def _smooth_radii(objects: list[dict[str, Any]]) -> list[str]:
    """
    "smooth": true on a group (from a plan's "merge everything into one smooth solid", or the model's own):
    fillets as wide as its parts' typical thinnest size, the median, so a 5 mm plate among 20 mm bars
    doesn't decide it. Smooth only means something merged, so the group is merged too.
    """
    notes = []
    for g in objects:
        p = g.get("params") if isinstance(g.get("params"), dict) else {}
        if g.get("shape") != "group" or "smooth" not in p or (_num(p["smooth"]) and p["smooth"] > 0):
            continue
        if p["smooth"] in (False, 0, None):
            p.pop("smooth")
            continue
        kids, frontier = [], [g["id"]]
        while frontier:
            node = frontier.pop()
            found = [o for o in objects if o.get("parent") == node]
            kids += found
            frontier += [o["id"] for o in found]
        sizes = []
        for o in kids:
            sd = get_shape(str(o.get("shape")))
            if o.get("shape") in ("box", "cylinder", "sphere") and sd is not None:  # a web's thickness isn't a bar's
                try:
                    sizes.append(organic.thinnest(o["shape"], sd.validate(dict(o.get("params") or {}))))
                except (ToolArgumentError, KeyError, TypeError, ValueError):
                    continue
        if not sizes:
            p.pop("smooth")
            continue
        p["smooth"] = round(float(np.median(sizes)), 4)
        g["merge"] = True
        notes.append(f"Blended '{g['id']}' into one smooth solid: fillets {p['smooth'] * 1000:.0f} mm wide where its "
                     f"parts meet (\"smooth\" on '{g['id']}' sets the width).")
    return notes


def _end_of_a_block(objs: list[dict[str, Any]]) -> list[str]:
    """
    Side "end" against something with no open end (a box arm: Qwen3-4B, lugs "at the end of arm"):
    the far end along its long way, right (+X) or front (+Z).
    """
    by_id = {o.get("id"): o for o in objs}
    notes = []
    for o in objs:
        pl = o.get("placement")
        ref = by_id.get(pl.get("relative_to")) if isinstance(pl, dict) and pl.get("side") == "end" else None
        if ref is None or ref.get("shape") in PORTED:
            continue
        p = ref.get("params") if isinstance(ref.get("params"), dict) else {}
        w, d = p.get("width", p.get("length", 0)), p.get("depth", 0)
        pl["side"] = "front" if _num(d) and _num(w) and d > w else "right"
        notes.append(f"Put '{o['id']}' {pl['side']} of '{ref['id']}' ('{ref['id']}' has no open end to join).")
    return notes


def _single_pattern(obj: dict[str, Any]) -> None:
    """A pattern of one copy is no pattern (Qwen3-8B put "count": 1 on every part of a bracket)."""
    for o in [obj] + [c for c in obj.get("cuts") or [] if isinstance(c, dict)]:
        pat = o.get("pattern")
        if isinstance(pat, dict) and pat.get("count") == 1 and pat.get("rows", 1) == 1:
            o.pop("pattern")


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

async def add_objects(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    conv = _conversation(ctx)
    new = args.get("objects") or []
    if not new:
        raise ToolError("'objects' is empty: give at least one object to add.")
    if len(new) > MAX_OBJECTS_PER_CALL:
        raise ToolError(f"{len(new)} objects in one call; the limit is {MAX_OBJECTS_PER_CALL}. Use patterns for repeats.")
    scene = store.get_scene(conv)
    existing = copy.deepcopy(scene["objects"])
    by_id = {o["id"]: o for o in existing}
    taken = set(by_id)

    # An object listed again with its existing id is an update, not a copy: models re-list
    # what is there to move it ("put the vase on the table") and then fumble the id error.
    added, updated, unchanged, edit_warnings = [], [], [], []
    word_notes: list[str] = []
    new = copy.deepcopy(new)
    for obj in new:
        if isinstance(obj, dict):
            note = intent.removal_to_hole(obj) or intent.normalize_shape(obj)
            if note:
                word_notes.append(note)
            _single_pattern(obj)
    word_notes += _follow_plan(new, ctx.plan, taken)
    word_notes += _merge_as_planned(new, ctx.plan, existing, taken)
    relisted = {_clean_id(o.get("id")) for o in new if isinstance(o, dict)}
    word_notes += _millimetres(new, [o for o in existing if o["id"] not in relisted],
                               lambda o: str(o.get("shape") or by_id.get(_clean_id(o.get("id")), {}).get("shape") or "").lower())
    for obj in new:
        oid = _clean_id(obj.get("id"))
        if oid in by_id:
            if obj.get("shape") and str(obj["shape"]).lower() != by_id[oid].get("shape"):
                raise ToolError(f"id '{oid}' is already a {by_id[oid].get('shape')}. Pick a new id for the "
                                f"{obj['shape']}, or delete '{oid}' first.")
            obj.pop("shape", None)
            _edit(by_id[oid], obj, unchanged, edit_warnings)
            updated.append(oid)
            continue
        twin = _same_spot_twin(obj, existing)
        if twin is not None:
            # Seen with Qwen3-8B: "make the bottom bigger" sent as a new vase on the old one's spot.
            obj.pop("shape", None)
            obj.pop("id", None)
            _edit(twin, obj, unchanged, edit_warnings)
            updated.append(twin["id"])
            continue
        obj["id"] = oid
        if oid:
            taken.add(oid)
        added.append(obj)
    for obj in added:
        obj["_unnamed"] = not obj["id"]
        if not obj["id"]:
            # Models often skip ids and then refer to "the table": name it after its shape.
            base = _clean_id(str(obj.get("shape") or "object").lower()) or "object"
            oid, n = base, 1
            while oid in taken:
                n += 1
                oid = f"{base}{n}"
            obj["id"] = oid
            taken.add(oid)

    for obj in added:
        if isinstance(obj.get("label"), str) and len(obj["label"]) > 80:
            obj["label"] = obj["label"][:80]  # a long label refused the whole call (Qwen3-8B)
        if str(obj.get("shape", "")).lower() == "group" and obj.get("cuts"):
            # Refusing it cascaded into "parent ... does not exist" for everything put in it.
            obj.pop("cuts")
            word_notes.append(f"Left out the cuts on group '{obj['id']}': a group has no shape of its own (put "
                              f"holes on one of its parts).")
        pl = obj.get("placement")
        if isinstance(pl, dict) and not pl.get("relative_to") and not pl.get("between"):
            # Qwen3-8B sent {"side": "left", "align": "left"} with nothing to be left of, and resent it five
            # times as each call was refused. Without an object to place against it means nothing.
            obj.pop("placement")
            word_notes.append(f"Left out '{obj['id']}''s placement: it named no object to place it against.")
            continue
        if isinstance(pl, dict) and pl.get("relative_to") == obj["id"] and not pl.get("between"):
            # Qwen3-8B placed an L bracket relative to itself; refusing it dropped the screws on it too.
            obj.pop("placement")
            word_notes.append(f"Left out '{obj['id']}''s placement: it was relative to itself.")
    word_notes += _end_of_a_block(existing + added)
    wrap_notes = word_notes + await _holes_to_cuts(added, existing, updated)
    for obj in added:
        obj.pop("_hole", None)
        obj.pop("_pocket", None)
    wrap_notes += (_fit_parts(added, existing) + _handles_from_cuts(added, taken)
                   + _wrap_merged_shapes(added, taken, existing, [by_id[u] for u in updated]))
    changed = added + [by_id[u] for u in updated]
    notes = wrap_notes + (_chain_references(added) + _join_runs(added, edit_warnings) + _resolve_references(changed, existing + added) + _adopt_orphans(added, existing)
             + _fill_merge_groups(added, existing) + _smooth_radii(existing + added))
    if updated:
        notes.insert(0, f"{', '.join(repr(u) for u in updated)} {'was' if len(updated) == 1 else 'were'} "
                        f"already there, so {'it was' if len(updated) == 1 else 'they were'} updated "
                        f"instead of adding a copy.")
    before = list(added)
    added, dropped = await _drop_broken(existing, added)
    gone = {o["id"] for o in before} - {o["id"] for o in added}
    if gone:
        # A group whose parts were all left out (a merged wrapper round a broken shape) is empty now.
        empty = {g["id"] for g in added if g.get("shape") == "group"
                 and (kids := [o for o in before if o.get("parent") == g["id"]]) and all(k["id"] in gone for k in kids)}
        added = [o for o in added if o["id"] not in empty]
    objects = existing + added
    try:
        compiled, fixes = await _compile_and_repair(objects)
    except ToolError as exc:
        raise ToolError(f"{exc} (ids in the scene: {', '.join(o['id'] for o in objects)})") from exc
    notes += fixes
    edit_warnings += dropped
    version = store.save_scene(conv, objects)
    result = _result(version, compiled, [o["id"] for o in added] + updated, "Added" if added else "Updated")
    if notes:
        result["notes"] = notes
    result["warnings"] = (_unchanged_warnings(unchanged) + edit_warnings
                          + _hole_like_warnings(added, compiled) + result["warnings"])
    return result


_REF_ID = re.compile(r"^'([^']+)'")
# The size a cut leaves out to go right through along each axis (cuts.THROUGH, per direction).
_THROUGH_AXIS = {"box": {0: "width", 1: "height", 2: "depth"}, "cylinder": {1: "height"}, "extrude": {1: "thickness"}}
# Things that are taken away, not added: an object named like this that overlaps another is a cut.
_OPENING_WORDS = re.compile(r"hole|slot|opening|cut.?out|recess|pocket|groove|bore|sink|window|doorway|vent|notch",
                            re.IGNORECASE)


def _references(obj: dict[str, Any]) -> set[str]:
    pl = obj.get("placement") if isinstance(obj.get("placement"), dict) else {}
    refs = {obj.get("parent"), pl.get("relative_to"), (obj.get("pattern") or {}).get("relative_to")}
    refs |= set(pl.get("between") or [])
    return {r for r in refs if isinstance(r, str)}


async def _drop_broken(existing: list[dict[str, Any]], added: list[dict[str, Any]]) -> tuple[list, list[str]]:
    """
    Draw what can be drawn. One broken object used to reject the whole call; the model then tried
    to update objects that were never saved ("no object with id ...") and lost most of its rounds
    (seen with Qwen3-8B, a kitchen counter with a sink, a vase and a mug). Leave out the new
    objects the engine names in its errors (and those that hang on them), and say so; errors that
    belong to no new object still reject the call.
    """
    left, notes = list(added), []
    for _ in range(len(added)):
        try:
            await asyncio.to_thread(compile_scene, existing + left)
            return left, notes
        except SceneError as exc:
            new_ids = {o["id"] for o in left}
            bad: dict[str, str] = {}
            for err in exc.errors:
                m = _REF_ID.match(err)
                if m and m.group(1) in new_ids:
                    bad.setdefault(m.group(1), err)
            if not bad or len(bad) == len(left) or any(not _REF_ID.match(e) for e in exc.errors):
                return left, notes  # nothing to keep apart: the normal error path reports it all
            gone = set(bad)
            changed = True
            while changed:  # and whatever hangs on them
                changed = False
                for o in left:
                    hangs = _references(o) & gone
                    if o["id"] not in gone and hangs:
                        bad[o["id"]] = f"'{o['id']}' needs '{next(iter(hangs))}', which was not added"
                        gone.add(o["id"])
                        changed = True
            left = [o for o in left if o["id"] not in gone]
            notes += [f"NOT ADDED: {err}. Fix it and add it again; the rest was drawn." for err in bad.values()]
    return left, notes


async def _holes_to_cuts(added: list[dict[str, Any]], existing: list[dict[str, Any]],
                         updated: list[str]) -> list[str]:
    """
    A hole drawn as an object ("sink_hole": a cylinder, sometimes cut away from itself or merged)
    is a cut in the object it goes into. Seen with Qwen3-8B: a counter's sink as its own cylinder
    whose cuts removed all of it, rejected three times. Any shape a cut can be, named like an
    opening (hole, slot, opening, cutout, recess, sink, window...), that overlaps another object:
    it becomes a cut of that object at the same place, right through if it spans it top to bottom.
    """
    holes = [o for o in added if o.get("shape") in CUTTERS and not o.get("pattern")
             and (o.pop("_hole", False) or _OPENING_WORDS.search(f"{o.get('id', '')} {o.get('label', '')}"))]
    if not holes:
        return []
    hole_ids = {o["id"] for o in holes}
    # A hole with no height (no box size) means right through: a stand-in size to lay the scene out.
    open_ended = {o["id"] for o in holes if any(k not in (o.get("params") or {}) for k in THROUGH.get(o["shape"], ()))}

    def stand_in(o: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in o.items() if k not in ("cuts", "merge") and not k.startswith("_")}
        out["params"] = {**{k: 0.01 for k in THROUGH.get(o["shape"], ())}, **(o.get("params") or {})}
        return out

    def unflagged(o: dict[str, Any]) -> dict[str, Any]:
        # "merge" on a part is moved onto a group later; here it only fails the trial compile.
        if o.get("merge") and str(o.get("shape", "")).lower() != "group":
            return {k: v for k, v in o.items() if k != "merge"}
        return o

    trial = [stand_in(o) if o["id"] in hole_ids else unflagged(o) for o in existing + added]
    scene = None
    for _ in range(3):
        try:
            scene = await asyncio.to_thread(compile_scene, trial)
            break
        except SceneError as exc:
            # One broken part (Qwen3-4B: a beam given a depth) must not keep every hole a solid: lay
            # out the rest without it and what hangs on it (_drop_broken reports it).
            bad = {m.group(1) for e in exc.errors if (m := _REF_ID.match(e))} - hole_ids
            if not bad:
                break
            bad = _descendants(bad, trial)
            hangs = True
            while hangs:
                more = {o["id"] for o in trial if o["id"] not in bad and _references(o) & bad}
                bad |= more
                hangs = bool(more)
            trial = [o for o in trial if o["id"] not in bad]
    if scene is None:
        return []  # can't tell where things are: the errors and warnings will speak about it
    notes: list[str] = []
    every = {o["id"]: o for o in existing + added}
    for hole in holes:
        co = scene.objects.get(hole["id"])
        if co is None or co.built is None or any(vec3(hole.get("rotation"))):
            continue
        hlo, hhi = co.bbox
        # A touch is no overlap (a hole "right of lug1" meets its face to rounding): it then goes in
        # the middle of what it names, not half outside on the face.
        best, best_overlap = None, 1e-3 * float(np.prod(hhi - hlo))
        for oid, other in scene.objects.items():
            if oid in hole_ids or other.built is None or len(other.instances) != 1:
                continue
            olo, ohi = other.bbox
            overlap = float(np.prod(np.clip(np.minimum(hhi, ohi) - np.maximum(hlo, olo), 0, None)))
            if overlap > best_overlap:
                best, best_overlap = oid, overlap
        named = _named_host(hole, scene)
        if best is None and named is None:
            continue
        if best is None or (named is not None and (named != best or hole["id"] in open_ended)):
            # Not overlapping what it names (Qwen3-8B put "sink_hole" "left" of the counter): it is a
            # hole in the object it names, at that object's middle (plus any sideways offset).
            best = named
            hlo, hhi = _hole_in(hole, scene.objects[best], hhi - hlo)
        host_co, host = scene.objects[best], every[best]
        olo, ohi = host_co.bbox
        local = np.linalg.inv(host_co.instances[0]) @ np.append((hlo + hhi) / 2, 1.0)
        params = dict(hole.get("params") or {})
        # Spanning the host along an axis (a sink top to bottom, a window front to back): leave that
        # size out, and the cut goes right through that way.
        spans = [a for a in range(3) if hlo[a] <= olo[a] + 1e-3 and hhi[a] >= ohi[a] - 1e-3]
        through = False
        for a in spans:
            size = _THROUGH_AXIS.get(hole["shape"], {}).get(a)
            if size and size in params:
                params.pop(size)
                through = True
        cut = {"shape": hole["shape"], "params": params, "position": [round(float(x), 4) for x in local[:3]]}
        if 1 not in spans and hhi[1] >= ohi[1] - 1e-6 and hlo[1] > olo[1] + 1e-6:
            cut["side"] = "top"  # a pocket down from the top: it opens there on purpose
        elif 2 not in spans and _sunk(hole):
            if hhi[2] >= ohi[2] - 1e-6 and hlo[2] > olo[2] + 1e-6:
                cut["side"] = "front"  # sunk into the front face
            elif hlo[2] <= olo[2] + 1e-6 and hhi[2] < ohi[2] - 1e-6:
                cut["side"] = "back"
        axial = _along_axis(hole, host, params)
        crosswise = None if axial else _through_the_thickness(hole, params, olo, ohi, hlo, hhi)
        if axial:
            cut, spans, through = axial, [], True
        elif crosswise:
            centre, rotation, word = crosswise
            cut = {"shape": "cylinder", "params": {k: v for k, v in params.items() if k != "height"},
                   "position": [round(float(x), 4) for x in (np.linalg.inv(host_co.instances[0]) @ np.append(centre, 1.0))[:3]],
                   "rotation": rotation}
            spans, through = [], True
            notes.append(f"Turned '{hole['id']}' to go {word} through '{best}', its thin way: straight down it "
                         f"would have cut '{best}' in two.")
        elif hole.get("shape") == "cylinder" and _num(params.get("radius")) and 1 in spans and len(spans) < 3:
            # Qwen3-8B (live): "a 20 diameter cut-out through the lobe", a 20 deep block: no thinner way to turn
            # it, and the lobe came out in two pieces. Keep a wall each side.
            room = float(min(ohi[0] - olo[0], ohi[2] - olo[2]))
            if 2 * params["radius"] >= room - 1e-9:
                was = 2 * params["radius"]
                params["radius"] = round(0.3 * room, 6)
                notes.append(f"Made '{hole['id']}' {0.6 * room:.3g} m across instead of {was:.3g}: as wide as "
                             f"'{best}' it would have cut it in two.")
        eye = _eye(host, hole, params, cut["position"])
        if eye:
            centre, radius = eye
            cut = {"shape": "cylinder", "params": {**{k: v for k, v in params.items() if k != "height"},
                                                   "radius": radius},
                   "position": centre, "rotation": [90, 0, 0]}
            spans, through = [], True
            notes.append(f"Put '{hole['id']}' through the round eye of '{best}', front to back, centred in it.")
        added.remove(hole)
        if len(spans) == 3:
            # Qwen3-4B (live): "a 10 hole through both lugs" planned as radius 0.025 in 10 mm lugs; the cut took
            # all of each lug and the lugs were refused. Keep the part, leave out the hole, say what fits.
            fits = float(min(ohi[0] - olo[0], ohi[2] - olo[2]))  # holes here are unrotated: through along Y
            notes.append(f"Left out '{hole['id']}': it is bigger than '{best}' and would remove all of it. A hole "
                         f"that fits is under {fits:.3g} m across (radius = half the diameter).")
            continue
        if cut in (host.get("cuts") or []):
            # Qwen3-4B put "hole1" and "hole2" on the same spot: the same cut twice refused the whole arm.
            notes.append(f"Left out '{hole['id']}': '{best}' already has that same hole there. If it was meant "
                         f"for another part, add it as a cut of that part.")
            continue
        host["cuts"] = list(host.get("cuts") or []) + [cut]
        if any(o is host for o in existing) and best not in updated:
            updated.append(best)
        notes.append(f"Made '{hole['id']}' a hole in '{best}'{' (right through)' if through else ''} instead of a "
                     f"separate solid.")
    return notes


def _along_axis(hole: dict[str, Any], host: dict[str, Any], params: dict[str, Any]) -> dict[str, Any] | None:
    """
    A round hole in a round part (a wheel's hub hole, a washer's bore) goes along the part's own axis, through
    its middle. Qwen3-8B (live, a car): "hole | cylinder | radius 20 height 30 | in back_right_wheel", the wheel
    turned to face out; judged by the world box, the hole was turned "its thin way" in the wheel's own frame,
    across its diameter, and every wheel came out in two halves.
    """
    hp = host.get("params") or {}
    if host.get("shape") != "cylinder" or hole.get("shape") != "cylinder" or not _num(params.get("radius")):
        return None
    hr = hp.get("radius") if _num(hp.get("radius")) else None
    if hr is None or not _num(hp.get("height")) or params["radius"] >= hr:
        return None
    return {"shape": "cylinder", "params": {"radius": round(min(float(params["radius"]), 0.6 * hr), 6)},
            "position": [0.0, round(float(hp["height"]) / 2, 6), 0.0]}


def _through_the_thickness(hole: dict[str, Any], params: dict[str, Any], olo: np.ndarray, ohi: np.ndarray,
                           hlo: np.ndarray, hhi: np.ndarray) -> tuple[np.ndarray, list[int], str] | None:
    """
    A round hole that straight down would cut its part in two, in a part thin the other way: it goes
    through the thin way. Qwen3-8B (live): "a 10 diameter hole through both lugs", 10 mm thick lugs
    25 tall, drilled top to bottom; each lug came out in two pieces. Returns (centre, rotation, word).
    """
    if hole.get("shape") != "cylinder" or not _num(params.get("radius")):
        return None
    d, size = 2 * params["radius"], ohi - olo
    thin = int(np.argmin(size))
    across = [a for a in range(3) if a != thin]
    if thin == 1 or d < min(size[0], size[2]) - 1e-9 or d >= min(size[a] for a in across):
        return None
    centre = (hlo + hhi) / 2
    centre[thin] = (olo[thin] + ohi[thin]) / 2
    for a in across:  # keep the hole inside the part
        centre[a] = float(np.clip(centre[a], olo[a] + d / 2, ohi[a] - d / 2))
    return (centre, [90, 0, 0], "front to back") if thin == 2 else (centre, [0, 0, 90], "left to right")


def _eye(host: dict[str, Any], hole: dict[str, Any], params: dict[str, Any],
         at: list[float]) -> tuple[list[float], float] | None:
    """
    A round hole in the half of a box toward its rounded end (a clevis lug's eye) is the eye: centred in the
    round end, front to back, with a wall round it. A pin hole "15 from the right end" of a lug whose end
    is a 25 mm half-disc otherwise came out off-centre and drilled top to bottom. Returns (centre, radius).
    """
    p = host.get("params") or {}
    if host.get("shape") != "box" or p.get("rounded") not in ("right", "left", "both") or hole.get("shape") != "cylinder":
        return None
    if not all(_num(p.get(k)) for k in ("width", "height")) or not _num(params.get("radius")):
        return None
    eyes = box_eyes(p)
    _, cx, cy, r = min(eyes, key=lambda e: abs(at[0] - e[1]))
    if cx * at[0] < -1e-9:
        return None  # in the half away from the eyes: an ordinary hole
    return [round(cx, 6), round(cy, 6), 0.0], round(min(float(params["radius"]), 0.6 * r), 6)


def _is_hole(obj: dict[str, Any], change: dict[str, Any], holes: set[str]) -> bool:
    shape = change.get("shape") or obj.get("shape")
    return shape in CUTTERS and (obj["id"] in holes or bool(
        _OPENING_WORDS.search(f"{obj['id']} {change.get('label') or obj.get('label') or ''}")))


async def _holes_in_place(objects: list[dict[str, Any]], touched: list[str],
                          holes: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """
    An edited object that is a hole drawn as a solid ("hole1", a cylinder, moved next to the arm
    it was meant to go through: Qwen3-8B followed a warning that told it to) becomes a cut of the
    object it names or overlaps, as on an add. Not when anything hangs on it or is placed by it.
    """
    used = set().union(*(_references(o) for o in objects)) if objects else set()
    cands = [o for o in objects if o["id"] in touched and o["id"] not in used and not o.get("pattern")
             and _is_hole(o, {}, holes)]
    if not cands:
        return objects, []
    for o in cands:
        if o["id"] in holes:
            o["_hole"] = True
    rest = [o for o in objects if not any(o is c for c in cands)]
    pool, hosts = list(cands), []
    notes = await _holes_to_cuts(pool, rest, hosts)
    for o in pool:
        o.pop("_hole", None)
    gone = {o["id"] for o in cands} - {o["id"] for o in pool}
    touched[:] = [t for t in touched if t not in gone] + [h for h in hosts if h not in touched]
    return [o for o in objects if o["id"] not in gone], notes


def _sunk(hole: dict[str, Any]) -> bool:
    """A pocket, recess or groove: sunk into the face it is on by its depth, not cut right through."""
    return bool(hole.get("_pocket") or re.search(r"pocket|recess|groove", str(hole.get("id", "")), re.IGNORECASE))


def _named_host(hole: dict[str, Any], scene: CompiledScene) -> str | None:
    """The object a hole names as its place (placement.relative_to, or its parent), if it has a mesh."""
    pl = hole.get("placement") if isinstance(hole.get("placement"), dict) else {}
    # Its own name: "hole_in_hub", "hub_hole", "hole_lug1" (Qwen3-8B put "hole_in_hub" over the lobe).
    words = [w for w in str(hole.get("id", "")).split("_")
             if w.lower() not in {"hole", "in", "through", "cut", "cutout", "bore", "slot", "pocket", "of", "the"}]
    for ref in (pl.get("relative_to"), "_".join(words), hole.get("parent")):
        co = scene.objects.get(ref) if isinstance(ref, str) and ref else None
        if co is not None and co.built is not None and len(co.instances) == 1 and ref != hole.get("id"):
            return ref
    return None


def _hole_in(hole: dict[str, Any], host: CompiledObject, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Bounds of a hole of `size` put in `host` where it names it: right through from front to back
    for side front/back, otherwise down through the top; sideways offsets kept, centred otherwise.
    """
    olo, ohi = host.bbox
    pl = hole.get("placement") if isinstance(hole.get("placement"), dict) else {}
    off = np.array(vec3(pl.get("offset")))
    centre = (olo + ohi) / 2
    across = 2 if pl.get("side") in ("front", "back") else 1
    for a in range(3):
        if a != across:
            centre[a] += off[a]
    lo, hi = centre - size / 2, centre + size / 2
    if across == 2 and _sunk(hole):
        # "a pocket in the front of the arm": sunk into that face by its depth, not a slot right through
        if pl.get("side") == "front":
            hi[2] = ohi[2] + 1e-4
            lo[2] = hi[2] - size[2]
        else:
            lo[2] = olo[2] - 1e-4
            hi[2] = lo[2] + size[2]
    elif not (hole.get("params") or {}).get("height") or across == 2:
        lo[across], hi[across] = olo[across], ohi[across]  # right through
    elif pl.get("side") == "top" or _sunk(hole):
        # (a "pocket" placed anywhere else was a closed void in the middle of the part)
        hi[1] = ohi[1] + 1e-4  # a pocket down from the top
        lo[1] = hi[1] - size[1]
    return lo, hi


def _same_spot_twin(obj: dict[str, Any], existing: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    The one existing object this 'new' one would sit exactly on top of: same shape, same parent,
    same position, neither placed relatively or patterned. Two identical things in the same spot
    are never wanted, so the 'add' is really an edit of that object.
    """
    if obj.get("placement") or obj.get("pattern"):
        return None
    shape_, pos = str(obj.get("shape", "")).lower(), np.array(vec3(obj.get("position")))
    matches = [e for e in existing
               if e.get("shape") == shape_ and e.get("parent") == obj.get("parent")
               and not e.get("placement") and not e.get("pattern")
               and np.allclose(np.array(vec3(e.get("position"))), pos, atol=0.01)]
    return matches[0] if len(matches) == 1 else None


_FASTENERS = {"bolt", "nut", "washer"}
_GEAR_SIDES = {"z": ((0, "right", "left"), (1, "top", "bottom")), "y": ((0, "right", "left"), (2, "front", "back"))}


def _fit_parts(added: list[dict[str, Any]], existing: list[dict[str, Any]]) -> list[str]:
    """
    Standard parts the way they go together, from how Qwen3-8B wrote them (live, 4k context: no
    turn left to fix anything after the first draw):
      - a bolt placed on a part with side "bottom" / "center" ("bolted down", "through the middle"):
        it goes in from the top, head resting on the part;
      - a fastener with both a position and a placement: the position was its spot on the part
        (four corner screws at [0.05, 0, 0.05] ...), so it becomes the placement's offset;
      - gears listed one after another with positions side by side ("two meshing gears" drawn
        1.5 m apart): each meshes with the one before it, on the side it was put; a "merge" on a
        single gear means nothing and is dropped.
    """
    notes: list[str] = []
    shapes = {o["id"]: o.get("shape") for o in existing + added}
    bolt_in: dict[str, str] = {}

    def named(ref: Any) -> Any:
        """An id, or the one object with that label or shape (references are resolved later)."""
        if not isinstance(ref, str) or ref in shapes:
            return ref
        key = ref.strip().lower()
        hits = [o["id"] for o in existing + added if str(o.get("label", "")).strip().lower() == key
                or str(o.get("shape", "")).lower() == key]
        return hits[0] if len(hits) == 1 else ref

    for obj in added:
        # Parented to a solid part instead of placed on it (Qwen3-8B, live: bolt and nut with "parent":
        # "Steel plate" and positions): on that part, the nut on the bolt that goes through it.
        host = named(obj.get("parent"))
        if (obj.get("shape") in _FASTENERS and not obj.get("placement") and isinstance(host, str)
                and shapes.get(host) not in (None, "group", *_FASTENERS)):
            pos = vec3(obj.get("position"))
            if obj["shape"] == "nut" and host in bolt_in:
                obj["placement"] = {"relative_to": bolt_in[host], "side": "bottom"}
            else:
                obj["placement"] = {"relative_to": host, "side": "top", **({"offset": [pos[0], 0, pos[2]]}
                                                                           if pos[0] or pos[2] else {})}
                if obj["shape"] == "bolt":
                    bolt_in.setdefault(host, obj["id"])
            obj.pop("parent")
            obj.pop("position", None)
            word = "through" if obj["shape"] == "bolt" else "on"
            notes.append(f"Put '{obj['id']}' {word} '{obj['placement']['relative_to']}' (it was a part of it).")
    notes += _stack_fasteners(added, shapes)
    for obj in added:
        pl = obj.get("placement") if isinstance(obj.get("placement"), dict) else None
        if obj.get("shape") not in _FASTENERS or not pl:
            continue
        pos = vec3(obj.get("position"))
        obj.pop("position", None)  # a nut on its bolt: the bolt says where
        if shapes.get(pl.get("relative_to")) in _FASTENERS | {None}:
            continue
        if (pos[0] or pos[2]) and not any(vec3(pl.get("offset"))):
            pl["offset"] = [pos[0], 0, pos[2]]
        if obj["shape"] == "bolt" and pl.get("side", "center") in ("bottom", "center"):
            pl["side"] = "top"
            pl.pop("vertical", None)
            notes.append(f"Put '{obj['id']}' through '{pl['relative_to']}' from the top, its head resting on it.")
    by_id_ = {o["id"]: o for o in existing + added}
    for w in added:
        # A washer placed on a bolt is the one under its head (Qwen3-8B, live: side "top" of the bolt, so
        # it floated above the head): it goes on the part, and the bolt on it.
        pl = w.get("placement") if isinstance(w.get("placement"), dict) else {}
        b = by_id_.get(pl.get("relative_to"))
        held = (b or {}).get("placement") or {}
        if (w.get("shape") != "washer" or not b or b.get("shape") != "bolt" or pl.get("side") == "bottom"
                or held.get("side") != "top" or shapes.get(held.get("relative_to")) in _FASTENERS | {None}):
            continue
        w["placement"] = {"relative_to": held["relative_to"], "side": "top",
                          **({"offset": held["offset"]} if held.get("offset") else {})}
        b["placement"] = {"relative_to": w["id"], "side": "top"}
        notes.append(f"Put '{w['id']}' under the head of '{b['id']}'.")
    for obj in added:
        if obj.get("shape") in _FASTENERS:
            obj.pop("merge", None)  # one bolt is one solid already: no merged group of one
    gears = [o for o in added if o.get("shape") == "gear" and not o.get("placement") and not o.get("pattern")]
    for prev, obj in zip(gears, gears[1:]):
        a, b = prev.get("params") or {}, obj.get("params") or {}
        axis = str(b.get("axis") or "z").lower()
        try:
            same = (abs(parts.gear_module(a) - parts.gear_module(b)) < 1e-9
                    and axis == str(a.get("axis") or "z").lower() and prev.get("parent") == obj.get("parent"))
        except (TypeError, KeyError):
            same = False
        if not same or axis not in _GEAR_SIDES:
            continue
        d = np.array(vec3(obj.get("position"))) - np.array(vec3(prev.get("position")))
        a_i, plus, minus = max(_GEAR_SIDES[axis], key=lambda s: abs(d[s[0]]))
        side = plus if d[a_i] >= 0 else minus
        obj.pop("position", None)
        obj["placement"] = {"relative_to": prev["id"], "side": side}
        for g in (prev, obj):
            g.pop("merge", None)
        notes.append(f"Meshed '{obj['id']}' with '{prev['id']}' ({side} of it, at the exact centre distance).")
    by_id = {o["id"]: o for o in existing + added}
    for obj in added:
        # Helical gears on parallel axes mesh only with opposite hands (Qwen3-8B gave both 30).
        pl = obj.get("placement") if isinstance(obj.get("placement"), dict) else {}
        ref = by_id.get(pl.get("relative_to"))
        if obj.get("shape") != "gear" or not ref or ref.get("shape") != "gear" or pl.get("gap"):
            continue
        mine, theirs = (obj.get("params") or {}).get("helix_angle") or 0, (ref.get("params") or {}).get("helix_angle") or 0
        if theirs and isinstance(mine, (int, float)) and mine == theirs:
            obj["params"]["helix_angle"] = -theirs
            notes.append(f"Made '{obj['id']}' the opposite hand (helix_angle {-theirs:g}) so it meshes with "
                         f"'{ref['id']}'.")
    return notes


def _stack_fasteners(added: list[dict[str, Any]], shapes: dict[str, Any]) -> list[str]:
    """
    Fasteners laid out by coordinates next to the parts they hold (Qwen3-8B, live: "clamp two plates
    with an M12 bolt, a washer under the head and a nut underneath" as one group, bolt, washer and
    nut all at [0, 0.005, 0]): stacked on the top part, washer under the head, nut underneath.
    """
    notes: list[str] = []
    loose = [o for o in added if o.get("shape") in _FASTENERS and not o.get("placement") and not o.get("pattern")]
    for parent in {o.get("parent") for o in loose}:
        parts_ = [o for o in added if o.get("parent") == parent and o.get("shape") not in (*_FASTENERS, "group")
                  and not o.get("placement") and shapes.get(o["id"])]
        mine = [o for o in loose if o.get("parent") == parent]
        bolts = [o for o in mine if o["shape"] == "bolt"]
        if not parts_ or len(bolts) != 1:
            continue  # nothing to hold, or which nut goes on which bolt is unclear
        top = max(parts_, key=lambda o: vec3(o.get("position"))[1])
        bolt = bolts[0]
        bx, _, bz = vec3(bolt.get("position"))
        tx, _, tz = vec3(top.get("position"))
        off = {"offset": [round(bx - tx, 6), 0, round(bz - tz, 6)]} if abs(bx - tx) + abs(bz - tz) > 1e-9 else {}
        washers = [o for o in mine if o["shape"] == "washer"]
        seat = top["id"]
        if washers:
            washers[0]["placement"] = {"relative_to": top["id"], "side": "top", **off}
            seat, off = washers[0]["id"], {}
        bolt["placement"] = {"relative_to": seat, "side": "top", **off}
        for o in mine:
            if o["shape"] == "nut":
                o["placement"] = {"relative_to": bolt["id"], "side": "bottom"}
        merged = parent is not None and any(o["id"] == parent and o.get("merge") for o in added)
        for o in mine:
            o.pop("position", None)
            if merged:
                o.pop("parent")  # they hold the parts together; fused in, they'd be loose bodies
        notes.append(f"Stacked {', '.join(repr(o['id']) for o in mine)} on '{top['id']}'"
                     f"{' (as separate parts, not fused)' if merged else ''}: "
                     f"{'washer under the head, ' if washers else ''}bolt through it"
                     f"{', nut underneath' if any(o['shape'] == 'nut' for o in mine) else ''}.")
    return notes


def _chain_references(added: list[dict[str, Any]]) -> list[str]:
    """
    In a run of unnamed parts joined end to end, "relative_to": "elbow" means the elbow just
    before it, not the first one. Seen with Qwen3-8B: pipe, elbow, pipe, elbow, pipe without ids,
    each joined to "pipe" / "elbow", so the second elbow landed on the first pipe's end too.
    """
    notes: list[str] = []
    for i, obj in enumerate(added):
        unnamed = obj.pop("_unnamed", False)
        pl = obj.get("placement")
        if not unnamed or not isinstance(pl, dict) or pl.get("side") not in PORT_SIDES:
            continue
        ref = str(pl.get("relative_to", "")).strip().lower()
        earlier = [o for o in added[:i] if str(o.get("shape", "")).lower() == ref]
        if len(earlier) > 1 and pl["relative_to"] != earlier[-1]["id"]:
            notes.append(f"Joined '{obj['id']}' to '{earlier[-1]['id']}', the {ref} just before it.")
            pl["relative_to"] = earlier[-1]["id"]
    for obj in added:
        obj.pop("_unnamed", None)
    return notes


def _join_runs(added: list[dict[str, Any]], warnings: list[str]) -> list[str]:
    """
    Pipes, elbows, ... listed one after another with no position or placement are a run: join each
    to the end of the one before. Seen with Qwen3-8B: a 5-part pipe run all drawn at the origin.

    Only when the list reads as a run. Two straight pipes in a row with nothing between them means
    the parts were listed by kind (all pipes, then all elbows; seen with Qwen3-8B), and joining them
    in list order made one long straight pipe with the fittings piled at its end: say how to join
    them instead.
    """
    loose = [(prev, obj) for prev, obj in zip(added, added[1:])
             if obj.get("shape") in PORTED and prev.get("shape") in PORTED and not obj.get("placement")
             and not any(vec3(obj.get("position"))) and not obj.get("pattern")
             and obj.get("parent") == prev.get("parent")]
    if any(prev.get("shape") == obj.get("shape") == "pipe" for prev, obj in loose):
        names = ", ".join(repr(o["id"]) for o in added if o.get("shape") in PORTED)
        warnings.append(f"{names} are not joined. In a pipe run every part after the first is joined to the "
                        f"part before it along the run: \"placement\": {{\"relative_to\": \"<previous part>\", "
                        f"\"side\": \"end\"}} (a tee's branch: \"side\": \"branch\"; an elbow's turn: \"toward\").")
        return []
    notes: list[str] = []
    for prev, obj in loose:
        obj.pop("position", None)
        held = prev.get("placement") or {}
        if obj.get("shape") == prev.get("shape") == "flange" and held.get("side") == "end":
            # "a pipe with flanges on both ends", listed pipe, flange, flange: the second goes on the
            # pipe's other end, not stacked on the first.
            obj["placement"] = {"relative_to": held["relative_to"], "side": "start"}
            notes.append(f"Joined '{obj['id']}' to the start of '{held['relative_to']}'.")
            continue
        obj["placement"] = {"relative_to": prev["id"], "side": "end"}
        notes.append(f"Joined '{obj['id']}' to the end of '{prev['id']}'.")
    return notes


_WORLD_WORDS = {"scene", "ground", "floor", "world", "origin", "center", "centre"}


def _resolve_references(added: list[dict[str, Any]], objects: list[dict[str, Any]]) -> list[str]:
    """
    Read a reference that isn't an id as "the one object of that shape" (or with that label):
    models write relative_to: "table" for an object they didn't name, or that got id table2.
    """
    ids = {o["id"] for o in objects}

    def resolve(ref: Any) -> str | None:
        if not isinstance(ref, str) or ref in ids:
            return None
        key = ref.strip().lower()
        matches = [o["id"] for o in objects
                   if str(o.get("shape", "")).lower() == key or str(o.get("label", "")).strip().lower() == key]
        if not matches:
            # "casting" for 'casting_box', or for the box labelled "Casting box" (a plan and the drawing named it
            # differently): the one object whose id or label has every word of it.
            words = set(re.split(r"[\s_\-]+", key)) - {""}
            matches = [o["id"] for o in objects if words and (
                words <= set(re.split(r"[\s_\-]+", str(o["id"]).lower()))
                or words <= set(re.split(r"[\s_\-]+", str(o.get("label", "")).lower())))]
        return matches[0] if len(matches) == 1 else None

    notes = []
    for obj in added:
        pl = obj.get("placement")
        if isinstance(pl, dict) and str(pl.get("relative_to", "")).strip().lower() in _WORLD_WORDS \
                and pl.get("relative_to") not in ids:
            # "relative to the scene/ground" just means "stand it in the scene": use a position.
            obj.pop("placement")
            obj.setdefault("position", [0, 0, 0])
            notes.append(f"Placed '{obj['id']}' in the scene at {obj['position']} "
                         f"('{pl.get('relative_to')}' is not an object).")
        for holder, key in ((obj, "parent"), (obj.get("placement"), "relative_to"), (obj.get("pattern"), "relative_to")):
            if not isinstance(holder, dict):
                continue
            target = resolve(holder.get(key))
            if target and target != obj["id"]:
                notes.append(f"Read '{holder[key]}' as '{target}' for '{obj['id']}'.")
                holder[key] = target
        between = (obj.get("placement") or {}).get("between")
        if isinstance(between, list):
            for i, ref in enumerate(between):
                target = resolve(ref)
                if target and target != obj["id"]:
                    notes.append(f"Read '{ref}' as '{target}' for '{obj['id']}'.")
                    between[i] = target
    return notes


def merge_scene(objects: list[dict[str, Any]], group: str | None, merge: bool) -> list[str]:
    """
    Turn merging on or off (in place). Used by the canvas's Merge button and by the tools.
      merge on,  group given      that group becomes one solid
      merge on,  no group         everything becomes one solid: the single top-level group if there
                                  is one, otherwise a new merged group "part" wrapping all top-level objects
      merge off, group given      that group's parts are separate again
      merge off, no group         every group's parts are separate again
    Returns notes for the caller. Raises ToolError for a group id that isn't a group.
    """
    by_id = {o["id"]: o for o in objects}
    if group is not None:
        target = by_id.get(group)
        if target is None or target.get("shape") != "group":
            groups = [i for i, o in by_id.items() if o.get("shape") == "group"]
            raise ToolError(f"'{group}' is not a group in the scene; merge works on groups"
                            + (f" ({', '.join(groups)})." if groups else ", or on everything at once."))
        if merge:
            target["merge"] = True
            return [f"'{group}' is now one solid."]
        target.pop("merge", None)
        return [f"'{group}' is separate parts again."]
    if not merge:
        names = [o["id"] for o in objects if o.pop("merge", None)]
        return [f"{', '.join(repr(n) for n in names)} {'is' if len(names) == 1 else 'are'} separate parts again."] \
            if names else []
    tops = [o for o in objects if not o.get("parent") or o["parent"] not in by_id]
    if len(tops) == 1 and tops[0].get("shape") == "group":
        tops[0]["merge"] = True
        return [f"'{tops[0]['id']}' is now one solid."]
    gid, n = "part", 1
    while gid in by_id:
        n += 1
        gid = f"part{n}"
    for o in tops:
        o["parent"] = gid
    objects.insert(0, {"id": gid, "shape": "group", "merge": True})
    return [f"Merged {', '.join(repr(o['id']) for o in tops)} into one solid, group '{gid}'."]


_VESSELS_WITH_HANDLES = {"cup", "bowl", "vase"}


def _handles_from_cuts(added: list[dict[str, Any]], taken: set[str]) -> list[str]:
    """
    Handles listed as cuts (seen with Qwen3-8B, "a curvy vase with smooth handles on both sides"):
    a handle is added, not cut away. On a cup, bowl or vase they become its own "handles"; on
    anything else, handle objects placed on its sides.
    """
    notes: list[str] = []
    for obj in list(added):
        cuts_ = obj.get("cuts")
        if not isinstance(cuts_, list):
            continue
        grips = [c for c in cuts_ if isinstance(c, dict) and str(c.get("shape", "")).lower() == "handle"]
        if not grips:
            continue
        kept = [c for c in cuts_ if c not in grips]
        if kept:
            obj["cuts"] = kept
        else:
            obj.pop("cuts")
        style = next((str((c.get("params") or {}).get("style")) for c in grips
                      if (c.get("params") or {}).get("style") in ("round", "box")), "round")
        count = min(2, len(grips) * max(1, int((grips[0].get("pattern") or {}).get("count", 1))))
        if str(obj.get("shape", "")).lower() in _VESSELS_WITH_HANDLES:
            obj["params"] = {**(obj.get("params") or {}), "handles": count, "handle_style": style}
            notes.append(f"Gave '{obj['id']}' {count} handle{'s' if count > 1 else ''} (handles are added, not cut).")
            continue
        for side in ("right", "left")[:count]:
            hid, n = f"{obj['id']}_handle", 1
            while hid in taken:
                n += 1
                hid = f"{obj['id']}_handle{n}"
            taken.add(hid)
            handle = {"id": hid, "shape": "handle", "params": {"style": style},
                      "placement": {"relative_to": obj["id"], "side": side}}
            if obj.get("parent"):
                handle["parent"] = obj["parent"]
            added.insert(added.index(obj) + 1, handle)
            notes.append(f"Added '{hid}' on the {side} of '{obj['id']}' (handles are added, not cut).")
    return notes


def _wrap_merged_shapes(added: list[dict[str, Any]], taken: set[str], existing: list[dict[str, Any]] = (),
                        relisted: list[dict[str, Any]] = ()) -> list[str]:
    """
    "merge": true on a shape (not a group) means "this and its parts are one solid". Seen with
    Qwen3-8B: a bowl with merge and two handles parented to it, all rejected. Put the shape in a new
    merged group; its parts come along, since they hang off it. Inside a merged group already
    (Qwen3-8B flagged every part of a merged bracket) it is one solid with the rest: nothing to do.
    A merged group the call lists again (it was there already) is the one the flagged parts go in.
    """
    notes: list[str] = []
    every = {o["id"]: o for o in [*existing, *added]}

    def in_merged(o: dict[str, Any]) -> bool:
        seen, pid = set(), o.get("parent")
        while isinstance(pid, str) and pid in every and pid not in seen:
            if every[pid].get("merge"):
                return True
            seen.add(pid)
            pid = every[pid].get("parent")
        return False

    for o in added:
        if o.get("merge") and str(o.get("shape", "")).lower() != "group" and in_merged(o):
            o.pop("merge")
    flagged = [o for o in added if o.get("merge") and str(o.get("shape", "")).lower() != "group" and not o.get("parent")]
    merged_groups = [o for o in [*added, *relisted] if str(o.get("shape", "")).lower() == "group" and o.get("merge")]
    if len(flagged) > 1 or (flagged and merged_groups):
        # "Make everything one solid part" sent as "merge": true on each new part (Qwen3-8B, a casting's
        # sprue well, sprue and pouring cup): one merged group of all of it, and of what is drawn.
        if merged_groups:
            group = merged_groups[0]
        else:
            gid, n = "part", 1
            while gid in taken:
                n += 1
                gid = f"part{n}"
            taken.add(gid)
            group = {"id": gid, "shape": "group", "merge": True}
            added.insert(added.index(flagged[0]), group)
        if any(g is group for g in added):
            group["_fill"] = True
        for obj in flagged:
            obj.pop("merge")
            obj["parent"] = group["id"]
        notes.append(f"Put {', '.join(repr(o['id']) for o in flagged)} in merged group '{group['id']}': one solid.")
    for obj in list(added):
        if not obj.get("merge") or str(obj.get("shape", "")).lower() == "group":
            continue
        gid, n = f"{obj['id']}_solid", 1
        while gid in taken:
            n += 1
            gid = f"{obj['id']}_solid{n}"
        taken.add(gid)
        group = {"id": gid, "shape": "group", "merge": True}
        if obj.get("parent"):
            group["parent"] = obj["parent"]
        obj.pop("merge")
        obj["parent"] = gid
        added.insert(added.index(obj), group)
        notes.append(f"Put '{obj['id']}' and its parts in merged group '{gid}': one solid.")
    return notes


def _fill_merge_groups(added: list[dict[str, Any]], existing: list[dict[str, Any]]) -> list[str]:
    """
    A new merged group with no parts means "merge what is drawn" ("make it one solid part"): put
    every existing top-level object in it. Saves a small model one update per object.
    """
    notes: list[str] = []
    everything = existing + added
    for g in added:
        fill = g.pop("_fill", False)  # its parts were merge-flagged ones: "everything" includes what's drawn
        if g.get("shape") != "group" or not g.get("merge") or (
                not fill and any(o.get("parent") == g["id"] for o in everything)):
            continue
        tops = [o for o in existing if not o.get("parent") and o["id"] != g["id"]]
        for o in tops:
            o["parent"] = g["id"]
        if tops:
            notes.append(f"Put {', '.join(repr(o['id']) for o in tops)} in merged group '{g['id']}': one solid now.")
    return notes


def _adopt_orphans(added: list[dict[str, Any]], existing: list[dict[str, Any]]) -> list[str]:
    """
    Small models often create a group and then forget `parent` on every part (seen with
    Qwen3-4B/8B). When a call adds exactly one group and nothing uses it, the call's
    parentless parts are clearly meant to be inside it.
    """
    groups = [o for o in added if str(o.get("shape", "")).lower() == "group"]
    if len(groups) != 1:
        return []
    gid = groups[0]["id"]
    if any(o.get("parent") == gid for o in existing + added):
        return []
    orphans = [o for o in added if o is not groups[0] and not o.get("parent")]
    for o in orphans:
        o["parent"] = gid
    return [f"Put {', '.join(repr(o['id']) for o in orphans)} in group '{gid}'."] if orphans else []


def _normalized(obj: dict[str, Any]) -> dict[str, Any]:
    """For comparing: a missing position or rotation is the same as zeros."""
    out = copy.deepcopy(obj)
    for key in ("position", "rotation"):
        out[key] = vec3(out.get(key))
    return out


def _edit(obj: dict[str, Any], change: dict[str, Any], unchanged: list[str], warnings: list[str]) -> None:
    """Apply a change, noting an object that didn't change and earlier cuts the change threw away."""
    old_cuts = list(obj.get("cuts") or [])
    if not _apply_change(obj, change):
        unchanged.append(obj["id"])
    new_cuts = obj.get("cuts") or []

    def kind(c: dict[str, Any]) -> tuple[Any, Any]:
        return c.get("shape"), (c.get("pattern") or {}).get("type")

    # A new cut of the same kind is the old one moved or resized, not dropped.
    dropped = [c for c in old_cuts if kind(c) not in {kind(n) for n in new_cuts}]
    # Seen with Qwen3-8B: "add 4 screw holes" sent only the 4 new holes, losing the one in the middle.
    # A cleared list ("remove": ["cuts"] or []) is deliberate.
    if dropped and new_cuts:
        shapes = ", ".join(str(c.get("shape")) for c in dropped)
        warnings.append(
            f"'{obj['id']}': the new cuts list replaced {len(dropped)} earlier cut(s) ({shapes}), which are gone now. "
            f"If the user only asked to add cuts, send the whole list again: the earlier cuts plus the new ones."
        )


def _apply_change(obj: dict[str, Any], change: dict[str, Any]) -> bool:
    """Merge a change into an object: only the given fields change; params are merged.
    Returns False when the object ended up exactly as it was."""
    before = _normalized(obj)
    _merge(obj, change)
    return _normalized(obj) != before


def _same_reference(old: Any, new: dict[str, Any]) -> bool:
    """Is a placement change about the same reference (or names none), so it adjusts the old one?"""
    if not isinstance(old, dict):
        return False
    if "between" in new:
        return new["between"] == old.get("between")
    if "between" in old:
        return "relative_to" not in new  # e.g. {"vertical": "top"} for a beam already between two posts
    return new.get("relative_to") in (None, old.get("relative_to"))


def _merge(obj: dict[str, Any], change: dict[str, Any]) -> None:
    for key in change.get("remove") or []:
        obj.pop(key, None)
    same_shape = change.get("shape") in (None, obj.get("shape"))
    for key, value in change.items():
        if key in ("id", "remove"):
            continue
        if key == "params" and isinstance(value, dict) and same_shape:
            obj["params"] = {**(obj.get("params") or {}), **value}
        elif key == "placement" and isinstance(value, dict) and _same_reference(obj.get("placement"), value):
            # "more space" sent as {"gap": 0.4} alone (seen with Qwen3-8B) keeps the side and reference.
            obj["placement"] = {**obj["placement"], **value}
        elif key == "parent" and value == "":
            obj.pop("parent", None)
        else:
            obj[key] = value
    # Moving an object one way replaces the other way of positioning it.
    if "position" in change and "placement" not in change:
        obj.pop("placement", None)
    if "placement" in change and "position" not in change:
        obj.pop("position", None)
    # A box moved "between" two objects should reach both: drop the width it had, so the engine
    # sizes it (seen with Qwen3-8B: the old 14 cm width kept the plate from joining). A width in
    # the same change is kept.
    if (obj.get("shape") == "box" and (change.get("placement") or {}).get("between")
            and "width" not in (change.get("params") or {})):
        (obj.get("params") or {}).pop("width", None)


async def update_objects(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    conv = _conversation(ctx)
    updates = args.get("updates") or []
    if not updates:
        raise ToolError("'updates' is empty.")
    if len(updates) > MAX_OBJECTS_PER_CALL:
        raise ToolError(f"{len(updates)} updates in one call; the limit is {MAX_OBJECTS_PER_CALL}.")
    objects = copy.deepcopy(store.get_scene(conv)["objects"])
    by_id = {o["id"]: o for o in objects}

    touched: list[str] = []
    unchanged: list[str] = []
    edit_warnings: list[str] = []
    merge_notes: list[str] = []
    holes: set[str] = set()
    updates = copy.deepcopy(updates)
    for change in updates:
        if isinstance(change, dict):
            # "shape": "cut" is refused as a shape; on an add it is read as a hole, the same here.
            note = (intent.removal_to_hole(change) or intent.normalize_shape(change)) if change.get("shape") else None
            if note:
                merge_notes.append(note)
            if change.pop("_hole", False):
                holes.add(change.get("id"))
            _single_pattern(change)
    ids = {c.get("id") for c in updates if isinstance(c, dict)}
    merge_notes += _millimetres(updates, [o for o in objects if o["id"] not in ids],
                                lambda c: str(c.get("shape") or by_id.get(c.get("id"), {}).get("shape") or "").lower())
    for i, change in enumerate(updates):
        oid = change.get("id")
        if oid not in by_id:
            known = ", ".join(list(by_id)[:30]) or "none"
            # Seen with Qwen3-8B: after an add was refused, it "fixed" the refused objects by updating them.
            raise ToolError(f"updates[{i}]: no object with id '{oid}' (existing ids: {known}). If it was in a call "
                            f"that was refused, it was never added: add it with scene_add_objects.")
        if (change.get("merge") is False and by_id[oid].get("shape") == "group" and by_id[oid].get("merge")
                and _PLAN_MERGE.search(ctx.plan or "")):
            # Qwen3-8B (live): told the merged bracket came out in 3 bodies, it un-merged it instead of joining them.
            change = {k: v for k, v in change.items() if k != "merge"}
            merge_notes.append(f"Kept '{oid}' one solid: the user asked for one. Make the loose parts touch instead.")
            if len(change) == 1:
                touched.append(oid)
                continue
        if "merge" in change and by_id[oid].get("shape") != "group":
            # "merge" on a single object can only mean "make it all one solid".
            change = {k: v for k, v in change.items() if k != "merge"}
            merge_notes += merge_scene(objects, None, bool(updates[i]["merge"]))
            if len(change) == 1:  # nothing else to change on it
                touched.append(oid)
                continue
        change, dropped = _without_example_cuts(change, by_id[oid])
        merge_notes += dropped
        if _is_hole(by_id[oid], change, holes) and change.get("cuts"):
            # Qwen3-8B cut a "hole1" cylinder out of itself ("the cuts remove the whole object"): it
            # is the hole, made a cut of what it goes into below.
            change = {k: v for k, v in change.items() if k != "cuts"}
        _edit(by_id[oid], change, unchanged, edit_warnings)
        touched.append(oid)

    objects, hole_notes = await _holes_in_place(objects, touched, holes)
    merge_notes += hole_notes + _smooth_radii(objects)
    unchanged = [u for u in unchanged if any(o["id"] == u for o in objects)]
    compiled, notes = await _compile_and_repair(objects)
    notes = merge_notes + notes
    version = store.save_scene(conv, objects)
    result = _result(version, compiled, touched, "Updated")
    if notes:
        result["notes"] = notes
    result["warnings"] = _unchanged_warnings(unchanged) + edit_warnings + result["warnings"]
    return result


# The cuts of the plate example in the system hint (scene3d/__init__.py; a test keeps them in step).
HINT_EXAMPLE_CUTS = [{"shape": "cylinder", "params": {"radius": 0.03}},
                     {"shape": "cylinder", "params": {"radius": 0.004},
                      "pattern": {"type": "grid", "count": 2, "rows": 2, "spacing": [0.24, 0.24]}}]


def _example_like(cut: Any) -> bool:
    """One of the hint's example cuts, give or take a size it added (Qwen3-8B added a height of 0.1)."""
    if not isinstance(cut, dict):
        return False
    for ex in HINT_EXAMPLE_CUTS:
        params = {k: v for k, v in (cut.get("params") or {}).items() if k != "height"}
        if cut.get("shape") == ex["shape"] and params == ex["params"] and cut.get("pattern") == ex.get("pattern"):
            return True
    return False


def _without_example_cuts(change: dict[str, Any], obj: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    An edit that brings in the hint's example holes word for word, on an object that had no cuts:
    copied from the instructions, not asked for. Seen with Qwen3-8B: "I don't need a handle for the
    bowl" sent handles 0 plus the example plate's five holes, drilling them into the bowl.
    """
    cuts_ = change.get("cuts")
    if not isinstance(cuts_, list) or obj.get("cuts") or not cuts_ or not all(_example_like(c) for c in cuts_):
        return change, []
    return ({k: v for k, v in change.items() if k != "cuts"},
            [f"Left out the cuts sent for '{obj['id']}': they are the example from the instructions, not "
             f"something the user asked for. Add holes only when asked."])


_HOLE_WORDS = re.compile(r"hole|slot|opening|cut.?out|bore", re.IGNORECASE)
_PANEL_WORDS = re.compile(r"window|door", re.IGNORECASE)


def _hole_like_warnings(added: list[dict[str, Any]], compiled: CompiledScene) -> list[str]:
    """
    Solid boxes standing in for holes. Seen with Qwen3-8B: "add 4 screw holes" drew a box labelled
    "screw_holes" next to the plate; "a wall with a window and a door" drew solid window and door
    boxes inside the wall. A window or door is only flagged inside another object: a door panel
    on its own is a real thing.
    """
    out = []
    for o in added:
        name = f"{o.get('id', '')} {o.get('label', '')}"
        if o.get("shape") not in ("box", "cylinder") or o["id"] not in compiled.objects:
            continue
        lo, hi = compiled.objects[o["id"]].bbox
        mid = (lo + hi) / 2
        host = next((oid for oid, co in compiled.objects.items()
                     if oid != o["id"] and not co.spec.get("parent") and co.built is not None
                     and np.all(co.bbox[0] <= mid) and np.all(mid <= co.bbox[1])), None)
        if _HOLE_WORDS.search(name) and len(compiled.objects) > 1:
            target = f"'{host}'" if host else "the object it goes through"
        elif _PANEL_WORDS.search(name) and host:
            target = f"'{host}'"
        else:
            continue
        out.append(f"'{o['id']}' is a solid {o['shape']} named like an opening. If it is meant as a hole, delete "
                   f"'{o['id']}' and make it a cut of {target} (send its whole cuts list).")
    return out


def _unchanged_warnings(ids: list[str]) -> list[str]:
    # Seen with Qwen3-8B: resent the old values for "make the bottom bigger", then said it was done.
    return [f"'{oid}' did not change: every value you sent is what it already had. Apply what the user "
            f"asked (new numbers) or tell them you didn't change it." for oid in ids]


async def delete_objects(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    conv = _conversation(ctx)
    objects = store.get_scene(conv)["objects"]
    if args.get("all"):
        version = store.save_scene(conv, [])
        return {"scene_version": version, "summary": f"Cleared the scene ({len(objects)} objects)",
                "deleted": [o["id"] for o in objects], "total_objects": 0, "warnings": []}

    ids = set(args.get("ids") or [])
    if not ids:
        raise ToolError("Give 'ids' to delete, or all=true to clear the scene.")
    unknown = ids - {o["id"] for o in objects}
    if unknown:
        raise ToolError(f"No objects with id(s): {', '.join(sorted(unknown))}")
    gone = _descendants(ids, objects)  # parts go with their group

    # Objects placed next to a deleted one keep their current spot.
    current = await _compile(objects)
    kept = []
    for o in objects:
        if o["id"] in gone:
            continue
        o = copy.deepcopy(o)
        pl = o.get("placement") or {}
        if pl.get("relative_to") in gone or set(pl.get("between") or []) & gone:
            co = current.objects[o["id"]]
            o["position"] = _round(co.position)
            if pl.get("between"):
                # Freeze what `between` worked out: its turn and (for a spanning box) its width.
                o["params"] = {**(o.get("params") or {}), **{k: v for k, v in co.spec["params"].items()
                                                              if k == "width"}}
                if not any(o.get("rotation") or []):
                    m = co.local
                    o["rotation"] = [0, round(float(np.degrees(np.arctan2(-m[2, 0], m[0, 0]))), 3), 0]
            o.pop("placement")
        kept.append(o)

    compiled = await _compile(kept)
    version = store.save_scene(conv, kept)
    return {"scene_version": version, "summary": f"Deleted {', '.join(sorted(gone))}",
            "deleted": sorted(gone), "total_objects": len(kept), "warnings": compiled.warnings}


async def get_scene(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    conv = _conversation(ctx)
    scene = store.get_scene(conv)
    if not scene["objects"]:
        return {"scene_version": scene["version"], "total_objects": 0, "objects": [], "warnings": [],
                "summary": "The scene is empty"}
    compiled = await _compile(scene["objects"])
    listed = [_describe(co, with_params=True) for co in list(compiled.objects.values())[:MAX_LISTED]]
    out = {"scene_version": scene["version"], "total_objects": len(compiled.objects), "objects": listed,
           "warnings": compiled.warnings, "summary": f"{len(compiled.objects)} objects"}
    if len(compiled.objects) > MAX_LISTED:
        out["note"] = f"Only the first {MAX_LISTED} objects are listed."
    return out


MAX_IN_SUMMARY = 25


def _placement_words(pl: dict[str, Any] | None) -> str:
    """
    How an object is placed, for the summary: " left of big gap 0.15". Seen with Qwen3-8B: asked
    for "more space between the cylinders", it overwrote a neat gap with guessed coordinates
    because it couldn't see the gap was there to change.
    """
    if not isinstance(pl, dict):
        return ""
    if pl.get("between"):
        out = f" between {' and '.join(map(str, pl['between']))}"
    elif pl.get("relative_to"):
        out = f" {pl.get('side', 'center')} of {pl['relative_to']}"
    else:
        return ""
    if pl.get("gap"):
        out += f" gap {pl['gap']:g}"
    if pl.get("align"):
        out += f" align {pl['align']}"
    if pl.get("toward"):
        out += f" toward {pl['toward']}"
    return out


def scene_summary(conversation_id: str | None) -> str:
    """
    What is already drawn, for the system prompt. Without it a follow-up ("make the bottom
    smaller") can't see the earlier tool calls and draws a second copy instead of editing.
    """
    if not conversation_id:
        return ""
    objects = store.get_scene(conversation_id)["objects"]
    if not objects:
        return "The 3D scene is empty."
    try:
        compiled = compile_scene(objects)
    except SceneError:
        compiled = None
    lines = []
    for o in objects[:MAX_IN_SUMMARY]:
        line = f"- {o['id']}: {o['shape']}"
        if o.get("params"):
            line += " " + json.dumps(o["params"], separators=(",", ":"))
        if o.get("cuts"):
            # Updating cuts replaces the list, so the model needs the current one to add to it.
            line += " cuts " + json.dumps(o["cuts"], separators=(",", ":"))
        if o.get("parent"):
            line += f" in {o['parent']}"
        line += _placement_words(o.get("placement"))
        if o.get("merge"):
            line += " merged (one solid)"
        if compiled and o["id"] in compiled.objects:
            lo, hi = compiled.objects[o["id"]].bbox
            line += f" min {_round2(lo)} max {_round2(hi)}"
        lines.append(line)
    if len(objects) > MAX_IN_SUMMARY:
        lines.append(f"- ... and {len(objects) - MAX_IN_SUMMARY} more (scene_get_scene lists all)")
    return ("Already in the 3D scene. To change one of these, call scene_update_objects with its id "
            "(e.g. new params, a new gap for more or less space, or holes as its cuts); do NOT add it again. "
            "Add only new things:\n" + "\n".join(lines))


def _round2(v: np.ndarray) -> list[float]:
    return [round(float(x), 2) + 0.0 for x in v]


# ---------------------------------------------------------------------------
# definitions
# ---------------------------------------------------------------------------

ADD_INTRO = "Add objects to the 3D scene, a whole request in one call. Sizes in metres. Shapes (? = optional):\n"


def shape_catalogue(names: set[str] | None = None) -> str:
    """Every shape with its params; with `names`, only those in full and the rest by name."""
    full = [s for s in all_shapes() if names is None or s.name in names]
    out = "\n".join(f"- {s.signature()}" + (f": {s.description}" if s.description else "") for s in full)
    rest = [s.name for s in all_shapes() if names is not None and s.name not in names]
    return out + (f"\nAlso: {', '.join(rest)}." if rest else "")


def build_tools() -> list[Tool]:
    # Descriptions stay short: every token here is resent on each model turn (see engine/schema.py).
    item = lean(object_schema())
    # The description lists every shape with its params; an enum of the names repeats ~100 tokens.
    item["properties"]["shape"] = {"type": "string"}
    return [
        Tool(
            name="scene_add_objects",
            title="Draw in the 3D scene",
            kind="write",
            description=ADD_INTRO + shape_catalogue(),
            parameters={
                "type": "object",
                "properties": {
                    "plan": {"type": "string"},
                    "objects": {"type": "array", "items": item},
                },
                "required": ["objects"],
            },
            handler=add_objects,
            compact_history=True,
        ),
        Tool(
            name="scene_update_objects",
            title="Change objects in the 3D scene",
            kind="write",
            description=(
                "Change objects by id; only the given fields change (params are merged). "
                "parent \"\" detaches; remove clears fields."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "updates": {"type": "array", "items": lean(update_schema(REMOVABLE))},
                },
                "required": ["updates"],
            },
            handler=update_objects,
            compact_history=True,
        ),
        Tool(
            name="scene_delete_objects",
            title="Delete from the 3D scene",
            kind="write",
            description="Delete objects by id (with their parts), or all=true to clear the scene.",
            parameters={
                "type": "object",
                "properties": {
                    "ids": {"type": "array", "items": {"type": "string"}, "maxItems": 300},
                    "all": {"type": "boolean"},
                },
            },
            handler=delete_objects,
            compact_history=True,
        ),
        Tool(
            name="scene_get_scene",
            title="Read the 3D scene",
            kind="read",
            description="List the scene's objects with params, position and exact min/max bounds.",
            parameters={"type": "object", "properties": {}},
            handler=get_scene,
            compact_history=True,
        ),
    ]
