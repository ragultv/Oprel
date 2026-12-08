"""
3D scene toolset end-to-end: the chat tool loop with a scripted model, the scene_* tools,
built-in binding (no connection, auto-approved, no write cap) and the /scene3d routes.
"""

import io
import json

import pytest
import trimesh

from oprel.server.tools import loop
from oprel.server.tools.adapters import AssistantTurn
from oprel.tools.base import ToolCall

CONV = "scene-test-conv"


class ScriptedModel:
    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    async def complete(self, messages, tools, params):
        self.seen.append({"messages": json.loads(json.dumps(messages)), "tools": [t["function"]["name"] for t in tools],
                          "temperature": params.temperature, "thinking": params.thinking})
        # Out of script (e.g. after a warnings reminder): answer plainly, like a model keeping its result.
        return self.turns.pop(0) if self.turns else AssistantTurn(content="Kept as it is.")


def _call(name, n=0, **args):
    return ToolCall(id=f"call_{name}_{n}", name=name, arguments=args, raw_arguments=json.dumps(args))


def _chat(client, token, monkeypatch, turns, enable=("scene3d",)):
    model = ScriptedModel(turns)
    monkeypatch.setattr(loop, "resolve_adapter", lambda name: model)
    r = client.post(
        "/v1/chat/completions",
        headers={"X-Oprel-Token": token},
        json={"model": "fake-local", "stream": True, "enable_tools": list(enable), "conversation_id": CONV,
              "messages": [{"role": "user", "content": "draw something"}]},
    )
    events, text = [], ""
    for line in r.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        if chunk.get("oprel_event"):
            events.append(chunk["oprel_event"])
        for c in chunk.get("choices", []):
            text += c.get("delta", {}).get("content") or ""
    return r, model, events, text


def _results(events):
    return [e for e in events if e["type"] == "tool_result"]


CYL_AND_RECT = [
    {"id": "cyl", "shape": "cylinder", "params": {"radius": 1, "height": 2}},
    {"id": "rect", "shape": "rectangle", "params": {"width": 1.5, "depth": 1},
     "placement": {"relative_to": "cyl", "side": "right", "gap": 0.2}},
]


def test_draw_runs_without_approval_and_is_saved(client, token, monkeypatch):
    r, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", plan="cylinder + plate", objects=CYL_AND_RECT)]),
        AssistantTurn(content="Drew a cylinder with a plate to its right."),
    ])
    assert r.status_code == 200, r.text
    assert not [e for e in events if e["type"] == "approval_required"]
    (result,) = _results(events)
    assert result["ok"], result
    data = result["data"]
    assert data["scene_version"] == 1 and data["total_objects"] == 2
    rect = next(o for o in data["objects"] if o["id"] == "rect")
    assert rect["min"] == [1.2, 0.0, -0.5] and rect["max"] == [2.7, 0.002, 0.5]
    assert text == "Drew a cylinder with a plate to its right."

    # The model got the conventions and only the scene tools.
    system = model.seen[0]["messages"][0]["content"]
    assert "draw in a 3D scene" in system and "bottom-centre" in system
    assert set(model.seen[0]["tools"]) == {"scene_add_objects", "scene_update_objects", "scene_delete_objects",
                                           "scene_get_scene"}
    # ...and saw exact bounds in the tool result
    tool_msg = json.loads(model.seen[1]["messages"][-1]["content"])
    assert tool_msg["ok"] and tool_msg["objects"][1]["max"] == [2.7, 0.002, 0.5]

    scene = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()
    assert scene["version"] == 1 and [o["id"] for o in scene["objects"]] == ["cyl", "rect"]

    glb = client.get(f"/scene3d/{CONV}/scene.glb", headers={"X-Oprel-Token": token})
    assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
    assert glb.headers["x-scene-version"] == "1"
    loaded = trimesh.load(io.BytesIO(glb.content), file_type="glb")
    assert sorted(loaded.graph.nodes_geometry) == ["cyl", "rect"]


def test_bad_call_changes_nothing_and_tells_the_model_why(client, token, monkeypatch):
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "b", "shape": "box", "params": {"width": 1}},
        ])]),
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", n=1, objects=[
            {"id": "b", "shape": "box", "params": {"width": 1, "height": 1, "depth": 1}},
        ])]),
        AssistantTurn(content="Fixed."),
    ])
    first, second = _results(events)
    assert not first["ok"]
    assert "Nothing was changed" in first["data"]["error"] and "height" in first["data"]["error"]
    assert second["ok"] and second["data"]["scene_version"] == 1  # the failed call didn't bump the version


def test_update_and_delete_keep_dependents_in_place(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=CYL_AND_RECT)]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[
            {"id": "cyl", "params": {"radius": 2}, "color": "red"},
        ])]),
        AssistantTurn(content="", tool_calls=[_call("scene_delete_objects", n=1, ids=["cyl"])]),
        AssistantTurn(content="", tool_calls=[_call("scene_get_scene", n=2)]),
        AssistantTurn(content="done"),
    ])
    updated, deleted, listed = _results(events)
    assert updated["ok"]
    cyl = next(o for o in updated["data"]["objects"] if o["id"] == "cyl")
    assert cyl["size"] == [4.0, 2.0, 4.0]  # radius merged, height kept

    assert deleted["ok"] and deleted["data"]["deleted"] == ["cyl"]
    (rect,) = listed["data"]["objects"]
    # rect was placed next to cyl (radius 2): it keeps that spot as a fixed position
    assert rect["id"] == "rect" and "placement" not in rect
    assert rect["min"] == [2.2, 0.0, -0.5]


def test_many_writes_in_one_turn_never_ask_for_approval(client, token, monkeypatch):
    calls = [_call("scene_add_objects", n=i, objects=[
        {"id": f"b{i}", "shape": "box", "params": {"width": 0.1, "height": 0.1, "depth": 0.1}, "position": [i, 0, 0]},
    ]) for i in range(12)]
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=calls),
        AssistantTurn(content="12 boxes"),
    ])
    assert len(_results(events)) == 12 and all(r["ok"] for r in _results(events))
    assert not [e for e in events if e["type"] == "approval_required"]


def test_forgotten_parents_are_put_in_the_new_group(client, token, monkeypatch):
    # Qwen3 made the group, then forgot "parent" on every part.
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "table", "shape": "group", "position": [2, 0, 0]},
            {"id": "legs", "shape": "cylinder", "params": {"radius": 0.03, "height": 0.7},
             "pattern": {"type": "grid", "count": 2, "rows": 2, "spacing": [1.0, 0.4]}},
            {"id": "top", "shape": "box", "params": {"width": 1.2, "height": 0.03, "depth": 0.6}, "position": [0, 0.7, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["data"]["notes"] == ["Put 'legs', 'top' in group 'table'."]
    assert result["data"]["warnings"] == []
    table = next(o for o in result["data"]["objects"] if o["id"] == "table")
    assert table["min"] == [1.4, 0.0, -0.3]  # the parts moved with the group
    saved = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]
    assert {o["id"]: o.get("parent") for o in saved} == {"table": None, "legs": "table", "top": "table"}


def test_announced_fix_is_followed_through_once(client, token, monkeypatch):
    # Qwen3-8B: "...the legs extend beyond the table top. Let me update the scene." and then stopped.
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=CYL_AND_RECT)]),
        AssistantTurn(content="The plate is too far away. Let me update the scene."),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "rect", "placement": {"relative_to": "cyl", "side": "right", "gap": 0}},
        ])]),
        AssistantTurn(content="Moved the plate next to the cylinder."),
    ])
    assert [r["tool"] for r in _results(events)] == ["scene_add_objects", "scene_update_objects"]
    assert all(r["ok"] for r in _results(events))
    assert "Let me update the scene." in text and text.endswith("Moved the plate next to the cylinder.")
    nudge = model.seen[2]["messages"][-1]
    assert nudge["role"] == "user" and "Make that tool call now" in nudge["content"]


def test_follow_through_nudge_happens_at_most_once(client, token, monkeypatch):
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="I'll draw it now."),
        AssistantTurn(content="I will draw it now."),
    ])
    assert len(model.seen) == 2 and not _results(events)
    assert text.endswith("I will draw it now.")


def test_questions_are_not_nudged(client, token, monkeypatch):
    _, model, _, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="Should it be round or square? I'll draw it once you tell me."),
    ])
    assert len(model.seen) == 1


def test_let_me_know_is_not_an_announced_action(client, token, monkeypatch):
    # Qwen3-8B ended with this and got nudged into repeating itself.
    _, model, _, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="The table is done. Let me know if you'd like any further adjustments!"),
    ])
    assert len(model.seen) == 1


def test_older_drawing_steps_are_compacted_for_the_model(client, token, monkeypatch):
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", plan="p", objects=CYL_AND_RECT)]),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[{"id": "cyl", "color": "red"}])]),
        AssistantTurn(content="Done."),
    ])
    assert all(r["ok"] for r in _results(events))
    last_view = model.seen[2]["messages"]
    first_call = next(m for m in last_view if m.get("tool_calls"))
    assert first_call["tool_calls"][0]["function"]["arguments"] == "{}"
    first_result = json.loads(next(m for m in last_view if m["role"] == "tool")["content"])
    assert set(first_result) <= {"ok", "summary", "warnings", "notes", "scene_version"} and "objects" not in first_result
    latest_result = json.loads(last_view[-1]["content"])
    assert "objects" in latest_result  # the latest round stays complete
    # The stored history itself is untouched.
    assert "objects" in json.loads(model.seen[1]["messages"][-1]["content"])


def test_running_out_of_context_after_the_work_ends_with_a_summary(client, token, monkeypatch):
    from oprel.server.tools.adapters import ContextFullError

    class FillsUp(ScriptedModel):
        async def complete(self, messages, tools, params):
            if len(self.seen) == 1:
                self.seen.append({"messages": messages, "tools": []})
                raise ContextFullError("no room")
            return await super().complete(messages, tools, params)

    model = FillsUp([AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=CYL_AND_RECT)])])
    monkeypatch.setattr(loop, "resolve_adapter", lambda name: model)
    r = client.post("/v1/chat/completions", headers={"X-Oprel-Token": token},
                    json={"model": "m", "stream": False, "enable_tools": ["scene3d"], "conversation_id": CONV,
                          "messages": [{"role": "user", "content": "draw"}]})
    body = r.json()
    text = body["choices"][0]["message"]["content"]
    assert text.startswith("Done. Added cylinder 'cyl', rectangle 'rect'.") and "ran out of context" in text
    assert not [e for e in body["oprel_events"] if e["type"] == "error"]


def test_drawing_runs_at_a_capped_temperature(client, token, monkeypatch):
    model = ScriptedModel([AssistantTurn(content="hi")])
    monkeypatch.setattr(loop, "resolve_adapter", lambda name: model)
    client.post("/v1/chat/completions", headers={"X-Oprel-Token": token},
                json={"model": "m", "stream": False, "enable_tools": ["scene3d"], "temperature": 0.7,
                      "messages": [{"role": "user", "content": "draw"}]})
    assert model.seen[0]["temperature"] == 0.3
    assert model.seen[0]["thinking"] is False  # drawing skips the reasoning step on local models


# The user's table (chat_095ab5381eaa): top 3 cm above the legs, legs sticking out past the top.
FLOATING_TOP_TABLE = [
    {"shape": "group", "id": "table"},
    {"shape": "cylinder", "id": "leg", "params": {"radius": 0.025, "height": 0.69},
     "pattern": {"type": "radial", "count": 5, "radius": 0.35}, "parent": "table", "position": [0, 0, 0]},
    {"shape": "box", "id": "top", "params": {"width": 1.2, "height": 0.03, "depth": 0.6},
     "position": [0, 0.72, 0], "parent": "table"},
]


def test_engine_repairs_a_floating_top_and_legs_sticking_out(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=FLOATING_TOP_TABLE)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    data = result["data"]
    assert data["warnings"] == []
    assert data["notes"][0] == "Lowered 'top' 0.030 m so it rests on the part below it."
    assert data["notes"][1].startswith("Moved the 5 copies of 'leg' in so they fit under 'top' (radius 0.35 ->")
    by_id = {o["id"]: o for o in data["objects"]}
    assert by_id["top"]["min"][1] == by_id["leg"]["max"][1] == 0.69  # resting on the legs
    assert -0.3 <= by_id["leg"]["min"][2] and by_id["leg"]["max"][2] <= 0.3  # inside the top's depth
    # The fixes are saved in the recipe, so the panel shows the repaired table.
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["top"]["position"] == [0, 0.69, 0] and saved["leg"]["pattern"]["radius"] < 0.3


def test_grid_legs_are_pulled_in_and_intended_gaps_are_left_alone(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "table", "shape": "group"},
            {"id": "legs", "parent": "table", "shape": "cylinder", "params": {"radius": 0.03, "height": 0.7},
             "pattern": {"type": "grid", "count": 2, "rows": 2, "spacing": [1.6, 0.8]}},
            {"id": "top", "parent": "table", "shape": "box", "params": {"width": 1.2, "height": 0.03, "depth": 0.6},
             "placement": {"relative_to": "legs", "side": "top"}},
            {"id": "lamp", "shape": "sphere", "params": {"radius": 0.1}, "position": [0, 1.5, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    data = _results(events)[0]["data"]
    by_id = {o["id"]: o for o in data["objects"]}
    assert -0.6 <= by_id["legs"]["min"][0] and by_id["legs"]["max"][0] <= 0.6
    assert by_id["top"]["min"][1] == 0.7
    assert by_id["lamp"]["min"][1] == 1.5  # a top-level object hanging above is not 'fixed'
    assert any("'lamp' floats" in w for w in data["warnings"])


# Verbatim from Qwen3-8B ("dining table with four legs and chairs around it"): no ids, and the
# chairs refer to "table". It failed 8 times in a row before ids were named after shapes.
DINING_CALL = {"objects": [
    {"shape": "table", "params": {"width": 1.8, "depth": 1.2, "height": 0.8, "top": "rectangle", "legs": 4,
                                  "top_thickness": 0.05, "leg_radius": 0.05}, "position": [0, 0, 0]},
    {"shape": "chair", "pattern": {"type": "around", "count": 4, "relative_to": "table"}, "color": "brown"},
]}


def test_objects_without_ids_are_named_after_their_shape(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", **DINING_CALL)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    by_id = {o["id"]: o for o in result["data"]["objects"]}
    assert set(by_id) == {"table", "chair"} and by_id["chair"]["copies"] == 4
    assert result["data"]["warnings"] == []


def test_a_shape_name_reference_finds_the_only_object_of_that_shape(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "dining_table", "shape": "table"},
        ])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "chair", "pattern": {"type": "around", "relative_to": "table", "count": 2}},
        ])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    assert result["ok"] and result["data"]["notes"] == ["Read 'table' as 'dining_table' for 'chair'."]


def test_a_failing_call_repeated_unchanged_stops_the_turn(client, token, monkeypatch):
    bad = {"objects": [{"id": "b", "shape": "box", "params": {"width": 1}}]}
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", **bad)]),
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", n=1, **bad)]),
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", n=2, **bad)]),
        AssistantTurn(content="never reached"),
    ])
    results = _results(events)
    assert len(results) == 3 and not any(r["ok"] for r in results)
    assert "already failed" in results[1]["data"]["error"]
    assert len(model.seen) == 3  # stopped instead of asking the model again
    assert text.startswith("I couldn't finish") and "height" in text
    assert events[-1]["finish_reason"] == "error"


def test_several_things_on_one_table_are_spread_out(client, token, monkeypatch):
    # Verbatim from Qwen3-8B: everything placed {"side": "top"} of the table, so all in its centre.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "table", "id": "table", "params": {"width": 1.2, "depth": 0.6}},
            {"shape": "bowl", "id": "bowl", "placement": {"relative_to": "table", "side": "top"}},
            {"shape": "cup", "id": "cup1", "placement": {"relative_to": "table", "side": "top"}},
            {"shape": "cup", "id": "cup2", "placement": {"relative_to": "table", "side": "top"}},
            {"shape": "wine_glass", "id": "wine_glass", "placement": {"relative_to": "table", "side": "top"}},
            {"shape": "plant_pot", "id": "plant_pot", "placement": {"relative_to": "table", "side": "right", "gap": 0.2}},
        ])]),
        AssistantTurn(content="done"),
    ])
    data = _results(events)[0]["data"]
    assert any(n.startswith("Spread 'bowl', 'cup1', 'cup2', 'wine_glass'") for n in data["notes"])
    on_top = sorted((o for o in data["objects"] if o["id"] in ("bowl", "cup1", "cup2", "wine_glass")),
                    key=lambda o: o["min"][0])
    for a, b in zip(on_top, on_top[1:]):
        assert a["max"][0] <= b["min"][0]  # side by side, not inside each other
    assert all(-0.6 <= o["min"][0] and o["max"][0] <= 0.6 and o["min"][1] == 0.75 for o in on_top)


def test_follow_up_messages_see_what_is_already_drawn(client, token, monkeypatch):
    # The web UI sends only chat text, so without the scene in the system prompt Qwen3-8B
    # answered "reduce the bottom radius" by drawing a second vase.
    _, first, _, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "vase", "shape": "vase", "params": {"height": 0.4}},
        ])]),
        AssistantTurn(content="done"),
    ])
    assert "The 3D scene is empty." in first.seen[0]["messages"][0]["content"]
    _, second, _, _ = _chat(client, token, monkeypatch, [AssistantTurn(content="ok")])
    system = second.seen[0]["messages"][0]["content"]
    assert "Already in the 3D scene" in system and "do NOT add it again" in system
    assert '- vase: vase {"height":0.4}' in system and "max [" in system


def test_relisting_an_existing_object_updates_it_instead_of_failing(client, token, monkeypatch):
    # Verbatim from Qwen3-8B for "add a small table and put the vase on it": the vase is listed
    # again with its id. It used to fail and the model ended up adding a second vase.
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "params": {"base_radius": 0.08, "radius": 0.2, "neck_radius": 0.15, "top_radius": 0.3},
             "position": [0, 0, 0]},
        ])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "table", "id": "table", "params": {"width": 1.2, "depth": 1.2, "height": 0.8}},
            {"shape": "vase", "id": "vase", "params": {"base_radius": 0.05},
             "placement": {"relative_to": "table", "side": "top", "align": "center"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    assert result["data"]["notes"][0] == "'vase' was already there, so it was updated instead of adding a copy."
    saved = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]
    assert [o["id"] for o in saved] == ["vase", "table"]  # still one vase
    vase = saved[0]
    assert vase["params"] == {"base_radius": 0.05, "radius": 0.2, "neck_radius": 0.15, "top_radius": 0.3}
    assert "position" not in vase and vase["placement"]["relative_to"] == "table"
    by_id = {o["id"]: o for o in result["data"]["objects"]}
    assert by_id["vase"]["min"][1] == 0.8  # on the table


def test_a_new_vase_on_the_old_vases_spot_is_an_edit(client, token, monkeypatch):
    # Verbatim from Qwen3-8B for "bottom increase the radius to 2, top radius 1": no id, same spot.
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "params": {"base_radius": 0.08, "radius": 0.18, "neck_radius": 0.12, "top_radius": 0.25,
                                         "height": 1.2}, "position": [0, 0, 0]},
        ])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "params": {"base_radius": 2, "radius": 0.18, "neck_radius": 0.12, "top_radius": 1,
                                         "height": 1.2}, "position": [0, 0, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    data = _results(events)[0]["data"]
    assert data["notes"][0] == "'vase' was already there, so it was updated instead of adding a copy."
    saved = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]
    assert [o["id"] for o in saved] == ["vase"] and saved[0]["params"]["base_radius"] == 2
    # ...and the absurd result is pointed out to the model.
    assert any("'vase' is 4.00 m wide but only 1.20 m tall" in w and "base_radius 2 m" in w for w in data["warnings"])


def test_absurd_proportions_come_with_numbers_that_keep_the_ratios(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "params": {"base_radius": 2, "radius": 1, "neck_radius": 0.5, "top_radius": 1,
                                         "height": 1.2}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (warning,) = _results(events)[0]["data"]["warnings"]
    suggested = json.loads(warning.split("would be params ", 1)[1].rstrip("."))
    assert suggested == {"base_radius": 0.3, "radius": 0.15, "neck_radius": 0.075, "top_radius": 0.15}


def test_a_reply_that_ignores_warnings_gets_one_reminder(client, token, monkeypatch):
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "vase", "shape": "vase", "params": {"base_radius": 2, "top_radius": 1, "height": 1.2}},
        ])]),
        AssistantTurn(content="Done, the vase has a 2 m base."),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "vase", "params": {"base_radius": 0.3, "top_radius": 0.15}},
        ])]),
        AssistantTurn(content="Made the base twice the top at a vase-like size."),
    ])
    results = _results(events)
    assert [r["ok"] for r in results] == [True, True] and results[1]["data"]["warnings"] == []
    reminder = model.seen[2]["messages"][-1]
    assert reminder["role"] == "user" and "warnings you have not dealt with" in reminder["content"]
    assert "4.00 m wide" in reminder["content"]
    assert "2 m base" not in text  # the premature reply is not shown
    assert text == "Made the base twice the top at a vase-like size."


def test_the_same_warnings_are_not_pointed_out_twice(client, token, monkeypatch):
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "ball", "shape": "sphere", "params": {"radius": 0.2}, "position": [0, 2, 0]},
        ])]),
        AssistantTurn(content="Done."),
        AssistantTurn(content="The user asked for a floating ball, so I kept it."),
    ])
    assert len(model.seen) == 3
    assert text == "The user asked for a floating ball, so I kept it."


def test_an_update_that_changes_nothing_is_flagged(client, token, monkeypatch):
    # Seen with Qwen3-8B: for "bottom radius to 2" it resent the old values and said it was done.
    vase = {"shape": "vase", "params": {"base_radius": 0.02, "top_radius": 0.06, "height": 0.25}, "position": [0, 0, 0]}
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[vase])]),
        AssistantTurn(content="ok"),
    ])
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[vase])]),
        AssistantTurn(content="Updated the vase."),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "vase", "params": {"base_radius": 0.04}}, {"id": "vase", "position": [0, 0, 0]},
        ])]),
        AssistantTurn(content="Doubled the base."),
    ])
    first, second = _results(events)
    assert first["data"]["warnings"][0].startswith("'vase' did not change")
    assert "did not change" in model.seen[2]["messages"][-1]["content"]  # the reminder carried it
    # The real change is not flagged; the no-op one in the same call is ([0,0,0] = where it was).
    assert [w for w in second["data"]["warnings"] if "did not change" in w] == [
        "'vase' did not change: every value you sent is what it already had. Apply what the user asked "
        "(new numbers) or tell them you didn't change it."]


def test_another_vase_somewhere_else_is_still_added(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "position": [0, 0, 0]}, {"shape": "vase", "position": [0.5, 0, 0]},
        ])]),
        AssistantTurn(content="ok"),
    ])
    assert [o["id"] for o in _results(events)[0]["data"]["objects"]] == ["vase", "vase2"]


def test_reusing_an_id_for_a_different_shape_is_still_an_error(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[{"id": "a", "shape": "vase"}])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[{"id": "a", "shape": "chair"}])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    assert not result["ok"] and "already a vase" in result["data"]["error"]


def test_a_floating_vase_is_set_down(client, token, monkeypatch):
    # Verbatim from Qwen3-8B: a 1.5 m vase "positioned" by its centre, 0.75 m in the air.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "params": {"height": 1.5, "radius": 0.2, "neck_radius": 0.1}, "position": [0, 0.75, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    data = _results(events)[0]["data"]
    assert data["notes"] == ["Lowered 'vase' 0.750 m onto the ground (position is the bottom-centre)."]
    assert data["objects"][0]["min"][1] == 0.0 and data["warnings"] == []


def test_a_cup_floating_above_a_table_lands_on_the_table_and_hanging_primitives_stay(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "table", "shape": "table"},
            {"id": "cup", "shape": "cup", "position": [0, 1.2, 0]},
            {"id": "light", "shape": "sphere", "params": {"radius": 0.1}, "position": [2, 2, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    by_id = {o["id"]: o for o in _results(events)[0]["data"]["objects"]}
    assert by_id["cup"]["min"][1] == 0.75  # on the table top
    assert by_id["light"]["min"][1] == 2.0  # a plain shape may hang on purpose


def test_relative_to_the_scene_means_just_put_it_in_the_scene(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "vase", "placement": {"relative_to": "scene", "side": "center"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"] and "'scene' is not an object" in result["data"]["notes"][0]


def test_two_separate_identical_objects_get_no_axis_warning(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "shelf", "shape": "box", "params": {"width": 0.5, "height": 1, "depth": 0.3}},
            {"id": "v1", "shape": "vase", "placement": {"relative_to": "shelf", "side": "top"}},
            {"id": "v2", "shape": "vase", "position": [1, 0, 0]},
        ])]),
        AssistantTurn(content="done"),
    ])
    assert _results(events)[0]["data"]["warnings"] == []


def test_builtin_is_only_bound_when_named(client, token, monkeypatch):
    # "*" means "all connected apps": nothing is connected, so there are no tools at all.
    r, _, _, _ = _chat(client, token, monkeypatch, [AssistantTurn(content="hi")], enable=("*",))
    assert r.status_code == 400


def test_catalog_marks_it_built_in_and_connect_is_refused(client, token):
    catalog = client.get("/integrations/catalog", headers={"X-Oprel-Token": token}).json()
    entry = next(e for e in catalog if e["id"] == "scene3d")
    assert entry["requires_connection"] is False
    r = client.post("/integrations/scene3d/connect", headers={"X-Oprel-Token": token}, json={"values": {}})
    assert r.status_code == 400 and "built in" in r.json()["detail"]


def test_empty_scene_glb_is_204_and_clear_works(client, token, monkeypatch):
    assert client.get("/scene3d/nothing-here/scene.glb", headers={"X-Oprel-Token": token}).status_code == 204
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=CYL_AND_RECT)]),
        AssistantTurn(content="ok"),
    ])
    cleared = client.delete(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()
    assert cleared["objects"] == [] and cleared["version"] == 2
    assert client.get(f"/scene3d/{CONV}/scene.glb", headers={"X-Oprel-Token": token}).status_code == 204


def test_cuts_through_the_tools_and_in_the_follow_up_summary(client, token, monkeypatch):
    plate = {"id": "plate", "shape": "box", "params": {"width": 0.4, "height": 0.02, "depth": 0.3},
             "cuts": [{"shape": "cylinder", "params": {"radius": 0.05}, "position": [2, 0, 0]}]}
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[plate])]),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "plate", "cuts": [{"shape": "cylinder", "params": {"radius": 0.05}}]}])]),
        AssistantTurn(content="Drilled a hole through the middle of the plate."),
    ])
    missed, fixed = _results(events)
    # A cut that misses is a warning the model can act on (and it did).
    assert missed["ok"] and any("misses the object" in w for w in missed["data"]["warnings"])
    assert fixed["ok"] and not fixed["data"].get("warnings")

    # The next message sees the cuts, so "add another hole" can resend the whole list.
    _, model, _, _ = _chat(client, token, monkeypatch, [AssistantTurn(content="ok")])
    system = model.seen[0]["messages"][0]["content"]
    assert '- plate: box' in system and 'cuts [{"shape":"cylinder","params":{"radius":0.05}}]' in system

    # Removing the cuts gives the solid plate back.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[{"id": "plate", "remove": ["cuts"]}])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    assert result["ok"]
    scene = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()
    assert "cuts" not in scene["objects"][0]


def test_update_that_drops_earlier_cuts_is_flagged(client, token, monkeypatch):
    hole = {"shape": "cylinder", "params": {"radius": 0.03}}
    corners = {"shape": "cylinder", "params": {"radius": 0.004},
               "pattern": {"type": "grid", "count": 2, "rows": 2, "spacing": [0.24, 0.24]}}
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "plate", "shape": "box", "params": {"width": 0.3, "height": 0.01, "depth": 0.3}, "cuts": [hole]}])]),
        AssistantTurn(content="ok"),
    ])
    # "add 4 screw holes": only the new holes sent, then fixed after the warning.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[{"id": "plate", "cuts": [corners]}])]),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "plate", "cuts": [hole, corners]}])]),
        AssistantTurn(content="Added 4 screw holes."),
    ])
    dropped, fixed = _results(events)
    assert any("replaced 1 earlier cut(s) (cylinder)" in w for w in dropped["data"]["warnings"])
    assert not fixed["data"]["warnings"]

    # Clearing the cuts on purpose is not flagged.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[{"id": "plate", "remove": ["cuts"]}])]),
        AssistantTurn(content="ok"),
    ])
    assert not _results(events)[0]["data"]["warnings"]


def test_solid_object_named_like_a_hole_is_flagged(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "plate", "shape": "rectangle", "params": {"width": 0.3, "depth": 0.3, "thickness": 0.01}}])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "box", "params": {"width": 0.1, "height": 0.1, "depth": 0.1}, "label": "screw_holes"}])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    # Overlapping the plate, so it becomes a hole in it (right through: it spans the plate's thickness).
    assert any("a hole in 'plate' (right through)" in n for n in result["data"]["notes"])
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert set(saved) == {"plate"} and len(saved["plate"]["cuts"]) == 1


def test_solid_window_inside_a_wall_is_flagged_but_a_door_on_its_own_is_not(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "wall", "shape": "box", "params": {"width": 4, "height": 2.5, "depth": 0.2}},
            {"id": "window", "shape": "box", "params": {"width": 1, "height": 1.2, "depth": 0.2}, "position": [1, 0.9, 0]},
            {"id": "door", "shape": "box", "params": {"width": 0.9, "height": 2, "depth": 0.04}, "position": [0, 0, 2]},
        ])]),
        AssistantTurn(content="ok"),
    ])
    data = _results(events)[0]["data"]
    assert any("Made 'window' a hole in 'wall' (right through)" in n for n in data["notes"])
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert "window" not in saved and "depth" not in saved["wall"]["cuts"][0]["params"]  # through the wall
    assert "door" in saved  # a door panel on its own is a real thing


def test_plate_between_two_cylinders_follows_and_survives_deleting_one(client, token, monkeypatch):
    big = {"id": "big", "shape": "cylinder", "params": {"radius": 0.2, "height": 1.0}}
    thin = {"id": "thin", "shape": "cylinder", "params": {"radius": 0.07, "height": 1.1},
            "placement": {"relative_to": "big", "side": "left", "gap": 0.15}}
    plate = {"id": "plate", "shape": "box", "params": {"height": 0.2, "depth": 0.02},
             "placement": {"between": ["thin", "big"]}}
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[big, thin, plate])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    assert result["ok"] and not result["data"]["warnings"]

    # "more space": only the gap changes; the plate still reaches both centres.
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[
            {"id": "thin", "placement": {"relative_to": "big", "side": "left", "gap": 0.4}}])]),
        AssistantTurn(content="ok"),
    ])
    system = model.seen[0]["messages"][0]["content"]
    assert "- plate: box" in system and "between thin and big" in system
    assert _results(events)[0]["ok"]
    scene = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()
    assert scene["objects"][2]["placement"] == {"between": ["thin", "big"]}

    # Deleting one cylinder keeps the plate exactly where and how big it was.
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_delete_objects", ids=["thin"])]),
        AssistantTurn(content="ok"),
    ])
    plate_after = next(o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]
                       if o["id"] == "plate")
    assert "placement" not in plate_after
    assert plate_after["params"]["width"] == pytest.approx(0.67) and plate_after["position"] == [-0.335, 0.0, 0.0]


def test_summary_shows_how_objects_are_placed():
    from oprel.integrations.scene3d.tools import _placement_words
    assert _placement_words({"relative_to": "big", "side": "left", "gap": 0.15}) == " left of big gap 0.15"
    assert _placement_words({"between": ["thin", "big"], "vertical": "top"}) == " between thin and big"
    assert _placement_words(None) == ""


def test_new_warnings_after_a_fix_get_a_second_reminder(client, token, monkeypatch):
    # Live Qwen3-8B: fixing the thin cylinder raised "the plate touches only one", then it said "done".
    big = {"id": "big", "shape": "cylinder", "params": {"radius": 0.2, "height": 1}}
    thin = {"id": "thin", "shape": "cylinder", "params": {"radius": 0.07, "height": 1.1}, "position": [-0.15, 0, 0]}
    # Off the midpoint, so the midpoint repair doesn't apply and the warning path is exercised.
    plate = {"id": "plate", "shape": "box", "params": {"width": 0.14, "height": 0.2, "depth": 0.02},
             "position": [-0.03, 0, 0], "label": "Joining plate"}
    _, model, events, text = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[big, thin, plate])]),
        AssistantTurn(content="Done."),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "thin", "placement": {"relative_to": "big", "side": "left", "gap": 0.15}}])]),
        AssistantTurn(content="Done, they are joined."),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=2, updates=[
            {"id": "plate", "placement": {"between": ["thin", "big"]}}])]),
        AssistantTurn(content="The plate now joins both cylinders."),
    ])
    first, second, third = _results(events)
    assert any("stands inside" in w for w in first["data"]["warnings"])
    assert any("touches only 'big'" in w for w in second["data"]["warnings"])
    assert third["data"]["warnings"] == []
    assert text == "The plate now joins both cylinders."
    # Moving it "between" dropped the old 14 cm width, so it reaches from centre to centre.
    plate_now = next(o for o in third["data"]["objects"] if o["id"] == "plate")
    assert plate_now["min"][0] == pytest.approx(-0.42) and plate_now["max"][0] == pytest.approx(0)


def test_plate_drawn_at_the_midpoint_becomes_between_and_follows_the_cylinders(client, token, monkeypatch):
    # Live Qwen3-8B, unlabelled: thin cylinder 15 cm from the big one's centre, plate at the midpoint.
    objects = [{"shape": "cylinder", "params": {"radius": 0.2, "height": 1}, "position": [0, 0, 0]},
               {"shape": "cylinder", "params": {"radius": 0.07, "height": 1.1}, "position": [-0.15, 0, 0]},
               {"shape": "box", "params": {"width": 0.15, "height": 0.2, "depth": 0.02}, "position": [-0.075, 0, 0]}]
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=objects)]),
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", n=1, updates=[
            {"id": "cylinder2", "placement": {"relative_to": "cylinder", "side": "left", "gap": 0.15}}])]),
        AssistantTurn(content="Done."),
    ])
    first, second = _results(events)
    assert any("Placed 'box' between" in n for n in first["data"]["notes"])
    assert second["data"]["warnings"] == []
    # "more spacing" as {"gap": 0.4} alone keeps side and reference; the plate still joins both.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[
            {"id": "cylinder2", "placement": {"gap": 0.4}}])]),
        AssistantTurn(content="Done."),
    ])
    (result,) = _results(events)
    assert result["ok"] and result["data"]["warnings"] == []
    scene = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()
    by_id = {o["id"]: o for o in scene["objects"]}
    assert by_id["cylinder2"]["placement"] == {"relative_to": "cylinder", "side": "left", "gap": 0.4}
    assert by_id["box"]["placement"] == {"between": ["cylinder", "cylinder2"]}
    assert by_id["box"]["params"] == {"height": 0.2, "depth": 0.02}


def test_coffee_table_between_two_sofas_is_left_alone():
    from oprel.integrations.scene3d.engine import compile_scene
    from oprel.integrations.scene3d.repair import join_midpoint_boxes
    objects = [{"id": "s1", "shape": "sofa", "position": [-1.5, 0, 0]}, {"id": "s2", "shape": "sofa", "position": [1.5, 0, 0]},
               {"id": "coffee", "shape": "box", "params": {"width": 1, "height": 0.4, "depth": 0.6}, "position": [0, 0, 0]}]
    assert join_midpoint_boxes(objects, compile_scene(objects)) == []


THREE_PARTS = [
    {"id": "big", "shape": "cylinder", "params": {"radius": 0.2, "height": 1}},
    {"id": "thin", "shape": "cylinder", "params": {"radius": 0.07, "height": 1.1},
     "placement": {"relative_to": "big", "side": "left", "gap": 0.15}},
    {"id": "plate", "shape": "box", "params": {"height": 0.2, "depth": 0.02}, "placement": {"between": ["thin", "big"]}},
]


def test_make_it_one_solid_with_an_empty_merged_group(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=THREE_PARTS)]),
        AssistantTurn(content="ok"),
    ])
    # "make it one solid part": the model adds just the merged group; the engine fills it.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "part", "shape": "group", "merge": True}])]),
        AssistantTurn(content="Merged into one solid."),
    ])
    (result,) = _results(events)
    assert result["ok"] and not result["data"]["warnings"]
    assert any("in merged group 'part'" in n for n in result["data"]["notes"])
    objects = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert all(objects[i]["parent"] == "part" for i in ("big", "thin", "plate"))
    glb = trimesh.load(io.BytesIO(client.get(f"/scene3d/{CONV}/scene.glb", headers={"X-Oprel-Token": token}).content),
                       file_type="glb")
    assert sorted(glb.graph.nodes_geometry) == ["part"]


def test_merge_sent_on_one_object_merges_everything(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=THREE_PARTS)]),
        AssistantTurn(content="ok"),
    ])
    _, model, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[{"id": "big", "merge": True}])]),
        AssistantTurn(content="ok"),
    ])
    (result,) = _results(events)
    assert result["ok"] and any("into one solid, group 'part'" in n for n in result["data"]["notes"])
    _, model, _, _ = _chat(client, token, monkeypatch, [AssistantTurn(content="ok")])
    assert "- part: group merged (one solid)" in model.seen[0]["messages"][0]["content"]


def test_canvas_merge_button_and_stl_download(client, token, monkeypatch):
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=THREE_PARTS)]),
        AssistantTurn(content="ok"),
    ])
    h = {"X-Oprel-Token": token}
    r = client.post(f"/scene3d/{CONV}/merge", headers=h, json={"merge": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["merged"] == {"part": {"bodies": 1, "parts": ["big", "thin", "plate"]}} and body["warnings"] == []

    stl = client.get(f"/scene3d/{CONV}/scene.stl", headers=h)
    assert stl.status_code == 200 and stl.headers["x-solid-bodies"] == "1" and stl.headers["x-solid-watertight"] == "true"
    assert trimesh.load(io.BytesIO(stl.content), file_type="stl").is_watertight

    # Split again: the group stays, its parts are separate meshes.
    r = client.post(f"/scene3d/{CONV}/merge", headers=h, json={"merge": False, "group": "part"})
    assert r.status_code == 200 and r.json()["merged"] == {}
    assert client.post(f"/scene3d/{CONV}/merge", headers=h, json={"merge": True, "group": "big"}).status_code == 400


def test_unnamed_pipe_run_joins_each_part_to_the_one_before(client, token, monkeypatch):
    # Seen with Qwen3-8B: no ids, every part joined to "pipe" / "elbow" (= the first of each).
    run = [{"shape": "pipe", "params": {"length": 1, "radius": 0.05}}]
    for shape, ref in [("elbow", "pipe"), ("pipe", "elbow"), ("elbow", "pipe"), ("pipe", "elbow")]:
        params = {"radius": 0.05} if shape == "elbow" else {"length": 0.5, "radius": 0.05}
        run.append({"shape": shape, "params": params, "placement": {"relative_to": ref, "side": "end"}})
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=run)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    assert result["data"]["warnings"] == []
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["elbow2"]["placement"]["relative_to"] == "pipe2"
    assert saved["pipe3"]["placement"]["relative_to"] == "elbow2"


def test_pipe_parts_listed_without_placement_are_joined_into_a_run(client, token, monkeypatch):
    # Seen with Qwen3-8B: pipe, elbow, pipe listed with no position or placement, all at the origin.
    run = [{"shape": "pipe", "params": {"length": 1, "radius": 0.05}}, {"shape": "elbow", "params": {"radius": 0.05}},
           {"shape": "pipe", "params": {"length": 0.5, "radius": 0.05}}]
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=run)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["elbow"]["placement"] == {"relative_to": "pipe", "side": "end"}
    assert saved["pipe2"]["placement"] == {"relative_to": "elbow", "side": "end"}
    by_id = {o["id"]: o for o in result["data"]["objects"]}
    assert by_id["pipe2"]["max"][1] > 0.5  # the last pipe goes up after the elbow


def test_merge_on_a_shape_wraps_it_and_its_parts_in_a_merged_group(client, token, monkeypatch):
    # Seen with Qwen3-8B, "a bowl with two handles": merge on the bowl, handles parented to it.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "bowl", "shape": "bowl", "merge": True},
            {"id": "handle", "shape": "handle", "parent": "bowl", "params": {"height": 0.04},
             "placement": {"relative_to": "bowl", "side": "right", "vertical": "top"}},
            {"id": "handle2", "shape": "handle", "parent": "bowl", "params": {"height": 0.04},
             "placement": {"relative_to": "bowl", "side": "left", "vertical": "top"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    assert result["data"]["warnings"] == []
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["bowl_solid"] == {"id": "bowl_solid", "shape": "group", "merge": True}
    assert saved["bowl"]["parent"] == "bowl_solid" and "merge" not in saved["bowl"]


def test_handle_without_a_height_is_sized_to_a_big_vase(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "vase", "shape": "vase", "params": {"height": 1.2, "radius": 0.2}},
            {"id": "handle", "shape": "handle", "params": {"style": "box"},
             "placement": {"relative_to": "vase", "side": "right"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    h = {o["id"]: o for o in result["data"]["objects"]}["handle"]
    assert h["max"][1] - h["min"][1] > 0.5  # half the vase, not 7 cm


def test_handles_given_as_cuts_are_added_instead(client, token, monkeypatch):
    # Qwen3-8B, "a curvy vase with smooth handles on both sides": the handles as cuts.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "vase", "shape": "vase", "cuts": [{"shape": "handle", "position": [0.1, 0.2, 0]},
                                                     {"shape": "handle", "position": [-0.1, 0.2, 0]}]},
            {"id": "box", "shape": "box", "params": {"width": 0.3, "height": 0.2, "depth": 0.2},
             "position": [1, 0, 0], "cuts": [{"shape": "handle", "params": {"style": "box"}}]},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["vase"]["params"]["handles"] == 2 and "cuts" not in saved["vase"]
    assert saved["box_handle"]["shape"] == "handle" and saved["box_handle"]["params"]["style"] == "box"
    assert saved["box_handle"]["placement"]["relative_to"] == "box"


def test_hint_example_cuts_match_the_system_hint():
    from oprel.integrations.scene3d import SYSTEM_HINT
    from oprel.integrations.scene3d.tools import HINT_EXAMPLE_CUTS
    flat = SYSTEM_HINT.replace("\\n", "").replace("\n", " ")
    assert json.dumps(HINT_EXAMPLE_CUTS)[1:-1] in flat


def test_example_cuts_copied_into_an_edit_are_left_out(client, token, monkeypatch):
    # Verbatim from Qwen3-8B, asked "I don't need a handle for the bowl".
    _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "bowl", "shape": "bowl", "params": {"handles": 2}}])]),
        AssistantTurn(content="ok"),
    ])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[
            {"id": "bowl", "shape": "bowl", "params": {"handles": 0},
             "cuts": [{"shape": "cylinder", "params": {"radius": 0.03, "height": 0.1}},
                      {"shape": "cylinder", "params": {"radius": 0.004},
                       "pattern": {"type": "grid", "count": 2, "rows": 2, "spacing": [0.24, 0.24]}}]}])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved["bowl"]["params"]["handles"] == 0 and "cuts" not in saved["bowl"]


def test_pipe_run_listed_by_kind_is_not_chained_in_list_order(client, token, monkeypatch):
    # Verbatim shape of Qwen3-8B's retry: all pipes, then the fittings, no placements.
    run = [{"shape": "pipe", "params": {"length": 1, "radius": 0.025}},
           {"shape": "pipe", "params": {"length": 0.5, "radius": 0.025}},
           {"shape": "elbow", "params": {"radius": 0.025}}]
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=run)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    assert any("are not joined" in w and '"side": "end"' in w for w in result["data"]["warnings"])
    saved = client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]
    assert not any(o.get("placement") for o in saved)


def test_kitchen_counter_with_sink_vase_and_mug(client, token, monkeypatch):
    # Qwen3-8B, "a kitchen counter ... a round sink hole 40 cm across cut into the top, a vase with two
    # handles on the left end, a mug with a handle on the right end": the sink as its own cylinder
    # cut away from itself and merged, everyday shape names. Rejected three times before.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "counter", "shape": "counter", "params": {"width": 2, "height": 0.9, "depth": 0.6}},
            {"id": "sink_hole", "shape": "cylinder", "params": {"radius": 0.2, "height": 0.9}, "merge": True,
             "cuts": [{"shape": "cylinder", "params": {"radius": 0.2}}]},
            {"id": "vase", "shape": "vase", "params": {"handles": 2},
             "placement": {"relative_to": "counter", "side": "top", "align": "left"}},
            {"id": "mug", "shape": "mug", "placement": {"relative_to": "counter", "side": "top", "align": "right"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert set(saved) == {"counter", "vase", "mug"}
    assert saved["counter"]["shape"] == "box" and saved["mug"]["shape"] == "cup" and saved["mug"]["params"]["handle"]
    (cut,) = saved["counter"]["cuts"]
    assert cut["params"] == {"radius": 0.2} and cut["position"][1] == pytest.approx(0.45)  # through the top
    objs = {o["id"]: o for o in result["data"]["objects"]}
    assert objs["vase"]["min"][1] == pytest.approx(0.9) and objs["mug"]["min"][1] == pytest.approx(0.9)


def test_one_broken_object_does_not_stop_the_rest(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "table", "shape": "table"},
            {"id": "spring", "shape": "spring", "params": {"radius": 0.03, "height": 0.05, "coils": 10}},
            {"id": "vase", "shape": "vase", "placement": {"relative_to": "table", "side": "top"}},
            {"id": "tag", "shape": "box", "params": {"width": 0.02, "height": 0.02, "depth": 0.02},
             "placement": {"relative_to": "spring", "side": "top"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    warnings = result["data"]["warnings"]
    assert any(w.startswith("NOT ADDED: 'spring' (spring): the coils would touch") for w in warnings)
    assert any("NOT ADDED: 'tag' needs 'spring'" in w for w in warnings)
    saved = {o["id"] for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert saved == {"table", "vase"}


def test_counter_retry_verbatim_cut_object_and_things_beside_lifted(client, token, monkeypatch):
    # Verbatim from Qwen3-8B's first call: the sink as {"shape": "cut", ...} on the counter's top, the
    # vase and mug "left" / "right" of it lifted by 0.45 (meant: on the counter at its ends).
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "box", "id": "counter", "params": {"width": 2, "height": 0.9, "depth": 0.6}, "position": [0, 0, 0]},
            {"shape": "cut", "id": "sink_cut", "params": {"shape": "cylinder", "params": {"radius": 0.2}},
             "placement": {"relative_to": "counter", "side": "top", "toward": "down", "offset": [0, 0.45, 0]}},
            {"shape": "vase", "id": "vase", "params": {"height": 0.5, "radius": 0.15, "neck_radius": 0.1,
                                                       "base_radius": 0.15, "top_radius": 0.1, "handles": 2},
             "placement": {"relative_to": "counter", "side": "left", "toward": "left", "offset": [-0.3, 0.45, 0]}},
            {"shape": "cup", "id": "mug", "params": {"height": 0.3, "radius": 0.08, "handle": True},
             "placement": {"relative_to": "counter", "side": "right", "toward": "right", "offset": [0.3, 0.45, 0]}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert set(saved) == {"counter", "vase", "mug"}
    (cut,) = saved["counter"]["cuts"]
    assert cut["shape"] == "cylinder" and cut["params"] == {"radius": 0.2}  # right through the top
    objs = {o["id"]: o for o in result["data"]["objects"]}
    assert objs["vase"]["min"][1] == pytest.approx(0.9) and objs["vase"]["min"][0] == pytest.approx(-1.0)
    assert objs["mug"]["min"][1] == pytest.approx(0.9) and objs["mug"]["max"][0] == pytest.approx(1.0)
    assert not any("floats" in w for w in result["data"]["warnings"])


def test_hole_placed_beside_the_object_it_names_becomes_a_hole_in_it(client, token, monkeypatch):
    # Qwen3-8B's retry: a "sink_hole" cylinder placed "left" of the counter with a gap.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"shape": "box", "id": "counter", "params": {"width": 2, "height": 0.9, "depth": 0.6}},
            {"shape": "cylinder", "id": "sink_hole", "params": {"radius": 0.2, "height": 0.9},
             "placement": {"relative_to": "counter", "side": "left", "gap": 0.01}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert set(saved) == {"counter"} and saved["counter"]["cuts"][0]["position"][0] == pytest.approx(0)


def test_pipe_with_flanges_listed_after_it_gets_one_on_each_end(client, token, monkeypatch):
    # "a DN50 pipe with flanges on both ends", listed pipe, flange, flange: the second flange goes on
    # the pipe's start, not stacked on the first.
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "p", "shape": "pipe", "params": {"length": 1, "size": "DN50"}, "position": [0, 0.1, 0]},
            {"id": "f1", "shape": "flange", "params": {"size": "DN50"}},
            {"id": "f2", "shape": "flange", "params": {"size": "DN50"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    objs = {o["id"]: o for o in result["data"]["objects"]}
    assert objs["f1"]["min"][0] == pytest.approx(0.5) and objs["f2"]["max"][0] == pytest.approx(-0.5)
    assert result["data"]["warnings"] == []


def test_bolt_hole_cut_by_bolt_size_is_saved_and_drawn(client, token, monkeypatch):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
            {"id": "plate", "shape": "box", "params": {"width": 0.1, "height": 0.01, "depth": 0.06},
             "cuts": [{"bolt": "M10"}]},
            {"id": "b", "shape": "screw", "params": {"size": "M10", "length": 0.03},
             "placement": {"relative_to": "plate", "side": "top"}},
            {"id": "n", "shape": "nut", "params": {"size": "M10"}, "placement": {"relative_to": "b", "side": "bottom"}},
        ])]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    assert result["data"]["warnings"] == []
    objs = {o["id"]: o for o in result["data"]["objects"]}
    assert objs["b"]["shape"] == "bolt" and objs["n"]["max"][1] == pytest.approx(0.0)

def _draw(client, token, monkeypatch, objects):
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=objects)]),
        AssistantTurn(content="done"),
    ])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    return result["data"], {o["id"]: o for o in result["data"]["objects"]}, saved


def test_bolt_centred_in_a_plate_verbatim_goes_through_a_drilled_hole(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "an M10 hex bolt through the middle and a nut under it", the bolt
    # centred inside the plate (side center, vertical center) and no hole.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "plate", "params": {"width": 0.1, "height": 0.01, "depth": 0.06}, "position": [0, 0, 0],
         "color": "#888888"},
        {"shape": "bolt", "id": "bolt", "params": {"size": "M10", "length": 0.05}, "position": [0, 0.005, 0],
         "placement": {"relative_to": "plate", "side": "center", "vertical": "center"}},
        {"shape": "nut", "id": "nut", "params": {"size": "M10"}, "position": [0, 0.01, 0],
         "placement": {"relative_to": "bolt", "side": "bottom"}}])
    assert data["warnings"] == []
    assert saved["plate"]["cuts"] == [{"bolt": "M10", "position": [0.0, 0, 0.0]}]
    assert objs["bolt"]["min"][1] == pytest.approx(0.01 - 0.05)  # head on the plate, shank through it
    assert objs["nut"]["max"][1] == pytest.approx(0.0)           # tight under the plate


def test_corner_screws_under_a_plate_verbatim_bolt_it_down_from_the_top(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "bolted down with four M8 socket screws, one near each corner":
    # side "bottom" and the corner spots as positions (ignored next to a placement).
    screws = [{"shape": "bolt", "id": f"bolt{i + 1}", "params": {"size": "M8", "length": 0.05}, "position": [x, 0, z],
               "placement": {"relative_to": "base_plate", "side": "bottom", "toward": t}}
              for i, (x, z, t) in enumerate([(0.05, 0.05, "front"), (0.05, -0.05, "back"), (-0.05, 0.05, "left"),
                                             (-0.05, -0.05, "right")])]
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "base_plate", "params": {"width": 0.2, "height": 0.01, "depth": 0.2}, "position": [0, 0, 0],
         "color": "#888888"}, *screws])
    assert data["warnings"] == []
    assert len(saved["base_plate"]["cuts"]) == 4
    for i, (x, z) in enumerate([(0.05, 0.05), (0.05, -0.05), (-0.05, 0.05), (-0.05, -0.05)]):
        o = objs[f"bolt{i + 1}"]
        assert (o["min"][0] + o["max"][0]) / 2 == pytest.approx(x, abs=1e-3)
        assert (o["min"][2] + o["max"][2]) / 2 == pytest.approx(z, abs=1e-3)
        assert o["max"][1] == pytest.approx(0.01 + 0.0053)  # hex head on top of the plate


def test_gears_drawn_apart_verbatim_mesh(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "two meshing spur gears ... 30 and 15 teeth, module 2", 1.5 m apart.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "gear", "params": {"teeth": 30, "module": 2, "thickness": 0.1}, "position": [0, 0, 0],
         "rotation": [0, 0, 0], "label": "Gear 1"},
        {"shape": "gear", "params": {"teeth": 15, "module": 2, "thickness": 0.1}, "position": [1.5, 0, 0],
         "rotation": [0, 0, 0], "label": "Gear 2"}])
    assert saved["gear2"]["placement"] == {"relative_to": "gear", "side": "right"}
    assert objs["gear2"]["min"][0] < objs["gear"]["max"][0]  # teeth in each other's gaps
    assert data["warnings"] == []


def test_gear_train_with_merge_on_each_verbatim(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "three gears with 20, 40 and 20 teeth, module 1.5, side by side".
    gear = {"shape": "gear", "merge": True}
    data, objs, saved = _draw(client, token, monkeypatch, [
        {**gear, "params": {"teeth": z, "module": 1.5, "thickness": 0.2, "helix_angle": 0, "axis": "z"},
         "position": [x, 0, 0]} for z, x in ((20, 0), (40, 1.5), (20, 3))])
    assert set(saved) == {"gear", "gear2", "gear3"}  # no merged groups of one gear
    assert saved["gear3"]["placement"] == {"relative_to": "gear2", "side": "right"}
    assert saved["gear"]["position"][1] > 0  # lifted so the 40-tooth gear stands on the ground
    assert data["warnings"] == []


def test_flanges_on_a_pipe_on_the_floor_verbatim_lift_the_run(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "a 1 m DN50 pipe with flanges on both ends"; the flanges went
    # 5 cm into the floor.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "pipe", "params": {"length": 1, "size": "DN50"}},
        {"shape": "flange", "params": {"size": "DN50"}, "placement": {"relative_to": "pipe", "side": "start"}},
        {"shape": "flange", "params": {"size": "DN50"}, "placement": {"relative_to": "pipe", "side": "end"}}])
    assert data["warnings"] == []
    assert objs["flange"]["min"][1] == pytest.approx(0.0, abs=1e-4)
    assert saved["pipe"]["position"][1] == pytest.approx((0.165 - 0.0603) / 2, abs=1e-3)

def test_bolt_and_nut_parented_to_the_plate_verbatim(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live, second run): bolt and nut as parts of the plate (by its label),
    # with positions and no placement; the bolt stood up out of the middle of the plate.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "params": {"width": 0.1, "height": 0.01, "depth": 0.06}, "position": [0, 0, 0],
         "label": "Steel plate"},
        {"shape": "bolt", "params": {"size": "M10", "length": 0.05}, "position": [0, 0.005, 0], "parent": "Steel plate",
         "label": "M10 hex bolt"},
        {"shape": "nut", "params": {"size": "M10"}, "position": [0, 0.01, 0], "parent": "Steel plate", "label": "Nut"}])
    assert data["warnings"] == []
    assert saved["bolt"]["placement"] == {"relative_to": "box", "side": "top"}
    assert saved["nut"]["placement"] == {"relative_to": "bolt", "side": "bottom"}
    assert saved["box"]["cuts"] == [{"bolt": "M10", "position": [0.0, 0, 0.0]}]
    assert objs["bolt"]["min"][1] == pytest.approx(0.01 - 0.05) and objs["nut"]["max"][1] == pytest.approx(0.0)

def test_clamped_plates_laid_out_by_coordinates_verbatim_stack_the_fasteners(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "clamp two plates ... with an M12 bolt, a washer under the head and a
    # nut underneath": one merged group, bolt, washer and nut all at [0, 0.005, 0].
    group = {"parent": "clamp_group"}
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "clamp_group", "merge": True},
        {**group, "shape": "box", "id": "plate1", "params": {"width": 0.08, "height": 0.01, "depth": 0.08}, "position": [0, 0, 0]},
        {**group, "shape": "box", "id": "plate2", "params": {"width": 0.08, "height": 0.01, "depth": 0.08},
         "position": [0, 0.01, 0]},
        {**group, "shape": "bolt", "id": "bolt", "params": {"size": "M12", "length": 0.12}, "position": [0, 0.005, 0]},
        {**group, "shape": "washer", "id": "washer", "params": {"size": "M12"}, "position": [0, 0.005, 0]},
        {**group, "shape": "nut", "id": "nut", "params": {"size": "M12"}, "position": [0, 0.005, 0]}])
    assert saved["washer"]["placement"] == {"relative_to": "plate2", "side": "top"}
    assert saved["bolt"]["placement"] == {"relative_to": "washer", "side": "top"}
    assert saved["nut"]["placement"] == {"relative_to": "bolt", "side": "bottom"}
    assert objs["washer"]["min"][1] == pytest.approx(0.02) and objs["nut"]["max"][1] == pytest.approx(0.0)
    assert saved["plate1"]["cuts"] and saved["plate2"]["cuts"]  # drilled through both
    assert data["warnings"] == []


def test_helical_pair_with_the_same_hand_verbatim(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): "a pair of meshing helical gears, 24 and 12 teeth, module 3", both 30.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "gear", "params": {"teeth": 24, "module": 3, "helix_angle": 30}, "position": [0, 0, 0], "rotation": [0, 0, 0]},
        {"shape": "gear", "params": {"teeth": 12, "module": 3, "helix_angle": 30}, "position": [0.2, 0, 0], "rotation": [0, 0, 0]}])
    assert saved["gear2"]["params"]["helix_angle"] == -30
    assert data["warnings"] == []


def test_object_placed_relative_to_itself_verbatim_is_still_drawn(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): an L bracket placed relative to itself; it and the two screws on it
    # were refused, leaving three empty merged groups.
    screw = {"shape": "bolt", "params": {"size": "M6", "length": 0.04, "head": "hex"}, "rotation": [0, 0, 0],
             "placement": {"relative_to": "bracket", "side": "bottom", "toward": "down"}, "merge": True}
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "bracket", "params": {"width": 0.06, "height": 0.04, "depth": 0.06}, "position": [0, 0, 0],
         "rotation": [0, 0, 0], "placement": {"relative_to": "bracket", "side": "bottom", "toward": "down"},
         "pattern": {"type": "linear", "count": 2, "step": [0.12, 0, 0]}, "merge": True},
        {**screw, "id": "screw1", "position": [0.03, 0.02, 0]},
        {**screw, "id": "screw2", "position": [0.03, 0.02, 0.12]}])
    assert "bracket" in saved and "screw1" in saved and "screw2" in saved
    assert not any("NOT ADDED" in w or "empty group" in w for w in data["warnings"])

def test_washer_placed_on_top_of_the_bolt_verbatim_goes_under_its_head(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live, second run of the clamp): plates by coordinates, the bolt at
    # [0, 0.005, 0], the washer "top" of the bolt (it floated above the head), the nut "bottom" of it.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "plate1", "params": {"width": 0.08, "height": 0.01, "depth": 0.08}, "position": [0, 0, 0]},
        {"shape": "box", "id": "plate2", "params": {"width": 0.08, "height": 0.01, "depth": 0.08}, "position": [0, 0.01, 0]},
        {"shape": "bolt", "id": "bolt", "params": {"size": "M12", "length": 0.05, "head": "hex"}, "position": [0, 0.005, 0]},
        {"shape": "washer", "id": "washer", "params": {"size": "M12"}, "position": [0, 0.005, 0],
         "placement": {"relative_to": "bolt", "side": "top"}},
        {"shape": "nut", "id": "nut", "params": {"size": "M12"}, "position": [0, 0.005, 0],
         "placement": {"relative_to": "bolt", "side": "bottom"}}])
    assert saved["washer"]["placement"] == {"relative_to": "plate2", "side": "top"}
    assert saved["bolt"]["placement"] == {"relative_to": "washer", "side": "top"}
    assert objs["washer"]["min"][1] == pytest.approx(0.02) and objs["bolt"]["max"][1] == pytest.approx(0.0225 + 0.0075)
    assert objs["nut"]["max"][1] == pytest.approx(0.0)
    assert data["warnings"] == []

def test_long_request_is_planned_first_then_drawn_from_the_plan(client, token, monkeypatch):
    plan = ("1. well | box | width 0.04 depth 0.04 height 0.02 | on the ground\n"
            "2. sprue | cylinder | radius_bottom 0.01 radius_top 0.015 height 0.25 | on top of well\n"
            "3. cup | cone | radius 0.015 radius_top 0.05 height 0.1 | on top of sprue")
    model = ScriptedModel([
        AssistantTurn(content=plan),
        # the engine draws the plan; the model only sees the result and replies
        AssistantTurn(content="Drew the sprue well, sprue and pouring cup."),
    ])
    monkeypatch.setattr(loop, "resolve_adapter", lambda name: model)
    text = ("Add a 4 cm square sprue well, a 25 cm tall sprue tapering from radius 1 cm to 1.5 cm on it, and a "
            "10 cm tall pouring cup cone from radius 1.5 cm to 5 cm on top")
    r = client.post("/v1/chat/completions", headers={"X-Oprel-Token": token}, json={
        "model": "fake-local", "stream": True, "enable_tools": ["scene3d"], "conversation_id": CONV,
        "messages": [{"role": "user", "content": text}]})
    events = [json.loads(line[6:])["oprel_event"] for line in r.text.splitlines()
              if line.startswith("data: ") and line != "data: [DONE]" and "oprel_event" in json.loads(line[6:])]
    assert events[0] == {"type": "plan", "text": plan}
    planning, drawing = model.seen[0], model.seen[1]
    assert planning["tools"] == []  # room to reason: no tool definitions
    assert "write only the plan" in planning["messages"][0]["content"]
    request = next(m["content"] for m in drawing["messages"] if m["role"] == "user")
    assert ("Plan (draw exactly this):\n" + plan + "\n\nThe plan is drawn already") in request
    assert "Example, " not in drawing["messages"][0]["content"]  # the planned hint, without the examples
    (result,) = _results(events)
    objs = {o["id"]: o for o in result["data"]["objects"]}
    assert objs["cup"]["min"][1] == pytest.approx(0.27) and result["data"]["warnings"] == []


def test_short_edit_is_not_planned(client, token, monkeypatch):
    _, model, events, _ = _chat(client, token, monkeypatch, [AssistantTurn(content="Nothing to draw.")])
    assert len(model.seen) == 1 and model.seen[0]["tools"]  # straight to the tool step
    assert not [e for e in events if e["type"] == "plan"]

def test_placement_naming_no_object_verbatim_is_left_out(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live, with a plan): placements with a side but no object; refused five times.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "box", "params": {"width": 0.3, "height": 0.06, "depth": 0.1}, "position": [0, 0, 0],
         "placement": {"side": "left", "align": "left", "gap": 0}},
        {"shape": "box", "id": "riser_box", "params": {"width": 0.1, "height": 0.15, "depth": 0.1},
         "position": [-0.2, 0, 0], "placement": {"side": "left", "align": "left", "gap": 0}}])
    assert "placement" not in saved["box"] and "placement" not in saved["riser_box"]
    assert objs["riser_box"]["max"][0] == pytest.approx(-0.15)  # its position: flush at the casting's left end
    assert data["warnings"] == []

@pytest.mark.parametrize("text,planned", [
    # the casting, live with Qwen3-8B: the two-part steps drew better without a plan
    ("Draw a casting box 30 cm long, 10 cm deep, 6 cm tall, with a riser box 10 x 10 cm and 15 cm tall on the "
     "ground at its left end, flush with it.", False),
    ("Add an ingate box 4 x 2 x 1.5 cm on the ground at the middle of the casting's right end, and a runner box "
     "2.5 cm wide, 2 cm tall, 22 cm long running front to back, its middle touching the ingate.", False),
    ("At the runner's front end add a 4 cm square, 2 cm tall sprue well, a 25 cm tall sprue tapering from radius "
     "1 cm at the bottom to 1.5 cm at the top on it, and a 10 cm tall pouring cup cone from radius 1.5 cm to 5 cm "
     "on top. Make everything one solid part.", True),
    ("Draw a table and a chair, then merge them into one solid", True),
    ("make it taller", False),
    # verbatim from the user: no draw word, a list of parts; it went unplanned and came out piled up
    ("Bracket, mm, one merged solid: an upright plate 80 tall 60 wide 5 thick on the left; a hub block 50x40x20 120 "
     "to the right; two bars 20x15 joining the top and bottom of the plate to the hub; an arm 180 long 30 wide 20 "
     "tall from the right side of the hub; two lugs 40 long 25 tall 10 thick with a 10 gap at the arm's end, with "
     "a 10 hole through both; a 25 hole through the hub.", True),
    ("What is the difference between a bolt, a screw, a stud and a rivet?", False),
])
def test_which_requests_are_planned(text, planned):
    from oprel.integrations.scene3d import integration
    assert integration.wants_plan(text) is planned


def test_clean_plan_casting_verbatim():
    # Verbatim from Qwen3-8B (live): the pouring cup listed twice, the second "on top of" the first
    # (a pointed cone), so two cups were drawn, touching at a tip, and the merge never fused.
    from oprel.integrations.scene3d.plan import clean_plan
    plan = (
        "4. sprue_well | box | width 0.04 height 0.02 depth 0.04 | at the front end of runner  \n"
        "5. sprue | cylinder | radius_bottom 0.01 radius_top 0.015 height 0.25 | on top of sprue_well at its front end  \n"
        "6. pouring_cup | cone | radius 0.015 height 0.1 | on top of sprue at its front end  \n"
        "7. pouring_cup | cone | radius_bottom 0.015 radius_top 0.05 height 0.1 | on top of pouring_cup at its front end  \n"
        "8. merge everything into one solid")
    assert clean_plan(plan).splitlines() == [
        "1. sprue_well | box | width 0.04 height 0.02 depth 0.04 | in front of runner",
        "2. sprue | cylinder | radius_bottom 0.01 radius_top 0.015 height 0.25 | on top of sprue_well at its front end",
        "3. pouring_cup | cone | radius 0.015 height 0.1 radius_bottom 0.015 radius_top 0.05 | "
        "on top of sprue at its front end",
        "after: merge everything into one solid"]


def test_clean_plan_keeps_a_good_plan():
    from oprel.integrations.scene3d.plan import clean_plan
    plan = ("1. desk | table | width 1.2 | on the ground\n"
            "2. lamp | lamp | | on top of desk at its left end\n"
            "3. hole in desk | cylinder | radius 0.02 | middle\n"
            "4. hole in desk | cylinder | radius 0.01 | front left corner\n"
            "after: merge everything into one solid")
    assert clean_plan(plan) == plan


def test_clean_plan_later_where_wins_unless_it_names_itself():
    from oprel.integrations.scene3d.plan import clean_plan
    plan = ("1. post | cylinder | radius 0.05 height 1 | on the ground\n"
            "2. cap | sphere | radius 0.05 | on the ground\n"
            "3. cap | sphere | radius 0.06 | on top of post")
    assert clean_plan(plan).splitlines()[1] == "2. cap | sphere | radius 0.06 | on top of post"


def test_reference_by_a_word_of_the_id(client, token, monkeypatch):
    # Live: the plan called it "casting", the drawing had named it 'casting_box'.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"id": "casting_box", "shape": "box", "params": {"width": 0.3, "height": 0.06, "depth": 0.1}},
        {"id": "ingate", "shape": "box", "params": {"width": 0.04, "height": 0.015, "depth": 0.02},
         "placement": {"relative_to": "casting", "side": "right"}}])
    assert saved["ingate"]["placement"]["relative_to"] == "casting_box"
    assert objs["ingate"]["min"][0] == pytest.approx(0.15)

def test_riser_set_a_width_away_verbatim_is_moved_flush(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live, no plan): "a riser box ... at its left end, flush with it" by coordinates,
    # the riser's centre at x = -0.3: a 0.1 m gap, exactly the riser's width.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "params": {"width": 0.3, "height": 0.06, "depth": 0.1}, "position": [0, 0, 0], "label": "casting box"},
        {"shape": "box", "params": {"width": 0.1, "height": 0.15, "depth": 0.1}, "position": [-0.3, 0, 0], "label": "riser box"}])
    assert objs["box2"]["max"][0] == pytest.approx(-0.15) and saved["box2"]["position"] == [-0.2, 0, 0]
    assert data["warnings"] == []


def test_a_spacing_that_is_not_a_width_is_kept(client, token, monkeypatch):
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"id": "a", "shape": "box", "params": {"width": 0.3, "height": 0.06, "depth": 0.1}},
        {"id": "b", "shape": "box", "params": {"width": 0.1, "height": 0.15, "depth": 0.1}, "position": [-0.27, 0, 0]}])
    assert objs["b"]["max"][0] == pytest.approx(-0.22)

def test_ingate_centred_on_the_casting_end_verbatim_is_pushed_out(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): the ingate "at the middle of the casting's right end" at x = 0.15, its
    # centre on the end face, half inside the casting.
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"id": "casting", "shape": "box", "params": {"width": 0.3, "height": 0.06, "depth": 0.1}},
        {"shape": "box", "id": "ingate", "params": {"width": 0.04, "height": 0.02, "depth": 0.015},
         "position": [0.15, 0, 0], "rotation": [0, 0, 0]}])
    assert objs["ingate"]["min"][0] == pytest.approx(0.15) and objs["ingate"]["max"][0] == pytest.approx(0.19)

def test_gap_given_with_a_position_on_the_face_verbatim_is_dropped(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): the casting shortened to 20 cm, then the ingate with position x = 0.1
    # (the casting's right face) and placement right of it with gap 0.1: it stood 10 cm away.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "casting_box", "params": {"width": 0.2, "height": 0.06, "depth": 0.1}, "position": [0, 0, 0]},
        {"shape": "box", "id": "ingate", "params": {"width": 0.04, "height": 0.02, "depth": 0.015}, "position": [0.1, 0, 0],
         "placement": {"relative_to": "casting_box", "side": "right", "toward": "front", "gap": 0.1}}])
    assert objs["ingate"]["min"][0] == pytest.approx(0.1)
    assert "gap" not in saved["ingate"]["placement"]

# Verbatim from Qwen3-8B (live): "Bracket, mm, one merged solid: an upright plate 80 tall 60 wide 5 thick ...".
BRACKET_PARTS = [("plate", {"width": 60, "height": 80, "depth": 5}), ("hub", {"width": 50, "height": 40, "depth": 20}),
                 ("arm", {"width": 30, "height": 20, "depth": 180})]


def test_sizes_in_millimetres_are_read_as_millimetres_verbatim(client, token, monkeypatch):
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "bracket", "merge": True}] + [
        {"shape": "box", "id": i, "params": p, "merge": True, "position": [120, 0, 0] if i == "hub" else [0, 0, 0]}
        for i, p in BRACKET_PARTS])
    assert objs["arm"]["size"] == [0.03, 0.02, 0.18] and saved["hub"]["position"] == [0.12, 0, 0]
    assert "Read the sizes as millimetres (180 = 0.18 m): the scene is in metres." in data["notes"]


def test_sizes_in_metres_are_left_alone(client, token, monkeypatch):
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"id": "floor", "shape": "box", "params": {"width": 25, "height": 0.2, "depth": 12}},
        {"id": "post", "shape": "cylinder", "params": {"radius": 0.1, "height": 3}}])
    assert objs["floor"]["size"] == [25.0, 0.2, 12.0] and not any("millimetres" in n for n in data.get("notes", []))


def test_a_small_size_next_to_a_drawing_in_millimetres_is_millimetres(client, token, monkeypatch):
    _draw(client, token, monkeypatch, [{"id": "arm", "shape": "box", "params": {"width": 0.03, "height": 0.02, "depth": 0.18}}])
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"id": "pin", "shape": "cylinder", "params": {"radius": 5, "height": 10}, "position": [200, 0, 0]}])
    assert objs["pin"]["size"] == [0.01, 0.01, 0.01]


def test_relisted_merged_group_takes_the_parts_and_one_copy_patterns_are_dropped_verbatim(client, token, monkeypatch):
    # First call: every part refused for missing sizes, the group kept; second call lists the group again.
    _chat(client, token, monkeypatch, [AssistantTurn(content="", tool_calls=[_call("scene_add_objects", objects=[
        {"shape": "group", "id": "bracket", "merge": True},
        {"shape": "box", "id": "plate", "parent": "bracket", "merge": True,
         "pattern": {"type": "linear", "count": 1, "step": [-0.5, 0, 0]}}])]), AssistantTurn(content="done")])
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "bracket", "merge": True}] + [
        {"shape": "box", "id": i, "params": p, "merge": True,
         "pattern": {"type": "linear", "count": 1, "step": [0.5, 0, 0]}} for i, p in BRACKET_PARTS])
    assert {saved[i]["parent"] for i, _ in BRACKET_PARTS} == {"bracket"} and "part" not in saved
    assert not any("pattern" in saved[i] or "merge" in saved[i] for i, _ in BRACKET_PARTS)


def test_merge_on_parts_of_a_merged_group_makes_no_groups_of_one(client, token, monkeypatch):
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "bracket", "merge": True},
        {"shape": "box", "id": "plate", "parent": "bracket", "merge": True, "params": {"width": 0.06, "height": 0.08, "depth": 0.005}},
        {"shape": "box", "id": "arm", "parent": "bracket", "merge": True, "params": {"width": 0.03, "height": 0.02, "depth": 0.18}}])
    assert set(saved) == {"bracket", "plate", "arm"} and saved["arm"]["parent"] == "bracket"


def test_hole_drawn_with_merge_verbatim_is_cut_into_the_part(client, token, monkeypatch):
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "arm", "params": {"width": 30, "height": 20, "depth": 180}, "merge": True},
        {"shape": "box", "id": "hub", "params": {"width": 50, "height": 40, "depth": 20}, "merge": True},
        {"shape": "cylinder", "id": "hole1", "params": {"radius": 10, "height": 20}, "merge": True, "label": "Hole 1"}])
    assert "hole1" not in saved and saved["arm"]["cuts"][0]["shape"] == "cylinder"


def test_hole_updated_as_a_cut_verbatim_becomes_a_cut_of_what_it_names(client, token, monkeypatch):
    _draw(client, token, monkeypatch, [
        {"id": "arm", "shape": "box", "params": {"width": 0.03, "height": 0.02, "depth": 0.18}},
        {"id": "hole2", "shape": "cylinder", "params": {"radius": 0.002, "height": 0.002}, "position": [1, 0, 0]}])
    _, _, events, _ = _chat(client, token, monkeypatch, [
        AssistantTurn(content="", tool_calls=[_call("scene_update_objects", updates=[
            {"id": "hole2", "shape": "cut", "params": {"shape": "cylinder", "params": {"radius": 10, "height": 20}},
             "placement": {"relative_to": "arm", "side": "left", "gap": 0.01},
             "cuts": [{"shape": "cylinder", "params": {"radius": 10, "height": 20}}]}])]),
        AssistantTurn(content="done")])
    (result,) = _results(events)
    assert result["ok"], result["data"]
    saved = {o["id"]: o for o in client.get(f"/scene3d/{CONV}", headers={"X-Oprel-Token": token}).json()["objects"]}
    assert "hole2" not in saved and saved["arm"]["cuts"][0]["params"]["radius"] == 0.01
    assert "Made 'hole2' a hole in 'arm' (right through) instead of a separate solid." in result["data"]["notes"]


def test_two_holes_on_the_same_spot_verbatim_keep_the_arm(client, token, monkeypatch):
    # Verbatim from Qwen3-4B (live): "hole1" and "hole2" both radius 0.01 at the arm's centre; the same cut
    # twice used to refuse the whole arm.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "bracket"},
        {"shape": "box", "id": "hub", "params": {"width": 0.05, "depth": 0.04, "height": 0.02}, "position": [0.12, 0, 0], "merge": True},
        {"shape": "beam", "id": "arm", "params": {"length": 0.18, "section": "bar", "width": 0.03, "height": 0.02},
         "position": [0.16, 0.01, 0], "merge": True, "color": "black"},
        {"shape": "cylinder", "id": "hole1", "params": {"radius": 0.01}, "position": [0.16, 0.01, 0], "merge": True, "color": "black"},
        {"shape": "cylinder", "id": "hole2", "params": {"radius": 0.01}, "position": [0.16, 0.01, 0], "merge": True, "color": "black"}])
    assert "arm" in saved and len(saved["arm"]["cuts"]) == 1
    assert any(n.startswith("Left out 'hole2': 'arm' already has that same hole there.") for n in data["notes"])


def test_parts_piled_on_one_spot_verbatim_are_flagged_with_the_fix(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): the bracket's parts with sizes and no positions, all at the origin.
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"shape": "group", "id": "bracket", "merge": True, "label": "Bracket"}] + [
        {"shape": "box", "id": i, "params": p, "merge": True} for i, p in BRACKET_PARTS + [
            ("bar1", {"width": 20, "height": 15, "depth": 80}), ("lug1", {"width": 40, "height": 25, "depth": 10})]])
    (pile,) = [w for w in data["warnings"] if "all on one spot" in w]
    assert pile.startswith("'plate', 'hub', 'arm', 'bar1', 'lug1' are all on one spot [0, 0, 0]")
    assert "'hub': {\"relative_to\": \"plate\", \"side\": \"right\"}" in pile


def test_a_stack_on_one_spot_is_not_a_pile(client, token, monkeypatch):
    data, _, _ = _draw(client, token, monkeypatch, [
        {"id": "base", "shape": "box", "params": {"width": 0.5, "height": 0.1, "depth": 0.5}},
        {"id": "mid", "shape": "box", "params": {"width": 0.4, "height": 0.1, "depth": 0.4}, "position": [0, 0.1, 0]},
        {"id": "top", "shape": "box", "params": {"width": 0.3, "height": 0.1, "depth": 0.3}, "position": [0, 0.2, 0]},
        {"id": "cap", "shape": "box", "params": {"width": 0.2, "height": 0.1, "depth": 0.2}, "position": [0, 0.3, 0]}])
    assert not any("all on one spot" in w for w in data["warnings"])


LIVE_PLAN_4B = """1. bracket_plate | rectangle | width 0.06 height 0.05 depth 0.08 | on the ground
2. hub_block | box | width 0.05 height 0.04 depth 0.02 | right of bracket_plate
3. bar_top | pipe | diameter 0.02 length 0.1 | between bracket_plate and hub_block
4. bar_bottom | pipe | diameter 0.02 length 0.1 | between bracket_plate and hub_block
5. arm | rectangle | width 0.03 height 0.02 depth 0.1 | right of hub_block
6. lug1 | box | width 0.04 height 0.025 depth 0.01 | at the end of arm
7. lug2 | box | width 0.04 height 0.025 depth 0.01 | at the end of arm
8. hole_lug1 | cylinder | radius 0.01 height 0.05 | in lug1
9. hole_lug2 | cylinder | radius 0.01 height 0.05 | in lug2
10. hole_hub | cylinder | radius 0.025 height 0.05 | in hub_block
after: merge everything into one solid"""


def test_clean_plan_bracket_verbatim():
    from oprel.integrations.scene3d.plan import clean_plan
    plan = clean_plan(LIVE_PLAN_4B)
    assert "1. bracket_plate | box | width 0.06 height 0.05 depth 0.08 | on the ground" in plan
    assert "5. arm | box |" in plan
    assert "6. lug1 | box | width 0.04 height 0.025 depth 0.01 | right of arm" in plan


def test_call_without_ids_takes_the_plans_ids_verbatim(client, token):
    # Verbatim from Qwen3-4B (live): no ids, placed against the plan's ids, gap 0.1 everywhere (the hint's
    # example), lugs at the "end" of a box. Nine of ten objects were refused.
    import asyncio
    from oprel.integrations.scene3d import tools
    from oprel.tools.base import ToolContext
    box = lambda w, h, d: {"width": w, "height": h, "depth": d}  # noqa: E731
    objects = [
        {"shape": "rectangle", "params": {"width": 0.06, "depth": 0.08, "thickness": 0.05}, "position": [0, 0, 0]},
        {"shape": "box", "params": box(0.05, 0.04, 0.02), "placement": {"relative_to": "bracket_plate", "side": "right", "gap": 0.1}},
        {"shape": "pipe", "params": {"radius": 0.01, "length": 0.1}, "placement": {"between": ["bracket_plate", "hub_block"]}},
        {"shape": "pipe", "params": {"radius": 0.01, "length": 0.1}, "placement": {"between": ["bracket_plate", "hub_block"]}},
        {"shape": "rectangle", "params": {"width": 0.03, "depth": 0.1, "thickness": 0.02}, "placement": {"relative_to": "hub_block", "side": "right", "gap": 0.1}},
        {"shape": "box", "params": box(0.04, 0.025, 0.01), "placement": {"relative_to": "arm", "side": "end", "gap": 0.1}},
        {"shape": "box", "params": box(0.04, 0.025, 0.01), "placement": {"relative_to": "arm", "side": "end", "gap": 0.1}},
        {"shape": "cylinder", "params": {"radius": 0.01, "height": 0.05}, "placement": {"relative_to": "lug1", "side": "center", "gap": 0.1}},
        {"shape": "cylinder", "params": {"radius": 0.01, "height": 0.05}, "placement": {"relative_to": "lug2", "side": "center", "gap": 0.1}},
        {"shape": "cylinder", "params": {"radius": 0.025, "height": 0.05}, "placement": {"relative_to": "hub_block", "side": "center", "gap": 0.1}}]
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=LIVE_PLAN_4B)
    data = asyncio.run(tools.add_objects(ctx, {"objects": objects}))
    ids = {o["id"] for o in data["objects"]}
    assert {"bracket_plate", "hub_block", "bar_top", "bar_bottom", "arm", "lug1", "lug2"} <= ids
    assert not [w for w in data["warnings"] if w.startswith("NOT ADDED")]
    hub, plate = (next(o for o in data["objects"] if o["id"] == i) for i in ("hub_block", "bracket_plate"))
    assert hub["min"][0] == pytest.approx(plate["max"][0])  # no made-up gap
    assert any(n.startswith("Put 'lug1' front of 'arm'") for n in data["notes"])
    # the plan's "after: merge everything into one solid", done with the drawing (no turn is left for it)
    assert "Merged the drawing into one solid 'part', as the plan says." in data["notes"]
    assert {o.get("parent") for o in data["objects"] if o["id"] in ("arm", "lug1")} == {"part"}


def test_one_merged_solid_in_the_request_adds_the_merge_step():
    from oprel.integrations.scene3d import integration
    plan = integration.clean_plan("1. a | box | width 0.1 | on the ground", "Bracket, mm, one merged solid: a plate")
    assert plan.endswith("after: merge everything into one solid")
    assert integration.clean_plan(plan, "one merged solid").count("after:") == 1


def test_beam_given_box_sizes_verbatim_runs_its_depth(client, token, monkeypatch):
    # Verbatim from Qwen3-4B (live): the arm as a beam with a depth; refusing it dropped the lugs on it.
    data, objs, _ = _draw(client, token, monkeypatch, [
        {"id": "arm", "shape": "beam", "params": {"width": 0.03, "height": 0.02, "depth": 0.15}}])
    assert objs["arm"]["size"][2] == pytest.approx(0.15)


def test_a_broken_part_does_not_keep_the_holes_solid(client, token, monkeypatch):
    data, _, saved = _draw(client, token, monkeypatch, [
        {"id": "hub", "shape": "box", "params": {"width": 0.05, "height": 0.04, "depth": 0.02}},
        {"id": "arm", "shape": "box", "params": {"width": 0.03}},
        {"id": "hole_hub", "shape": "cylinder", "params": {"radius": 0.01, "height": 0.05},
         "placement": {"relative_to": "hub", "side": "center", "toward": "up"}}])
    assert "hole_hub" not in saved and saved["hub"]["cuts"]


def test_a_hole_bigger_than_its_part_verbatim_is_left_out_not_the_part(client, token, monkeypatch):
    # Verbatim from Qwen3-4B (live): a radius 0.025 hole in a 40 x 25 x 10 mm lug; the lug was refused.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"id": "lug1", "shape": "box", "params": {"width": 0.04, "height": 0.025, "depth": 0.01}},
        {"id": "hole_lug1", "shape": "cylinder", "params": {"radius": 0.025, "height": 0.05},
         "placement": {"relative_to": "lug1", "side": "right", "toward": "up"}}])
    assert "lug1" in saved and "hole_lug1" not in saved and not saved["lug1"].get("cuts")
    assert ("Left out 'hole_lug1': it is bigger than 'lug1' and would remove all of it. A hole that fits is under "
            "0.01 m across (radius = half the diameter).") in data["notes"]


# Verbatim from Qwen3-8B (live): the twelve-line bracket plan and the call drawn from it.
LIVE_PLAN_8B = """1. mounting_plate | box | width 60 height 80 depth 5 | on the ground at x 0 z 0
2. hub | box | width 40 height 20 depth 50 | on the ground at x 120 z 0
3. upper_strut | box | width 20 height 15 depth 10 | on top of mounting_plate at its right end
4. lower_strut | box | width 20 height 15 depth 10 | on the ground at x 0 z 0
5. lobe | cylinder | radius 20 height 20 | on top of hub at its right end
6. main_arm | box | width 30 height 20 depth 180 | on top of hub at its right end
7. clevis_left | box | width 25 height 10 depth 40 | on the end of main_arm at its right end
8. clevis_right | box | width 25 height 10 depth 40 | on the end of main_arm at its right end
9. hole_in_clevis | cylinder | radius 5 height 10 | on the end of clevis_right at its right end
10. hole_in_hub | cylinder | radius 12.5 height 20 | on the end of hub at its right end
11. hole_in_lobe | cylinder | radius 10 height 20 | on the end of lobe at its right end
12. pocket | box | width 18 height 8 depth 120 | on the end of main_arm at its right end
13. after: merge everything into one solid"""
LIVE_CALL_8B = json.loads('{"objects": [{"shape": "box", "id": "mounting_plate", "params": {"width": 60, "height": 80, "depth": 5}, "position": [0, 0, 0], "placement": {"side": "bottom", "align": "left"}}, {"shape": "box", "id": "hub", "params": {"width": 40, "height": 20, "depth": 50}, "position": [120, 0, 0], "placement": {"side": "bottom", "align": "left"}}, {"shape": "box", "id": "upper_strut", "params": {"width": 20, "height": 15, "depth": 10}, "position": [60, 80, 0], "placement": {"side": "top", "align": "right"}}, {"shape": "box", "id": "lower_strut", "params": {"width": 20, "height": 15, "depth": 10}, "position": [0, 0, 0], "placement": {"side": "bottom", "align": "left"}}, {"shape": "cylinder", "id": "lobe", "params": {"radius": 20, "height": 20}, "position": [170, 10, 0], "placement": {"side": "top", "align": "right"}}, {"shape": "box", "id": "main_arm", "params": {"width": 30, "height": 20, "depth": 180}, "position": [170, 10, 0], "placement": {"side": "top", "align": "right"}}, {"shape": "box", "id": "clevis_left", "params": {"width": 25, "height": 10, "depth": 40}, "position": [350, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "box", "id": "clevis_right", "params": {"width": 25, "height": 10, "depth": 40}, "position": [390, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "cylinder", "id": "hole_in_clevis", "params": {"radius": 5, "height": 10}, "position": [430, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "cylinder", "id": "hole_in_hub", "params": {"radius": 12.5, "height": 20}, "position": [170, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "cylinder", "id": "hole_in_lobe", "params": {"radius": 10, "height": 20}, "position": [350, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "box", "id": "pocket", "params": {"width": 18, "height": 8, "depth": 120}, "position": [350, 10, 0], "placement": {"side": "end", "align": "right"}}, {"shape": "group", "id": "part", "merge": true}]}')


def test_placements_without_an_object_follow_the_plan_verbatim(client, token):
    # Every placement came as {"side": ..., "align": ...} with no object: all were dropped. Holes named
    # "hole_in_hub" went into whatever they overlapped (the lobe), and the plan's merge step came twice.
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B, "Merge all parts into one solid.")
    assert plan.count("after:") == 1 and "7. clevis_left | box | width 25 height 10 depth 40 | right of main_arm" in plan
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, json.loads(json.dumps(LIVE_CALL_8B))))
    notes = data["notes"]
    assert not any(n.startswith("Left out") and "placement" in n for n in notes)
    for hole, host in (("hole_in_hub", "hub"), ("hole_in_lobe", "lobe"), ("hole_in_clevis", "clevis_right"),
                       ("pocket", "main_arm")):
        assert any(n.startswith(f"Made '{hole}' a hole in '{host}'") for n in notes), hole
    objs = {o["id"]: o for o in data["objects"]}
    assert objs["upper_strut"]["min"][1] == pytest.approx(objs["mounting_plate"]["max"][1])  # on top of it
    assert not any("breaks open" in w or "mounting_plate' touches" in w for w in data["warnings"])


def test_a_hole_down_a_thin_lug_verbatim_goes_through_its_thickness(client, token, monkeypatch):
    # Verbatim from Qwen3-8B (live): a 10 mm hole top to bottom in a lug 40 long, 25 tall, 10 thick; each lug
    # came out in two pieces.
    data, objs, saved = _draw(client, token, monkeypatch, [
        {"shape": "box", "id": "clevis_left", "params": {"width": 40, "height": 25, "depth": 10}, "position": [350, 10, 0]},
        {"shape": "cylinder", "id": "hole_in_clevis_left", "params": {"radius": 5, "height": 25}, "position": [390, 10, 0],
         "placement": {"relative_to": "clevis_left", "side": "right", "toward": "right"}}])
    (cut,) = saved["clevis_left"]["cuts"]
    assert cut["rotation"] == [90, 0, 0] and "height" not in cut["params"]
    assert cut["position"][1] == pytest.approx(0.0125)
    assert not any("separate pieces" in w for w in data["warnings"])
    assert "Turned 'hole_in_clevis_left' to go front to back through 'clevis_left', its thin way: straight down it " \
           "would have cut 'clevis_left' in two." in data["notes"]


def test_unmerging_what_the_user_asked_to_be_one_solid_verbatim_is_refused(client, token):
    import asyncio
    from oprel.integrations.scene3d import tools
    from oprel.tools.base import ToolContext
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV,
                      plan="1. a | box | width 0.1 | on the ground\nafter: merge everything into one solid")
    asyncio.run(tools.add_objects(ctx, {"objects": [
        {"id": "a", "shape": "box", "params": {"width": 0.1, "height": 0.1, "depth": 0.1}}]}))
    data = asyncio.run(tools.update_objects(ctx, {"updates": [{"id": "part", "merge": False}]}))
    assert "Kept 'part' one solid: the user asked for one. Make the loose parts touch instead." in data["notes"]


def test_clean_plan_on_the_part_at_its_end_is_on_top_verbatim():
    from oprel.integrations.scene3d.plan import clean_plan
    plan = clean_plan("6. main_arm | box | width 30 height 20 depth 180 | on top of hub at its right end\n"
                      "7. clevis_left | box | width 40 height 25 depth 10 | on the main_arm at its right end")
    assert plan.endswith("on top of main_arm at its right end")


LIVE_PLAN_8B_SPEC = """1. mounting_plate | box | width 60 height 80 depth 5 | on the ground at x 0 z 0  
2. hub | box | width 50 height 20 depth 40 | on the ground at x 120 z 0  
3. upper_strut | box | width 20 height 15 depth 10 | on top of mounting_plate at its right end, on top of hub at its left end  
4. lower_strut | box | width 20 height 15 depth 10 | on bottom of mounting_plate at its right end, on left side of hub at its left end  
5. lobe | cylinder | radius 20 height 20 | on top of hub at its right end  
6. main_arm | box | width 30 height 20 depth 180 | on right side of hub at its right end  
7. lug1 | box | width 40 height 25 depth 10 | on right side of main_arm at its right end  
8. lug2 | box | width 40 height 25 depth 10 | on right side of main_arm at its right end, gap 10 from lug1  
9. hole1 | hole | diameter 10 | in lug1 and lug2 at x 40 z 0  
10. hole2 | hole | diameter 25 | in hub at x 120 z 0  
11. hole3 | hole | diameter 20 | in lobe at x 120 z 0  
12. pocket | box | width 18 height 8 depth 120 | on top of main_arm at its right end  
13. after: merge everything into one solid"""


def test_clean_plan_own_phrasings_verbatim():
    # Verbatim from Qwen3-8B (live, the bracket spec, after the "Reading specs" planner lines).
    from oprel.integrations.scene3d.plan import clean_plan, where_to_placement
    lines = clean_plan(LIVE_PLAN_8B_SPEC).splitlines()
    where = {line.split(" | ")[0].split(". ", 1)[1]: line.split(" | ")[3] for line in lines if " | " in line}
    assert where["upper_strut"] == where["lower_strut"] == "between mounting_plate and hub"
    assert where["main_arm"] == "right of hub" and where["lug1"] == "right of main_arm"
    assert where["lug2"] == "in front of lug1, gap 10"
    assert where["hole1_lug1"].startswith("in lug1") and where["hole1_lug2"].startswith("in lug2")
    assert where_to_placement(where["lug2"]) == {"relative_to": "lug1", "side": "front", "gap": 10.0}
    assert lines[-1] == "after: merge everything into one solid" and sum(l.startswith("after:") for l in lines) == 1


LIVE_PLAN_8B_DRAWN = """1. mounting_plate | box | width 60 height 80 depth 5 | on the ground at x 0 z 0
2. hub | box | width 50 height 20 depth 40 | on the ground at x 120 z 0
3. upper_strut | box | width 20 height 15 depth 10 | on top of mounting_plate at its right end
4. lower_strut | box | width 20 height 15 depth 10 | on top of mounting_plate at its right end
5. lobe | cylinder | radius 20 height 20 | on top of hub at its right end
6. main_arm | box | width 30 height 20 depth 180 | on top of hub at its right end
7. clevis_left | box | width 40 height 25 depth 10 | right of main_arm
8. clevis_right | box | width 40 height 25 depth 10 | right of clevis_left gap 10
9. hole_in_clevis | hole | diameter 10 | in clevis_left at x 40 z 0
10. hole_in_hub | hole | diameter 25 | in hub at x 120 z 0
11. hole_in_lobe | hole | diameter 20 | in lobe at x 120 z 0
12. pocket | box | width 18 height 8 depth 120 | on top of main_arm at its right end
after: merge everything into one solid"""


def test_the_plan_is_drawn_by_the_engine_verbatim(client, token):
    # Verbatim from Qwen3-8B (live, the bracket spec): the plan fitted in 4k but writing a twelve-object call
    # from it did not (four tries, each cut off mid-JSON). The engine draws the plan as written instead.
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_DRAWN, "Merge all parts into one solid.")
    (name, args), = integration.plan_calls(plan)
    assert name == "scene_add_objects" and len(args["objects"]) == 13
    by_id = {o["id"]: o for o in args["objects"]}
    assert by_id["hub"]["position"] == [120.0, 0.0, 0.0]
    # the second lug was "right of" the first, gap 10: the two stand side by side on the arm's end instead
    assert by_id["clevis_left"]["placement"] == {"relative_to": "main_arm", "side": "right", "offset": [0, 0, -10.0]}
    assert by_id["clevis_right"]["placement"] == {"relative_to": "main_arm", "side": "right", "offset": [0, 0, 10.0]}
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not [w for w in data["warnings"] if w.startswith("NOT ADDED")]
    for hole, host in (("hole_in_clevis", "clevis_left"), ("hole_in_clevis_right", "clevis_right"),
                       ("hole_in_hub", "hub"), ("hole_in_lobe", "lobe"), ("pocket", "main_arm")):
        assert any(n.startswith(f"Made '{hole}' a hole in '{host}'") for n in data["notes"]), hole
    assert "Merged the drawing into one solid 'part', as the plan says." in data["notes"]


BRACKET_SPEC = """Draw a cast aluminium bracket, lying flat, all sizes in mm.

1. Mounting plate: a thin upright plate at the left end, 80 tall, 60 wide, 5 thick.
2. Hub: a block 50 long, 40 wide, 20 tall, its centre 120 to the right of the plate, resting on the ground.
3. Upper strut: a bar 20 wide, 15 thick, running from the top of the mounting plate down to the top of the hub, touching both.
4. Lower strut: a bar 20 wide, 15 thick, running from the bottom of the mounting plate to the left side of the hub, touching both.
5. Lobe: a half-round boss 40 wide, 20 thick on top of the hub, at its right end.
6. Main arm: a bar 180 long, 30 wide, 20 tall, starting at the right side of the hub and running right, touching it.
7. Clevis: two lugs at the right end of the main arm, each 40 long, 25 tall, 10 thick, with a 10 gap between them.
8. A 10 diameter hole through both lugs, 15 from their right end.
9. A 25 diameter round cut-out through the hub, and a 20 diameter cut-out through the lobe.
10. A pocket 120 long, 18 wide, 8 deep in the top of the main arm.
11. Merge all parts into one solid."""

LIVE_PLAN_8B_STRUTS = LIVE_PLAN_8B_DRAWN.replace("depth 10 | on top of mounting_plate", "depth 15 | on top of mounting_plate")


def test_the_users_spec_overrides_the_planners_layout_verbatim(client, token):
    # Verbatim from Qwen3-8B (live, this spec): arm "on top of hub" 180 deep, both struts on top of the plate,
    # the second lug "right of" the first. The spec's own words for each part win.
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_STRUTS, BRACKET_SPEC)
    rows = {line.split(" | ")[0].split(". ", 1)[1]: line.split(" | ")[1:] for line in plan.splitlines() if " | " in line}
    assert rows["mounting_plate"][1:] == ["width 5 height 80 depth 60", "on the ground at x 0 z 0"]
    assert rows["hub"][1:] == ["width 50 height 20 depth 40", "on the ground at x 120 z 0"]
    assert rows["upper_strut"][2] == "between mounting_plate and hub, from top to top"
    assert rows["lower_strut"][2] == "between mounting_plate and hub, from bottom to bottom"
    assert rows["main_arm"][1:] == ["width 180 height 20 depth 30", "right of hub"]
    assert rows["lobe"][2] == "on top of hub at its right end"
    assert rows["clevis_left"][2] == "right of main_arm"
    assert rows["clevis_right"][2] == "in front of clevis_left, gap 10"
    assert rows["pocket"][1] == "width 120 height 8 depth 18"
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not [w for w in data["warnings"] if "touches nothing" in w or "separate bodies" in w], data["warnings"]
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    scene = compile_scene(get_scene(CONV)["objects"])
    mm = {oid: ([round(float(v) * 1000) for v in co.bbox[0]], [round(float(v) * 1000) for v in co.bbox[1]])
          for oid, co in scene.objects.items()}
    assert mm["main_arm"] == ([145, 0, -15], [325, 20, 15])  # right of the hub, running right
    assert mm["clevis_left"] == ([325, 0, -15], [365, 25, -5])  # the two lugs on its end, the 10 gap centred
    assert mm["clevis_right"] == ([325, 0, 5], [365, 25, 15])
    assert mm["upper_strut"] == ([-3, 6, -10], [123, 79, 10])  # sloping from the top of the plate to the hub
    assert mm["lower_strut"] == ([0, 0, -10], [120, 15, 10])  # along the ground
    assert any(n.startswith("Made 'hole_in_clevis_right' a hole in 'clevis_right'") for n in data["notes"])
    assert scene.merged["part"].bodies == 1 and not data["warnings"]


LIVE_PLAN_8B_NO_GAP = """1. mounting_plate | box | width 5 height 80 depth 60 | on the ground at x 0 z 0
2. hub | box | width 50 height 20 depth 40 | on the ground at x 120 z 0
3. upper_strut | box | width 20 height 15 depth 15 | between mounting_plate and hub, at the top
4. lower_strut | box | width 20 height 15 depth 15 | between mounting_plate and hub
5. lobe | cylinder | radius 20 height 20 | on top of hub at its right end
6. main_arm | box | width 180 height 20 depth 30 | right of hub
7. clevis_left | box | width 40 height 25 depth 10 | right of main_arm
8. clevis_right | box | width 40 height 25 depth 10 | right of main_arm
9. hole_in_clevis | hole | diameter 10 | in clevis_left at x 40 z 0
10. hole_in_hub | hole | diameter 25 | in hub at x 120 z 0
11. hole_in_lobe | hole | diameter 20 | in lobe at x 120 z 0
12. pocket | box | width 120 height 8 depth 18 | on top of main_arm at its right end
after: merge everything into one solid"""


def test_lugs_planned_without_their_gap_and_a_sloping_strut_verbatim(client, token):
    # Verbatim from Qwen3-8B (live, the bracket spec): both lugs "right of main_arm", no gap, one inside the
    # other; the upper strut (top of the plate down to the top of the hub) lay flat on the lower one.
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_NO_GAP, BRACKET_SPEC)
    assert "8. clevis_right | box | width 40 height 25 depth 10 | in front of clevis_left, gap 10" in plan
    (_, args), = integration.plan_calls(plan)
    by_id = {o["id"]: o for o in args["objects"]}
    assert by_id["upper_strut"]["placement"] == {"between": ["mounting_plate", "hub"], "ends": ["top", "top"]}
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    scene = compile_scene(get_scene(CONV)["objects"])
    mm = {oid: ([round(float(v) * 1000) for v in co.bbox[0]], [round(float(v) * 1000) for v in co.bbox[1]])
          for oid, co in scene.objects.items()}
    assert mm["clevis_left"] == ([325, 0, -15], [365, 25, -5]) and mm["clevis_right"] == ([325, 0, 5], [365, 25, 15])
    assert mm["upper_strut"][1][1] == 79 and scene.merged["part"].bodies == 1 and not data["warnings"]


def _bracket_drawn(text=BRACKET_SPEC):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_NO_GAP, text)
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    return plan, asyncio.run(tools.add_objects(ctx, args))


def _solid_at(mesh, point, size=0.001):
    import manifold3d as m3
    from oprel.integrations.scene3d.engine.cuts import as_solid
    probe = m3.Manifold.cube([size] * 3).translate([c - size / 2 for c in point])
    return (as_solid(mesh, "x") ^ probe).volume() > 0.5 * size ** 3


def test_a_topology_optimised_request_is_one_smooth_casting(client, token):
    # "Now can you implement topological geometry drawing": the bracket spec, asked for topology-optimised.
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    plan, data = _bracket_drawn(BRACKET_SPEC.replace("cast aluminium bracket", "topology-optimised cast aluminium bracket"))
    assert plan.splitlines()[-1] == "after: merge everything into one smooth solid"
    assert "Blended 'part' into one smooth solid: fillets 15 mm wide where its parts meet (\"smooth\" on 'part' " \
           "sets the width)." in data["notes"]
    scene = compile_scene(get_scene(CONV)["objects"])
    solid = scene.merged["part"]
    assert solid.bodies == 1 and solid.mesh.is_watertight and not data["warnings"]

    def sharp_mesh():
        objs = [{**o, "params": {}} if o["id"] == "part" else o for o in get_scene(CONV)["objects"]]
        return compile_scene(objs).merged["part"].mesh
    lo, hi = solid.mesh.bounds
    outline = scene.objects["part"].bbox
    assert lo[1] >= -1e-6 and lo[0] >= outline[0][0] - 1e-6  # no fillet below the ground or behind the plate
    assert _solid_at(solid.mesh, [0.005, 0.007, 0.013])  # the fillet where the lower strut meets the plate
    assert not _solid_at(sharp_mesh(), [0.005, 0.007, 0.013])  # (empty corner without it)
    assert not _solid_at(solid.mesh, [0.355, 0.012, 0.0])  # the gap between the clevis lugs stays open
    assert not _solid_at(solid.mesh, [0.12, 0.03, 0.0])  # the lobe's hole


def test_spec_sizes_replace_a_planned_size_that_matches_nothing_verbatim():
    # Qwen3-8B (live): "13. pocket | box | width 18 height 12 depth 8 | ..." for "120 long, 18 wide, 8 deep",
    # and its merge step written twice.
    from oprel.integrations.scene3d import integration
    plan = integration.clean_plan(
        LIVE_PLAN_8B_NO_GAP.replace("width 120 height 8 depth 18", "width 18 height 12 depth 8")
        + "\nafter: merge everything into one solid", BRACKET_SPEC.replace("cast", "topology-optimised cast"))
    assert "12. pocket | box | width 120 height 8 depth 18 | on top of main_arm at its right end" in plan
    assert plan.count("after:") == 1


WEB_SPEC = BRACKET_SPEC.replace("cast aluminium", "topology-optimised cast aluminium").replace(
    "11. Merge all parts into one solid.",
    "11. Web: a plate 8 thick filling the space between the upper strut and the lower strut, with 2 lightening "
    "windows.\n12. Merge all parts into one solid.")


def test_a_web_between_the_struts_has_windows_and_blends_in(client, token):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    # Qwen3-8B (live, this spec): "14. web | box | width 20 height 15 depth 5 | between upper_strut and lower_strut"
    plan = integration.clean_plan(LIVE_PLAN_8B_NO_GAP.replace(
        "12. pocket", "13. web | box | width 20 height 15 depth 5 | between upper_strut and lower_strut\n12. pocket"),
        WEB_SPEC)
    assert "web | box | thickness 8 windows 2 | between upper_strut and lower_strut" in plan
    (_, args), = integration.plan_calls(plan)
    by_id = {o["id"]: o for o in args["objects"]}
    assert by_id["web"]["shape"] == "web" and by_id["web"]["params"] == {"thickness": 8, "windows": 2}
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    scene = compile_scene(get_scene(CONV)["objects"])
    web = scene.objects["web"]
    assert len(web.spec["params"]["holes"]) == 2 and abs(web.spec["params"]["thickness"] - 0.008) < 1e-9
    solid = scene.merged["part"]
    assert solid.bodies == 1 and solid.mesh.is_watertight
    for hole in web.spec["params"]["holes"]:  # each window is open right through the casting
        from shapely.geometry import Polygon
        c = Polygon(hole).representative_point()
        x, y = c.x, c.y
        assert not _solid_at(solid.mesh, [x, y, 0.0]), (x, y)
    assert _solid_at(solid.mesh, [0.007, 0.035, 0.0])  # web material between the first window and the plate


def test_smooth_true_on_an_existing_group_is_given_a_radius(client, token):
    import asyncio
    from oprel.integrations.scene3d import tools
    from oprel.tools.base import ToolContext
    _bracket_drawn()
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV)
    data = asyncio.run(tools.update_objects(ctx, {"updates": [{"id": "part", "params": {"smooth": True}}]}))
    assert any(n.startswith("Blended 'part' into one smooth solid: fillets 15 mm") for n in data["notes"])
    assert not data["warnings"]


def test_strut_ends_pass_validation_but_are_not_offered_to_the_model():
    # Live: "ends" was stripped by the executor's argument check (the unit test called the tool directly).
    from oprel.integrations.scene3d import integration
    from oprel.tools.validation import validate_arguments
    add = next(t for t in integration.tools() if t.name == "scene_add_objects")
    args = validate_arguments(add.parameters, {"objects": [
        {"id": "s", "shape": "box", "placement": {"between": ["a", "b"], "ends": ["top", "top"]}}]})
    assert args["objects"][0]["placement"]["ends"] == ["top", "top"]
    assert '"ends"' not in json.dumps(add.to_openai_schema())


def test_a_pin_hole_planned_in_the_second_lug_goes_through_both_verbatim():
    # Qwen3-8B (live): "9. hole_in_clevis | hole | diameter 10 | in clevis_right at x 40 z 0".
    from oprel.integrations.scene3d import integration
    plan = integration.clean_plan(LIVE_PLAN_8B_NO_GAP.replace("in clevis_left at", "in clevis_right at"), BRACKET_SPEC)
    (_, args), = integration.plan_calls(plan)
    holes = {o["id"]: o["placement"]["relative_to"] for o in args["objects"] if o["shape"] == "hole"}
    assert holes["hole_in_clevis"] == "clevis_right" and holes["hole_in_clevis_left"] == "clevis_left"


def test_a_hole_as_wide_as_its_part_keeps_a_wall_verbatim(client, token):
    # Qwen3-8B (live, the bracket spec): lobe planned as a 40 x 20 x 20 box with a 20 diameter hole; it split in two.
    import asyncio
    from oprel.integrations.scene3d import tools
    from oprel.tools.base import ToolContext
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV)
    data = asyncio.run(tools.add_objects(ctx, {"objects": [
        {"id": "lobe", "shape": "box", "params": {"width": 40, "height": 20, "depth": 20}},
        {"id": "hole_in_lobe", "shape": "hole", "params": {"diameter": 20},
         "placement": {"relative_to": "lobe", "side": "center"}}]}))
    assert "Made 'hole_in_lobe' 0.012 m across instead of 0.02: as wide as 'lobe' it would have cut it in two." \
        in data["notes"]
    assert not [w for w in data["warnings"] if "separate pieces" in w]


def test_a_loose_part_is_told_the_exact_placement():
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    scene = compile_scene([
        {"id": "g", "shape": "group"},
        {"id": "a", "parent": "g", "shape": "box", "params": {"width": 0.04, "height": 0.025, "depth": 0.01},
         "position": [0, 0.1, 0]},
        {"id": "b", "parent": "g", "shape": "box", "params": {"width": 0.04, "height": 0.025, "depth": 0.01},
         "placement": {"relative_to": "a", "side": "right", "gap": 0.01}},
        {"id": "c", "parent": "g", "shape": "box", "params": {"width": 0.04, "height": 0.025, "depth": 0.01},
         "position": [0, 0.1, 0.05]}])
    loose = {w.split("'")[1]: w for w in scene.warnings if "touches nothing" in w}
    assert 'send "placement": {"relative_to": "a", "side": "right"} on \'b\' (no gap)' in loose["b"]
    assert 'send "placement": {"relative_to": "a", "side": "front"} on \'c\'' in loose["c"]


def test_a_planned_request_is_drawn_before_the_models_first_turn(client, token, monkeypatch):
    model = ScriptedModel([
        AssistantTurn(content="1. base | box | width 0.4 height 0.05 depth 0.3 | on the ground\n"
                              "2. post | cylinder | radius 0.02 height 0.3 | on top of base\n"
                              "3. cap | sphere | radius 0.04 | on top of post\n"
                              "4. ring | torus | major_radius 0.05 minor_radius 0.01 | on top of base"),
        AssistantTurn(content="Drew the base with a post, a cap and a ring."),
    ])
    monkeypatch.setattr(loop, "resolve_adapter", lambda name: model)
    r = client.post("/v1/chat/completions", headers={"X-Oprel-Token": token}, json={
        "model": "fake-local", "stream": True, "enable_tools": ["scene3d"], "conversation_id": CONV,
        "messages": [{"role": "user", "content": "Draw a base, a post on it, a cap on the post and a ring on the base."}]})
    events = [json.loads(l[6:])["oprel_event"] for l in r.text.splitlines()
              if l.startswith("data: ") and l != "data: [DONE]" and "oprel_event" in l]
    (result,) = [e for e in events if e["type"] == "tool_result"]
    assert result["ok"] and result["data"]["total_objects"] == 4
    # the model's turn after it saw the drawn result and the note, with the call in its history as {}
    seen = model.seen[1]["messages"]
    assert "The plan is drawn already" in seen[1]["content"]
    assert seen[2]["tool_calls"][0]["function"]["arguments"] == "{}"


# The target picture's features, in the user's words: a truss of windows between the struts and the hub, a
# half-round lobe, an arm tapering toward the clevis, rounded clevis eyes stacked one above the other.
CASTING_SPEC = """Draw a topology-optimised cast aluminium bracket, lying flat, all sizes in mm.

1. Mounting plate: a thin upright plate at the left end, 80 tall, 60 wide, 5 thick.
2. Hub: a block 50 long, 40 wide, 40 tall, its centre 120 to the right of the plate, resting on the ground.
3. Upper strut: a bar 20 wide, 15 thick, running from the top of the mounting plate down to the top of the hub, touching both.
4. Lower strut: a bar 20 wide, 15 thick, running from the bottom of the mounting plate to the left side of the hub, touching both.
5. Lobe: a half-round boss 50 wide, 25 tall, 20 thick, on top of the hub, at its right end.
6. Main arm: a bar 180 long, 40 tall, 20 thick, tapering to 30 tall at its right end, starting at the right side of the hub and running right, touching it.
7. Clevis: two lugs at the right end of the main arm, each 40 long, 12 tall, 20 thick, with rounded eyes, stacked one above the other with a 6 gap between them.
8. A 8 diameter hole through both eyes.
9. Web: a plate 8 thick filling the space between the upper strut and the lower strut, with 3 lightening windows.
10. Merge all parts into one solid."""

# As Qwen3-8B plans this kind of spec (its own phrasings from the live bracket runs): the lobe a cylinder,
# no taper, no rounding, both lugs "right of main_arm", the pin hole in one lug.
CASTING_PLAN = """1. mounting_plate | box | width 5 height 80 depth 60 | on the ground at x 0 z 0
2. hub | box | width 50 height 40 depth 40 | on the ground at x 120 z 0
3. upper_strut | box | width 20 height 15 depth 15 | between mounting_plate and hub, at the top
4. lower_strut | box | width 20 height 15 depth 15 | between mounting_plate and hub
5. lobe | cylinder | radius 25 height 20 | on top of hub at its right end
6. main_arm | box | width 180 height 40 depth 20 | right of hub
7. clevis_lug1 | box | width 40 height 12 depth 20 | right of main_arm
8. clevis_lug2 | box | width 40 height 12 depth 20 | right of main_arm
9. hole_in_clevis | hole | diameter 8 | in clevis_lug1
10. web | box | width 100 height 50 depth 8 | between upper_strut and lower_strut
after: merge everything into one solid"""


def test_the_spec_shapes_the_lobe_arm_and_eyes():
    from oprel.integrations.scene3d import integration
    plan = integration.clean_plan(CASTING_PLAN, CASTING_SPEC)
    assert "lobe | box | width 50 height 25 depth 20 rounded top | on top of hub at its right end" in plan
    assert "main_arm | box | width 180 height 40 depth 20 taper 0.75 | right of hub" in plan
    assert "clevis_lug1 | box | width 40 height 12 depth 20 rounded right | right of main_arm" in plan
    assert "clevis_lug2 | box | width 40 height 12 depth 20 rounded right | on top of clevis_lug1, gap 6" in plan
    assert "web | box | thickness 8 windows 3 |" in plan
    (_, args), = integration.plan_calls(plan)
    by_id = {o["id"]: o for o in args["objects"]}
    # stacked on the arm's narrow end (30 tall): the pair (12 + 6 + 12) fills it from the ground up
    assert by_id["clevis_lug1"]["placement"] == {"relative_to": "main_arm", "side": "right", "offset": [0, 0.0, 0]}
    assert by_id["clevis_lug2"]["placement"] == {"relative_to": "main_arm", "side": "right", "offset": [0, 18.0, 0]}
    assert "hole_in_clevis_lug2" in by_id  # the pin goes through both eyes
    assert by_id["web"]["params"] == {"thickness": 8, "windows": 3}


def test_a_half_cylinder_the_engine_has_not_is_a_box_rounded_on_top():
    from oprel.integrations.scene3d.plan import plan_objects
    obj, = plan_objects("1. lobe | half_cylinder | radius 20 height 15 | on the ground at x 0 z 0")
    assert obj["shape"] == "box" and obj["params"] == {"width": 40, "height": 20, "depth": 15, "rounded": "top"}


def test_the_casting_has_a_truss_web_a_half_round_lobe_a_taper_and_stacked_eyes(client, token):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(CASTING_PLAN, CASTING_SPEC)
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    assert "Put 'hole_in_clevis' through the round eye of 'clevis_lug1', front to back, centred in it." in data["notes"]
    scene = compile_scene(get_scene(CONV)["objects"])
    solid = scene.merged["part"]
    assert solid.bodies == 1 and solid.mesh.is_watertight
    m = solid.mesh
    from shapely.geometry import Polygon
    holes = scene.objects["web"].spec["params"]["holes"]
    assert len(holes) == 3
    for hole in holes:  # each window open right through
        c = Polygon(hole).representative_point()
        assert not _solid_at(m, [c.x, c.y, 0.0]), (c.x, c.y)
    # the lobe: a half-disc 25 mm round on the hub (centre x 0.12, y 0.04); its corners are not there
    assert _solid_at(m, [0.12, 0.063, 0.0]) and not _solid_at(m, [0.098, 0.062, 0.0])
    # the arm: 40 tall by the hub, near 30 at its end
    assert _solid_at(m, [0.17, 0.037, 0.0]) and not _solid_at(m, [0.31, 0.035, 0.0])
    # the eyes: stacked with the gap open between them, round ends, each with its pin hole and a wall round it
    for cy in (0.006, 0.024):
        assert not _solid_at(m, [0.359, cy, 0.0], 0.0005)
        assert _solid_at(m, [0.359, cy + 0.0048, 0.0], 0.0005)
        assert not _solid_at(m, [0.3645, cy - 0.0055, 0.0], 0.0005)
    assert not _solid_at(m, [0.345, 0.015, 0.0])
    # no bead where the lugs meet the arm flush: nothing past their 20 mm thickness
    assert not _solid_at(m, [0.325, 0.006, 0.0115], 0.0005)


# Verbatim from Qwen3-8B (live, CASTING_SPEC), as drawn after the spec reader: the pin one hole "between" the lugs.
LIVE_PLAN_8B_CASTING = """1. mounting_plate | box | width 5 height 80 depth 60 | on the ground at x 0 z 0
2. hub | box | width 50 height 40 depth 40 | on the ground at x 120 z 0
3. upper_strut | box | width 20 height 15 depth 5 | between mounting_plate and hub, from top to top
4. lower_strut | box | width 20 height 15 depth 5 | between mounting_plate and hub, from bottom to bottom
5. lobe | box | width 50 height 25 depth 20 rounded top | on top of hub at its right end
6. main_arm | box | width 180 height 40 depth 20 taper 0.75 | right of hub
7. clevis_upper | box | width 40 height 12 depth 20 rounded right | right of main_arm
8. clevis_lower | box | width 40 height 12 depth 20 rounded right | on top of clevis_upper, gap 6
9. hole | cylinder | radius 4 height 40 | between clevis_upper and clevis_lower
10. web | box | thickness 8 windows 3 | between upper_strut and lower_strut
after: merge everything into one smooth solid"""


def test_a_pin_hole_between_two_eyes_goes_through_both_verbatim(client, token):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_CASTING, CASTING_SPEC)
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    for lug in ("clevis_upper", "clevis_lower"):
        assert any(n.startswith("Put '") and f"round eye of '{lug}'" in n for n in data["notes"]), data["notes"]
    m = compile_scene(get_scene(CONV)["objects"]).merged["part"].mesh
    for cy in (0.006, 0.024):
        assert not _solid_at(m, [0.359, cy, 0.0], 0.0005)


def test_eye_bosses_and_a_pocket_in_the_front_face(client, token):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    spec = CASTING_SPEC.replace("each 40 long, 12 tall, 20 thick, with rounded eyes, stacked one above the other with a 6 gap",
                                "each 40 long, 10 tall, 20 thick, with rounded eyes 13 across, stacked one above the other "
                                "with a 4 gap").replace(
        "9. Web:", "9. A pocket 100 long, 16 tall, 5 deep in the front of the main arm.\n10. Web:").replace(
        "10. Merge", "11. Merge")
    plan = integration.clean_plan(CASTING_PLAN.replace("height 12 depth 20", "height 10 depth 20").replace(
        "10. web", "11. pocket | box | width 100 height 16 depth 5 | on top of main_arm\n10. web"), spec)
    assert "clevis_lug2 | box | width 40 height 10 depth 20 rounded right eye 13 | on top of clevis_lug1, gap 4" in plan
    assert "pocket | box | width 100 height 16 depth 5 | in front of main_arm" in plan
    (_, args), = integration.plan_calls(plan)
    by_id = {o["id"]: o for o in args["objects"]}
    assert by_id["clevis_lug2"]["placement"]["offset"] == [0, 17.0, 0]  # stacked by the eye's 13, not the bar's 10
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    scene = compile_scene(get_scene(CONV)["objects"])
    m = scene.merged["part"].mesh
    assert scene.merged["part"].bodies == 1
    # eyes: 13 mm bosses at the lug ends (x 0.3585) on 10 mm bars, a pin hole in each
    for cy in (0.0065, 0.0235):
        assert not _solid_at(m, [0.3585, cy, 0.0], 0.0005)
        assert _solid_at(m, [0.3585, cy + 0.0055, 0.0], 0.0005)  # boss wall, above the 10 mm bar's edge
    # the pocket: 5 mm into the arm's front face, the back face whole
    arm = scene.objects["main_arm"]
    cx = float(arm.bbox[0][0] + arm.bbox[1][0]) / 2
    assert not _solid_at(m, [cx, 0.02, 0.008], 0.001) and _solid_at(m, [cx, 0.02, -0.004], 0.001)


CAR_SPEC = """Make a small car. Sizes in mm. The car's length runs left to right, with the nose at the right.
1. Body: a box 400 long, 80 tall, 180 wide (front to back), raised 40 above the ground.
2. Cabin: a box 220 long, 70 tall, 160 wide, on top of the body, 40 in from its left end, tapering to 40 tall toward the right (the windscreen slope).
3. Side windows: a pocket 160 long, 40 tall, 4 deep in the front of the cabin, and the same pocket in the back of the cabin.
4. Wheels: four cylinders, 50 radius, 30 thick, axis front to back. Two in front of the body and two behind it, each pair 120 in from the left and right ends, with the wheel centres level with the bottom of the body.
5. A 20 diameter hole through the middle of each wheel.
6. Headlights: two cylinders, 12 radius, 6 long, on the right end of the body, 50 in from each side, at mid-height.
7. Merge the body and cabin into one solid. Keep the wheels and headlights as separate parts."""

LIVE_PLAN_8B_CAR = """1. body | box | width 400 height 80 depth 180 | on the ground at x 0 z 0
2. cabin | box | width 220 height 70 depth 160 taper 0.571429 | on top of body
3. front_window | pocket | length 160 height 40 depth 4 | in front of cabin at its front end
4. back_window | pocket | length 160 height 40 depth 4 | in back of cabin at its back end
5. front_left_wheel | cylinder | radius 50 height 30 | in front of body at its left end
6. front_right_wheel | cylinder | radius 50 height 30 | in front of body at its right end
7. back_left_wheel | cylinder | radius 50 height 30 | behind body at its left end
8. back_right_wheel | cylinder | radius 50 height 30 | behind body at its right end
9. front_left_wheel_hole | hole | diameter 20 | through front_left_wheel
10. front_right_wheel_hole | hole | diameter 20 | through front_right_wheel
11. back_left_wheel_hole | hole | diameter 20 | through back_left_wheel
12. back_right_wheel_hole | hole | diameter 20 | through back_right_wheel
13. front_left_headlight | cylinder | radius 12 height 6 | on the right end of body at its left end
14. front_right_headlight | cylinder | radius 12 height 6 | on the right end of body at its right end
after: merge body cabin into one solid"""


LIVE_PLAN_8B_CAR_2 = """1. body | box | width 400 height 80 depth 180 | on the ground at x 0 z 0
2. cabin | box | width 220 height 70 depth 160 taper 0.571429 | on top of body
3. front_window | pocket | length 160 height 40 depth 4 | in front of cabin at its front end
4. back_window | pocket | length 160 height 40 depth 4 | in back of cabin at its back end
5. front_left_wheel | cylinder | radius 50 height 30 | left of body at x 0 z 180
6. front_right_wheel | cylinder | radius 50 height 30 | right of body at x 400 z 180
7. back_left_wheel | cylinder | radius 50 height 30 | left of body at x 0 z -180
8. back_right_wheel | cylinder | radius 50 height 30 | right of body at x 400 z -180
9. front_wheel_hole | hole | diameter 20 | through front_right_wheel
10. back_wheel_hole | hole | diameter 20 | through back_right_wheel
11. front_left_headlight | cylinder | radius 12 height 6 | on the right end of body at x 400 z 0
12. front_right_headlight | cylinder | radius 12 height 6 | on the right end of body at x 400 z 0
after: merge body cabin into one solid"""


LIVE_PLAN_8B_CAR_3 = """1. body | box | width 400 height 80 depth 180 | on the ground
2. cabin | box | width 220 height 70 depth 160 taper 0.571429 | on top of body
3. front_window | pocket | width 160 height 40 depth 4 | in front of cabin at its left end
4. back_window | pocket | width 160 height 40 depth 4 | in back of cabin at its left end
5. front_left_wheel | cylinder | radius 50 height 30 | in front of body at its left end
6. front_right_wheel | cylinder | radius 50 height 30 | in front of body at its right end
7. back_left_wheel | cylinder | radius 50 height 30 | behind body at its left end
8. back_right_wheel | cylinder | radius 50 height 30 | behind body at its right end
9. front_left_headlight | cylinder | radius 12 height 6 | on the right end of body
10. front_right_headlight | cylinder | radius 12 height 6 | on the right end of body
11. hole | cylinder | radius 20 height 30 | in back_right_wheel
after: merge body and cabin into one solid"""


@pytest.mark.parametrize("live", [LIVE_PLAN_8B_CAR, LIVE_PLAN_8B_CAR_2, LIVE_PLAN_8B_CAR_3],
                         ids=["at-its-end", "at-x-z", "hole-with-a-height"])
def test_a_car_stands_on_four_wheels_with_windows_and_lamps(client, token, live):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(live, CAR_SPEC)
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    objs = get_scene(CONV)["objects"]
    scene = compile_scene(objs)
    body = scene.objects["body"].bbox
    assert abs(float(body[0][1]) - 0.05) < 1e-6  # lifted onto the wheels
    wheels = {w: scene.objects[w].bbox for w in ("front_left_wheel", "front_right_wheel", "back_left_wheel", "back_right_wheel")}
    for w, (lo, hi) in wheels.items():
        assert abs(float(lo[1])) < 1e-6 and abs(float(hi[1]) - 0.1) < 1e-6, w  # standing, on the ground
        assert abs(float(hi[2] - lo[2]) - 0.03) < 1e-6, w  # facing out: 30 thick front to back
    # in arches: the outer face just proud of the side, most of the wheel inside the body's outline
    assert float(wheels["front_left_wheel"][0][2]) < float(body[1][2]) < float(wheels["front_left_wheel"][1][2])
    assert float(wheels["back_left_wheel"][0][2]) < float(body[0][2]) < float(wheels["back_left_wheel"][1][2])
    car = scene.merged["part"].mesh
    for w, (lo, hi) in wheels.items():
        cx, cz = float(lo[0] + hi[0]) / 2, float(lo[2] + hi[2]) / 2
        assert not _solid_at(car, [cx, 0.104, cz], 0.002), w  # the arch over the wheel
        assert _solid_at(car, [cx, 0.104, 0.0], 0.002), w  # the body whole behind it
    assert float(wheels["front_left_wheel"][1][0]) < 0 < float(wheels["front_right_wheel"][0][0])
    for w, (lo, hi) in wheels.items():  # hub holes through the wheels' middles, front to back
        c = (lo + hi) / 2
        m = scene.objects[w].built.mesh.copy().apply_transform(scene.objects[w].instances[0])
        assert not _solid_at(m, [c[0], c[1], c[2]], 0.002) and _solid_at(m, [c[0], c[1] + 0.03, c[2]], 0.002), w
    lamps = [scene.objects[f"front_{s}_headlight"].bbox for s in ("left", "right")]
    for lo, hi in lamps:
        assert float(lo[0]) >= float(body[1][0]) - 1e-6  # on the nose, not inside it
        assert float(body[0][1]) < float(lo[1]) and float(hi[1]) < float(body[1][1])
    assert abs(float(lamps[0][0][2] - lamps[1][0][2])) > 0.05  # one each side
    cabin = next(o for o in objs if o["id"] == "cabin")
    assert len(cabin.get("cuts") or []) == 2 and {c.get("side") for c in cabin["cuts"]} == {"front", "back"}
    assert set(scene.merged) == {"part"}
    assert {o["id"] for o in objs if o.get("parent") == "part"} == {"body", "cabin"}


def test_the_spec_gives_a_cabin_a_sloping_roof_and_a_body_rounded_corners():
    from oprel.integrations.scene3d import integration
    spec = CAR_SPEC.replace("raised 40 above the ground.", "on the ground, with rounded corners 25.").replace(
        "40 in from its left end, tapering to 40 tall toward the right (the windscreen slope).",
        "its roof 130 long (the windscreen and rear window slope in), with rounded corners 12.")
    plan = integration.clean_plan(LIVE_PLAN_8B_CAR.replace(" taper 0.571429", ""), spec)
    assert "body | box | width 400 height 80 depth 180 corner 25 |" in plan
    assert "cabin | box | width 220 height 70 depth 160 roof 130 corner 12 |" in plan


CAR_SPEC_SHAPED = """Make a small car. Sizes in mm. The car's length runs left to right, with the nose at the right.

1. Body: a box 400 long, 80 tall, 180 wide (front to back), on the ground, with rounded corners 25.
2. Cabin: a box 240 long, 70 tall, 160 wide, on top of the body, its roof 130 long (the windscreen and rear window slope in), with rounded corners 12.
3. Windows: a pocket 150 long, 40 tall, 4 deep in the front of the cabin (front_window), and the same pocket in the back of the cabin (back_window).
4. Wheels: four cylinders, 50 radius, 30 thick, named front_left_wheel, front_right_wheel, back_left_wheel and back_right_wheel. The front ones go in front of the body and the back ones behind it, at its left and right ends.
5. A 20 diameter hole through the middle of each wheel.
6. Headlights: two cylinders, 12 radius, 6 thick, named front_left_headlight and front_right_headlight, on the right end of the body.
7. Merge body and cabin into one solid. Keep the wheels and headlights as separate parts."""

LIVE_PLAN_8B_CAR_SHAPED = """1. body | box | width 400 height 80 depth 180 corner 25 | on the ground
2. cabin | box | width 240 height 70 depth 160 roof 130 corner 12 | on top of body
3. front_window | pocket | width 150 height 40 depth 4 | on top of cabin at its front end
4. back_window | pocket | width 150 height 40 depth 4 | on top of cabin at its back end
5. front_left_wheel | cylinder | radius 50 height 30 | in front of body at its left end
6. front_right_wheel | cylinder | radius 50 height 30 | in front of body at its right end
7. back_left_wheel | cylinder | radius 50 height 30 | behind body at its left end
8. back_right_wheel | cylinder | radius 50 height 30 | behind body at its right end
9. front_left_headlight | cylinder | radius 12 height 6 | on top of body at its right end
10. front_right_headlight | cylinder | radius 12 height 6 | on top of body at its right end
11. hole | cylinder | radius 20 height 30 | in back_right_wheel
after: merge body and cabin into one solid"""


def test_the_spec_puts_the_windows_in_the_cabin_sides_and_the_lamps_on_the_nose(client, token):
    import asyncio
    from oprel.integrations.scene3d import integration, tools
    from oprel.integrations.scene3d.engine.compiler import compile_scene
    from oprel.integrations.scene3d.store import get_scene
    from oprel.tools.base import ToolContext
    plan = integration.clean_plan(LIVE_PLAN_8B_CAR_SHAPED, CAR_SPEC_SHAPED)
    assert "front_window | pocket | width 150 height 40 depth 4 | in front of cabin" in plan
    assert "back_window | pocket | width 150 height 40 depth 4 | behind cabin" in plan
    assert "front_left_headlight | cylinder | radius 12 height 6 | right of body" in plan
    assert "front_right_headlight | cylinder | radius 12 height 6 | right of body" in plan
    (_, args), = integration.plan_calls(plan)
    ctx = ToolContext(user_id=1, connection_id="", config={}, secrets={}, conversation_id=CONV, plan=plan)
    data = asyncio.run(tools.add_objects(ctx, args))
    assert not data["warnings"], data["warnings"]
    objs = get_scene(CONV)["objects"]
    scene = compile_scene(objs)
    cabin = next(o for o in objs if o["id"] == "cabin")
    assert {c.get("side") for c in cabin["cuts"]} == {"front", "back"}
    body = scene.objects["body"].bbox
    lamps = [scene.objects[f"front_{s}_headlight"].bbox for s in ("left", "right")]
    for lo, hi in lamps:
        assert float(lo[0]) >= float(body[1][0]) - 1e-6 and float(body[0][1]) < float(lo[1])
    assert abs(float(lamps[0][0][2] - lamps[1][0][2])) > 0.05
