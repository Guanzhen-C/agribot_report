"""Use measured observations to choose the next checked Gazebo harvest skill."""

import base64
from dataclasses import replace
from http.client import HTTPSConnection
import json
import time

import numpy as np
from PIL import Image

from panorama_selector import check_side, require_config


MODEL = "deepseek-flash"
MAX_WRIST_VIEWS = 4
TOOL_DESCRIPTIONS = {
    "select_apple": ("选择符合用户指令的全景候选，交给腕部相机。", "target_id"),
    "inspect_view": ("使用已经过碰撞和可达检查的备选腕部视角，补看当前苹果。", "view_id"),
    "refresh_wrist": ("腕部深度帧丢失时保持当前位姿，重新采集一帧同步 RGB-D。", None),
    "continue_pick": ("根据新图和可靠的果梗深度，继续本地抓取流程。", None),
    "reconsider": ("当前新的腕部观测不适合继续，重新考虑视角或候选。", None),
    "skip": ("没有合适目标或无法可靠完成，收臂后离开工位。", None),
    "verify_basket": ("查询驶离后筐内是否还保有这颗苹果。", None),
    "finish": ("独立观测已确认苹果在筐内，完成任务。", None),
    "drive_ingress": ("执行已核验的进场、停车和驶离组合。比较机械臂作业余量、进出净空、地面条件及历史拦停记录。", "route_id"),
    "evaluate_apple": ("保持机械臂静止，查询果实的腕部可达性和带果搬运预检证据。", "target_id"),
    "inspect_scene": ("移动到已检查的观察位，用两帧腕部 RGB-D 搜寻被全景遮挡的果实。", "view_id"),
    "choose_wrist_plan": ("选择同时适合观察与后续搬运的腕部计划。优先用有带果搬运预检证据的关节分支。", "plan_id"),
    "commit_delivery": ("批准这条已检查的接近、夹持、脱梗与入筐方案。优先低转动并保持果实在筐口内。", "plan_id"),
    "drive_egress": ("选择并执行从当前停车位出发的已核验退出路线，优先净空和循迹余量。", "route_id"),
}


def ranked_decision(stage, facts, options):
    """Use the same available tools with a deterministic controller for A/B trials."""
    if stage == "route":
        return "drive_ingress", min(facts["routes"], key=lambda card: card["score"])["id"]
    if stage == "wrist_plan":
        return "choose_wrist_plan", facts["plans"][0]["id"]
    if stage == "commit_delivery":
        return "commit_delivery", min(facts["verified_delivery_plans"],
                                       key=lambda card: card["joint_lift_turn_rad"])["id"]
    if stage == "departure":
        return "drive_egress", max(facts["exit_routes"],
                                   key=lambda card: (card["tracking_reserve"], card["used_for_ingress"]))["id"]
    if stage in ("panorama", "candidate_preflight") and "select_apple" in options:
        probes = facts.get("fruit_preflights", [])
        suitable = [row["target_id"] for row in probes if row["coarse_delivery_candidates"] > 0]
        if suitable:
            return "select_apple", suitable[0]
        if "evaluate_apple" in options:
            return "evaluate_apple", options["evaluate_apple"][0]
    for name in ("refresh_wrist", "inspect_view", "inspect_scene", "select_apple"):
        if name in options:
            return name, next(iter(options[name]), None)
    return next(iter(options)), None


def observation(facts, images=()):
    parts = [{"type": "input_text", "text": json.dumps(facts, ensure_ascii=False, allow_nan=False)}]
    for path in images:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        parts.append({"type": "input_text", "text": path.name})
        parts.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + data, "detail": "low"})
    return parts


def decision(history, options):
    tools = []
    for name, allowed in options.items():
        description, parameter = TOOL_DESCRIPTIONS[name]
        properties = {} if parameter is None else {parameter: {"type": "integer", "enum": list(allowed)}}
        tools.append(dict(type="function", name=name, description=description, parameters=dict(
            type="object", properties=properties, required=list(properties), additionalProperties=False)))
    tool_choice = ({"type": "function", "name": next(iter(options))} if len(options) == 1 else "required")
    body = dict(model=MODEL, input=history, tools=tools, tool_choice=tool_choice, store=False,
                reasoning={"effort": "none"}, temperature=0., max_output_tokens=512)
    connection = HTTPSConnection("api.deepseek.com", timeout=12)
    try:
        connection.request("POST", "/responses", json.dumps(body, ensure_ascii=False).encode(),
                           {"Content-Type": "application/json", "Authorization": "Bearer " + require_config()})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"DeepSeek harvest agent returned HTTP {response.status}")
        result = json.load(response)
    finally:
        connection.close()
    return [item for item in result["output"] if item["type"] == "function_call"], result["id"]


def validate(tool, options):
    if not isinstance(tool, dict):
        raise ValueError("Expected a structured harvest tool call")
    name = tool.get("name")
    if name not in options or not isinstance(tool.get("call_id"), str):
        raise ValueError("Model requested an unavailable harvest tool")
    fields = json.loads(tool["arguments"])
    parameter = TOOL_DESCRIPTIONS[name][1]
    if parameter is None and fields == {}:
        return name, None
    if (parameter is not None and isinstance(fields, dict) and set(fields) == {parameter}
            and type(fields[parameter]) is int and fields[parameter] in options[name]):
        return name, fields[parameter]
    raise ValueError("Model tool arguments did not match the current observation")


class HarvestAgent:
    def __init__(self, instruction, output, *, approach_seed=None, ask=decision, mission=False,
                 stem_drop=0., rule_baseline=False):
        self.instruction = instruction
        self.output = output
        self.ask = ask
        self.approach_seed = approach_seed
        self.mission = mission
        self.rule_baseline = rule_baseline
        self.stem_drop = stem_drop
        self.history = [{"role": "developer", "content":
                         "你负责果园采摘的高层决策。按用户指令选择果实，只能调用当前提供的工具。"
                         "没有合格果实时跳过。首次观察失败时，在用户允许的范围内优先尝试一个已检查视角。"
                         "若仅深度帧不可用而原视角仍有效，优先原位重采，以区分掉帧和遮挡。"
                         "选择视角时优先靠近原观察角度并能减少遮挡的视角。"
                         "有多个苹果且可达性不确定时，先用 evaluate_apple 查询带果搬运预检，再选果。"
                         "全景被遮挡，或现有果实缺少可行搬运方案时，可用 inspect_scene 获取新候选。"
                         "如果粗定位的搬运预检失败，但有安全腕部观察位，可以先测果梗。"
                         "只有本轮实测夹点和搬运方案都经过检查时，才可批准闭爪。"
                         "收到有效腕部深度和果梗结果后可继续。释放命令不能作为入筐证据，"
                         "以独立的筐内观测为准。"}]
        self.pending = None
        self.skipped = False
        self.recovering = False
        self.feedback = None
        self.snapshot = 0
        self.wrist_plans = {}
        self.probed_views = {}
        self.route_failures = []
        self.blocked_angles = set()

    def log(self, arm, event, **values):
        stamp = None if arm is None else arm.get_clock().now().nanoseconds
        row = dict(event=event, sim_time_ns=stamp, **values)
        with (self.output / "deepseek_agent.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if arm is not None:
            arm.event(event, **values)

    def choose(self, arm, stage, facts, options, images=()):
        if self.mission:
            self.snapshot += 1
            facts = {"snapshot_id": self.snapshot, "goal": self.instruction, **facts}
        content = observation(facts, images)
        checkpoint = len(self.history)
        if self.pending is None:
            self.history.append({"role": "user", "content": content})
        else:
            self.history.extend({"type": "function_call_output", "call_id": call_id, "output": content}
                                for call_id in self.pending)
        started = time.monotonic()
        tools = []

        def invoke(messages):
            nonlocal tools
            if self.rule_baseline:
                proposed, identifier = ranked_decision(stage, facts, options)
                parameter = TOOL_DESCRIPTIONS[proposed][1]
                response_id = f"rule:{self.snapshot}"
                response = dict(type="function_call", name=proposed, call_id=response_id,
                                arguments=json.dumps({} if parameter is None else {parameter: identifier}))
            else:
                response, response_id = self.ask(messages, options)
            tools = [response] if isinstance(response, dict) else response if isinstance(response, list) else []
            if not tools:
                raise ValueError("Expected a harvest tool call")
            calls = [validate(tool, options) for tool in tools]
            call_ids = [tool["call_id"] for tool in tools]
            previous = {row["call_id"] for row in self.history if row.get("type") == "function_call"}
            if len(set(call_ids)) != len(call_ids) or previous.intersection(call_ids):
                raise ValueError("DeepSeek repeated an already consumed action")
            if len(calls) == 1:
                name, value = calls[0]
                return name, value, response_id, call_ids
            values = [value for _, value in calls]
            if (len(calls) > facts.get("probe_budget", 0) or len(set(values)) != len(values)
                    or any(name != "evaluate_apple" for name, _ in calls)):
                raise ValueError("Only distinct read-only apple probes can be batched")
            return "evaluate_apple", values, response_id, call_ids

        try:
            try:
                name, value, response_id, call_ids = invoke(self.history)
            except (TypeError, KeyError, ValueError):
                if not self.mission or self.rule_baseline:
                    raise
                self.log(arm, "agent_action_requery", stage=stage, snapshot_id=self.snapshot,
                         rejected_tools=[row.get("name") for row in tools if isinstance(row, dict)],
                         available=list(options))
                bounded = [self.history[0], {"role": "developer", "content":
                           "上次工具调用未执行。只根据当前观测选择本次声明的一个工具。"},
                           {"role": "user", "content": content}]
                name, value, response_id, call_ids = invoke(bounded)
        except (RuntimeError, OSError, TypeError, KeyError, ValueError) as error:
            del self.history[checkpoint:]
            self.log(arm, "agent_decision_refused", stage=stage, reason=str(error),
                     rejected_tools=[row.get("name") for row in tools if isinstance(row, dict)])
            raise
        self.history.extend(tools)
        self.pending = call_ids
        self.log(arm, "agent_decision", stage=stage, tool=name, value=value, response_id=response_id,
                 call_ids=call_ids, wall_s=round(time.monotonic() - started, 3), options=options,
                 input_images=[path.name for path in images], observation=facts)
        return name, value

    def choose_route(self, routes, *, excluded=()):
        cards = []
        for number, route in enumerate(routes, 1):
            approach = route["approach"]
            cards.append(dict(id=number, score=route["score"], park=route["pose"],
                              ingress_m=approach["arc_length_m"], egress_m=route["exit"]["arc_length_m"],
                              egress_direction=route["exit"].get("direction", "reverse"),
                              egress_terrain=route["exit"].get("terrain"),
                              curvature=approach["curvature_m_inv"], reserve=approach["tracking_reserve_fraction"],
                              nominal_shoulder_range_m=route.get("nominal_shoulder_range_m"),
                              nominal_bearing_rad=route.get("nominal_bearing_rad"),
                              parking_clearance_m=route["extra_clearance_m"], terrain=approach["terrain"]))
        _, selected = self.choose(None, "route", {"instruction": self.instruction, "routes": cards,
                                                  "previous_clearance_refusals": list(excluded)},
                                  {"drive_ingress": [card["id"] for card in cards]})
        self.route_id = selected
        return routes[selected - 1]

    def skip(self, summary, reason):
        self.skipped = True
        summary.update(status="skipped", reason=reason)

    def wrist_image(self, target, metrics):
        index = len(metrics["wrist"]) - 1
        raw = self.output / f"wrist_{target-1}_{index}.npz"
        image = self.output / f"agent_wrist_{target}_{index}.jpg"
        with np.load(raw, allow_pickle=False) as frame:
            Image.fromarray(frame["rgb"]).save(image, quality=86)
        return image

    def screen_views(self, arm, target, frames, used, limit, *, approach_seed=None):
        start = arm.state()
        screened = {}
        checks = 0
        for view, (approach, _, rotation) in enumerate(frames, 1):
            if (target, view) in used or (target, view - 1) in self.blocked_angles:
                continue
            checks += 1
            try:
                seed = start
                if view == 1 and approach_seed is not None:
                    seed = arm.state([*approach_seed, *start.joint_state.position[-2:]])
                path = arm.plan(start, arm.ik(approach, rotation, seed), planning_time=1., retries=1)
            except (RuntimeError, TimeoutError) as error:
                used.add((target, view))
                self.log(arm, "agent_view_plan_refused", target_id=target, view_id=view, reason=str(error))
            else:
                screened[view] = approach, rotation, path
            if len(screened) == limit or checks >= 6:
                break
        return screened

    def screen_wrist_plans(self, arm, target, fruit, up, frames, used, *, observation=None):
        from scipy.spatial.transform import Rotation
        from mission_planning import branch_goals

        start = arm.state()
        measured = np.asarray(start.joint_state.position[:6])
        fingers = start.joint_state.position[-2:]
        accepted, scouts = [], []
        orientations = sorted(range(len(frames)), key=lambda i: (i not in (0, 9, 10), i))
        deadline = time.monotonic() + 26.
        for angle_idx in orientations:
            if time.monotonic() >= deadline:
                break
            if (target, angle_idx) in self.blocked_angles:
                continue
            approach, direction, rotation = frames[angle_idx]
            axis = up
            point = approach + .100 * direction - self.stem_drop * axis
            if observation is not None:
                point = np.asarray(observation["target"])
                axis = np.asarray(observation["stem_axis"])
                approach = point - .100 * direction
            attitude = Rotation.from_quat(rotation)
            key = target, angle_idx, tuple(np.round(approach, 4))
            if key not in self.wrist_plans:
                goals = branch_goals(arm.plant, approach, rotation, measured)
                if self.approach_seed is not None and angle_idx == 0:
                    try:
                        seed = arm.state([*self.approach_seed, *fingers])
                        goal = arm.ik(approach, rotation, seed)
                        goals.insert(0, np.asarray(goal.joint_state.position[:6]))
                    except (RuntimeError, TimeoutError):
                        pass
                self.wrist_plans[key] = goals
            for number, goal in enumerate(self.wrist_plans[key], 101 + 16 * angle_idx):
                if time.monotonic() >= deadline:
                    break
                if (target, number) in used:
                    continue
                card = dict(id=number, angle_index=angle_idx, pregrasp_in_base_m=approach.tolist(),
                            approach_joint_travel_rad=float(np.abs(goal - measured).sum()),
                            delivery_preflight="refused", geometry="wrist_rgbd" if observation else "panorama")
                try:
                    close = arm.plant.solve(point, attitude, goal)
                    arm.check_grasp_state(close, fingers)
                    forecast = arm.forecast_transfer(close, fruit.center, point, axis, direction)
                except (RuntimeError, TimeoutError) as error:
                    card["preflight_reason"] = str(error)
                    if len(scouts) >= 3:
                        continue
                else:
                    card.update(delivery_preflight="passed_at_coarse_geometry",
                                predicted_wrist_turn_rad=forecast["joint_lift_turn_rad"])
                try:
                    path = arm.plan(start, arm.state([*goal, *fingers]), planning_time=.55,
                                    planning_attempts=1, retries=1)
                except (RuntimeError, TimeoutError) as error:
                    used.add((target, number))
                    self.log(arm, "mission_wrist_branch_refused", target_id=target, view_id=number, reason=str(error))
                    continue
                choice = (card, (approach, rotation, path))
                if card["delivery_preflight"] == "refused":
                    scouts.append(choice)
                else:
                    accepted.append(choice)
                    if len(accepted) == 3:
                        break
            if accepted:
                break
        ranked = sorted(accepted + scouts, key=lambda entry: (
            entry[0]["delivery_preflight"] == "refused", entry[0]["approach_joint_travel_rad"]))[:3]
        return {card["id"]: motion for card, motion in ranked}, [card for card, _ in ranked]

    def first_wrist(self, arm, target, fruit, up, frames, used, summary):
        if self.mission:
            probe = self.probed_views.pop(target, None)
            if probe is None:
                probe = self.screen_wrist_plans(arm, target, fruit, up, frames, used)
            available, cards = probe
            if available:
                action, view = self.choose(arm, "wrist_plan", {"target_id": target, "plans": cards},
                                           {"choose_wrist_plan": [card["id"] for card in cards], "skip": []})
                if action == "skip":
                    self.skip(summary, "no_wrist_plan_selected")
                return available, view
        seed = self.approach_seed if len(summary["targets"]) == 1 else None
        available = self.screen_views(arm, target, frames, used, 1, approach_seed=seed)
        return available, next(iter(available), None)

    def inspect_scene(self, arm, scan_id, scans, detections, facts, summary):
        from mission_scout import save_scanned_apples, scene_fruits

        _, path = scans[scan_id]
        self.check_start(arm, path)
        self.log(arm, "agent_scene_scan_started", view_id=scan_id)
        arm.execute(path)
        summary["scene_scans"] = summary.get("scene_scans", 0) + 1
        self.probed_views.clear()
        try:
            found, rgb, camera, stamp = scene_fruits(arm)
        except TimeoutError:
            self.log(arm, "agent_scene_scan_result", view_id=scan_id, candidate_ids=[], reason="wrist_stream_timeout")
            return None, []
        labeled = []
        for entry in found:
            _, sector, fruit = entry
            peers = [row for row in facts
                     if np.linalg.norm(fruit.center - row["center_in_base_m"]) < .032]
            if peers:
                number = peers[0]["id"]
                detections[number - 1] = entry
                peers[0].update(center_in_base_m=fruit.center.tolist(), source="wrist_rgbd_scout")
            else:
                if len(detections) >= 8:
                    break
                detections.append(entry)
                number = len(detections)
                facts.append(dict(id=number, sector=sector, center_in_base_m=fruit.center.tolist(),
                                  source="wrist_rgbd_scout"))
            labeled.append((number, fruit))
        image = self.output / f"agent_scene_scan_{summary['scene_scans']}.jpg"
        save_scanned_apples(image, rgb, camera, labeled)
        observed_ids = [number for number, _ in labeled]
        self.log(arm, "agent_scene_scan_result", view_id=scan_id, stamp_ns=stamp,
                 candidate_ids=observed_ids, image=image.name)
        return image, observed_ids

    def views(self, arm, detections, up, metrics, make_frames):
        panorama = metrics["panorama"]
        detections = list(detections)
        summary = metrics["agent"] = dict(model="rule_baseline" if self.rule_baseline else MODEL,
                                         status="awaiting_selection", wrist_views=0, targets=[])
        facts = panorama["candidates"]
        panorama_images = tuple(self.output / f"panorama_{sector}.jpg" for sector in panorama["sectors"])
        if self.rule_baseline:
            panorama["selection"] = "mission-rule-baseline"
        options = {"skip": []}
        if facts:
            options["select_apple"] = [row["id"] for row in facts]
        context = {"instruction": self.instruction, "candidates": facts}
        if self.mission:
            approach = metrics["mobile"]["approach"]
            context["ingress"] = {"route_id": self.route_id, "arrived": True,
                                  "position_heading_error": approach["position_heading_error"],
                                  "trunk_contacts": approach["trunk_contacts"]}
        ids = options.get("select_apple", [])
        scans = {}
        scanned = set()
        probed = set()

        def offer_scans():
            from mission_scout import screened_scans

            return screened_scans(arm, up, scanned) if len(scanned) < 2 else {}

        if self.mission and ids:
            options["evaluate_apple"] = ids
            context["probe_budget"] = 2
        elif self.mission:
            scans = offer_scans()
            if scans:
                options["inspect_scene"] = list(scans)
                context["scan_views"] = [{"id": number, "view": scan[0]} for number, scan in scans.items()]
        action, target = self.choose(arm, "panorama", context, options, panorama_images)
        probes = []
        examined = 0
        probe_limit = 2
        while action in ("evaluate_apple", "inspect_scene"):
            photos = ()
            if action == "inspect_scene":
                scanned.add(target)
                image, observed_ids = self.inspect_scene(arm, target, scans, detections, facts, summary)
                photos = (image,) if image is not None else ()
                ids = [row["id"] for row in facts]
                if observed_ids:
                    probe_limit = 4
                    probed.difference_update(observed_ids)
                    probes = [row for row in probes if row["target_id"] not in observed_ids]
            else:
                for target_id in target if isinstance(target, list) else [target]:
                    examined += 1
                    probed.add(target_id)
                    fruit = detections[target_id - 1][2]
                    frames = list(make_frames(arm, fruit, up))
                    report = self.screen_wrist_plans(arm, target_id, fruit, up, frames, set())
                    self.probed_views[target_id] = report
                    _, cards = report
                    probes.append({"target_id": target_id, "checked_wrist_plans": len(cards),
                                   "coarse_delivery_candidates": sum(card["delivery_preflight"] != "refused"
                                                                     for card in cards), "plans": cards})
            options = {"skip": []}
            if ids:
                options["select_apple"] = ids
            untested = [row for row in facts if row["id"] not in probed]
            pending = [row["id"] for row in sorted(untested, key=lambda row: row.get("source") != "wrist_rgbd_scout")]
            remaining_budget = min(2, probe_limit - examined)
            if pending and remaining_budget > 0:
                options["evaluate_apple"] = pending
            scans = offer_scans() if not any(row["coarse_delivery_candidates"] > 0 for row in probes) else {}
            if scans:
                options["inspect_scene"] = list(scans)
            action, target = self.choose(arm, "candidate_preflight",
                                         context | {"fruit_preflights": probes, "probe_budget": remaining_budget,
                                                    "scan_views": [{"id": number, "view": scan[0]}
                                                                   for number, scan in scans.items()]},
                                         options, photos)
        if action == "skip":
            self.skip(summary, "no_target_selected")
            return
        self.probed_views = {target: self.probed_views[target]} if target in self.probed_views else {}

        used = set()
        refreshed = set()
        attempted = set()

        def prepare(target_id):
            check_side(self.instruction, facts, target_id)
            attempted.add(target_id)
            panorama["selected_id"] = target_id
            summary["targets"].append(target_id)
            fruit = detections[target_id-1][2]
            frames = list(make_frames(arm, fruit, up))
            return fruit, frames

        current, frames = prepare(target)
        available, view = self.first_wrist(arm, target, current, up, frames, used, summary)
        if self.skipped:
            return
        summary["status"] = "picking"
        while summary["wrist_views"] < MAX_WRIST_VIEWS:
            previous_frames = len(metrics["wrist"])
            if view is not None:
                approach, rotation, path = available[view]
                self.target = target
                self.view = view
                used.add((target, view))
                summary["wrist_views"] += 1
                self.log(arm, "agent_wrist_view", target_id=target, view_id=view, recovery=self.recovering,
                         fresh_frame_only=path is None)
                yield target-1, view-1, current, approach, rotation, path
            if self.skipped:
                return
            if summary["wrist_views"] >= MAX_WRIST_VIEWS:
                break
            self.feedback = self.feedback if view is not None else "no_checked_wrist_view"
            observed = metrics["wrist"][previous_frames:]
            recent = observed[-1] if observed else None
            available = self.screen_views(arm, target, frames, used, 2)
            alternate_cards = [{"id": key, "pregrasp_in_base_m": p.tolist()}
                               for key, (p, _, _) in available.items()]
            failures = ("final_approach_refused", "recovered_grasp_endpoint_refused", "refinement_refused")
            if self.mission and self.feedback in failures:
                geometry = next((row for row in reversed(observed) if "stem_axis" in row), None)
                measured = (current if geometry is None else replace(
                    current, center=np.asarray(geometry["fitted_center"]), radius=geometry["fitted_radius"]))
                next_frames = frames if geometry is None else list(make_frames(arm, measured, up))
                branches, cards = self.screen_wrist_plans(arm, target, measured, up, next_frames, used,
                                                         observation=geometry)
                available.update(branches)
                alternate_cards = cards + alternate_cards
            options = {"skip": []}
            if available:
                options["inspect_view"] = [card["id"] for card in alternate_cards]
            scan_options = {}
            if self.mission and not any(card.get("delivery_preflight") == "passed_at_coarse_geometry"
                                        for card in alternate_cards):
                scan_options = offer_scans()
                if scan_options:
                    options["inspect_scene"] = list(scan_options)
            can_refresh = self.feedback in ("wrist_depth_unavailable", "wrist_stream_timeout")
            if view is not None and can_refresh and (target, view) not in refreshed:
                options["refresh_wrist"] = []
            remaining = []
            for row in facts:
                if row["id"] in attempted:
                    continue
                try:
                    check_side(self.instruction, facts, row["id"])
                except ValueError:
                    continue
                remaining.append(row["id"])
            if remaining:
                options["select_apple"] = remaining
            images = (self.wrist_image(target, metrics),) if recent is not None else ()
            context = dict(target_id=target, last_view_id=view, failure=self.feedback, wrist=recent,
                           alternate_views=alternate_cards,
                           scan_views=[{"id": number, "view": scan[0]} for number, scan in scan_options.items()],
                           alternate_fruits=[row for row in facts if row["id"] in remaining])
            if scan_options:
                context["recovery_evidence"] = "无已通过搬运预检的备选角度，可先腕部搜寻新果实。"
            action, chosen = self.choose(arm, "recover_view", context, options, images)
            if action == "inspect_scene":
                scanned.add(chosen)
                image, observed_ids = self.inspect_scene(arm, chosen, scan_options, detections, facts, summary)
                found = [number for number in observed_ids if number not in attempted]
                if not found:
                    view = None
                    self.feedback = "scene_scan_found_no_new_candidate"
                    continue
                action, chosen = self.choose(arm, "scout_recovery", {
                    "candidates": [row for row in facts if row["id"] in found],
                    "previous_target": target}, {"select_apple": found, "skip": []},
                    (image,) if image is not None else ())
            if action == "skip":
                self.skip(summary, self.feedback)
                return
            self.recovering = True
            if action == "inspect_view":
                view = chosen
            elif action == "refresh_wrist":
                refreshed.add((target, view))
                available = {view: (approach, rotation, None)}
            else:
                target = chosen
                current, frames = prepare(target)
                available, view = self.first_wrist(arm, target, current, up, frames, used, summary)
                if self.skipped:
                    return
        self.skip(summary, "wrist_view_budget_exhausted")

    def select_delivery(self, arm, metrics, path, fruit, point, axis, direction, *, forecasts=None):
        options = forecasts if forecasts is not None else arm.forecast_mission_delivery(
            np.asarray(path.points[-1].positions), fruit.center, point, axis, direction)
        cards = [dict(id=number, **option) for number, option in enumerate(options, 1)]
        _, selected = self.choose(arm, "commit_delivery", {
            "target_id": self.target, "grasp": metrics["wrist"][-1], "proposed_grasp_point_m": point.tolist(),
            "verified_delivery_plans": cards},
            {"commit_delivery": [card["id"] for card in cards], "reconsider": []},
            (self.wrist_image(self.target, metrics),))
        if selected is None:
            raise RuntimeError("DeepSeek requested a different grasp before closing")
        self.check_start(arm, path)
        return options[selected-1] | {"agent_delivery_id": selected}

    def plan_precise_grasp(self, arm, metrics, fruit, point, axis, direction, rotation, verify_stem, make_pose):
        """Retry nearby supported stem points when the nominal pose cannot deliver."""
        refused = []
        for offset in (0., .004, .008):
            if self.stem_drop + offset > .018 + 1.e-9:
                continue
            target, direction_axis = point, axis
            if offset:
                verified = verify_stem(point - offset * axis, axis)
                if verified is None:
                    continue
                target, direction_axis, _ = verified
                if np.dot(target - fruit.center, direction_axis) < fruit.radius + .004:
                    continue
            try:
                path = arm.cartesian(arm.state(), make_pose(target, rotation))
                forecasts = arm.forecast_mission_delivery(np.asarray(path.points[-1].positions),
                                                          fruit.center, target, direction_axis, direction)
            except RuntimeError as error:
                refused.append({"offset_m": offset, "reason": str(error)})
                continue
            plan = self.select_delivery(arm, metrics, path, fruit, target, direction_axis, direction,
                                        forecasts=forecasts)
            metrics["grasp_point_selection"] = {"offset_m": offset, "target": target.tolist(),
                                                "refusals": refused}
            return path, target, direction_axis, plan
        metrics["grasp_point_selection"] = {"refusals": refused}
        reason = refused[-1]["reason"] if refused else "No depth-supported grasp point was available"
        raise RuntimeError(reason)

    def authorize_departure(self, arm, metrics, routes):
        ready = (metrics["phase"] == "agent_skipped" or
                 metrics["phase"] == "tray_and_stow_verified" and metrics["tray_after_stow"]["inside_tray"])
        if not ready:
            raise RuntimeError("Departure requires a stowed arm and a verified harvest outcome")
        harvested = metrics["phase"] == "tray_and_stow_verified"
        facts = {"route_id": self.route_id, "arm_stowed": True, "basket_verified": harvested,
                 "exit_routes": routes}
        if harvested:
            facts["receipt"] = {"grip_confirmed": True, "detached": True, "released": True,
                                "carry_matches_agent_plan": metrics.get("carry", {}).get("matched_agent_plan")}
        _, selected = self.choose(arm, "departure", facts, {"drive_egress": [card["id"] for card in routes]})
        return selected

    @staticmethod
    def check_start(arm, path):
        arm.wait_observation()
        actual = [arm.joints[name] for name in path.joint_names]
        if not np.allclose(actual, path.points[0].positions, rtol=0., atol=.006):
            raise RuntimeError("Arm moved away from the starting state of the offered wrist path")

    def matches_target(self, center, metrics):
        nearest = min(metrics["panorama"]["candidates"],
                      key=lambda row: np.linalg.norm(center - row["center_in_base_m"]))
        return nearest["id"] == self.target

    def confirm_view(self, arm, metrics, rotation):
        if not self.recovering:
            return True
        wrist = metrics["wrist"][-1]
        if not wrist["camera_handoff"] or not wrist["stem"]:
            raise RuntimeError("Recovery requires a fresh wrist observation of the same apple and its stem")
        start = arm.state()
        try:
            arm.ik(wrist["target"], rotation, start)
        except (RuntimeError, TimeoutError) as error:
            self.feedback = "recovered_grasp_endpoint_refused"
            wrist["endpoint_refusal"] = str(error)
            if self.mission and "manipulator_gripper_shell" in str(error):
                angle_idx = (self.view - 101) // 16 if self.view >= 101 else self.view - 1
                self.blocked_angles.add((self.target, angle_idx))
            return False
        checked = start.joint_state
        facts = {"target_id": self.target, "wrist": wrist}
        photos = (self.wrist_image(self.target, metrics),)
        options = {"continue_pick": [], "reconsider": [], "skip": []}
        action, _ = self.choose(arm, "recheck_stem", facts, options, photos)
        if action == "continue_pick":
            arm.wait_observation()
            actual = [arm.joints[name] for name in checked.name]
            if not np.allclose(actual, checked.position, rtol=0., atol=.006):
                raise RuntimeError("Arm moved while the model reviewed the wrist observation")
            return True
        self.feedback = "agent_requested_another_view"
        if action == "skip":
            self.skip(metrics["agent"], "agent_declined_after_wrist_check")
        return False

    def confirm_harvest(self, arm, metrics):
        summary = metrics["agent"]
        contact = metrics["grip"]["fruit"]
        outcome = metrics["mobile"]["tray_after_exit"]
        verified = (metrics["mobile"]["complete"] is True and outcome["inside_tray"] is True
                    and contact == metrics["detach"]["fruit"] == metrics["release"]["fruit"] == outcome["model"])
        if not verified:
            raise RuntimeError("The local harvest evidence did not verify the same fruit after egress")
        try:
            self.choose(arm, "released", {"grip_confirmed": True, "stem_detached": True, "released": True},
                        {"verify_basket": []})
            self.choose(arm, "basket", {"inside_tray": True, "same_fruit": True, "after_vehicle_exit": True},
                        {"finish": []})
        except (RuntimeError, OSError, TypeError, KeyError, ValueError) as error:
            summary.update(status="local_harvest_verified", agent_confirmation_error=str(error))
        else:
            summary.update(status="verified")
