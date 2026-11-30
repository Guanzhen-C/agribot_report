"""Allow DeepSeek Flash to select a visual target, with the arm stopped."""

import base64
from http.client import HTTPSConnection
import json
import math
import os


def require_config():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY in the local environment for DeepSeek target selection")
    return key


def request(instruction, candidates, directory, sectors):
    ids = [row["id"] for row in candidates]
    facts = []
    for item in candidates:
        x,y,z = item["center_in_base_m"]
        facts.append(f"编号 {item['id']}，{item['sector']}画面，"
                     f"向右偏移 {round(-1000*y)} 毫米，向前 {round(1000*x)} 毫米，"
                     f"距车体中心 {round(1000*math.hypot(x,y))} 毫米，高 {round(1000*z)} 毫米。")
    content = [{"type": "text", "text": f"用户采摘指令：{instruction}\n" + "\n".join(facts)}]
    for sector in sectors:
        data = base64.b64encode((directory / f"panorama_{sector}.jpg").read_bytes()).decode("ascii")
        content.extend(({"type": "text", "text": f"车体方位：{sector}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}))
    return dict(model="deepseek-flash", thinking={"type": "disabled"}, temperature=0.0, max_tokens=150,
        messages=[{"role": "system", "content": "按用户指令，从图中已编号候选选择一颗苹果。"
                   "候选方位以实测文字为准。比较左右时，向右偏移数值越大越靠右，越小越靠左。"
                   "没有匹配时返回 0。"},
                  {"role": "user", "content": content}],
        tools=[{"type": "function", "function": {"name": "select_apple", "parameters": {
            "type": "object", "properties": {"target_id": {"type": "integer", "enum": [0, *ids]}},
            "required": ["target_id"], "additionalProperties": False}}}],
        tool_choice={"type": "function", "function": {"name": "select_apple"}})


def parse_choice(response, candidates):
    try:
        calls = response["choices"][0]["message"]["tool_calls"]
        (call,) = calls
        function = call["function"]
        arguments = json.loads(function["arguments"])
        selected = arguments["target_id"]
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError("DeepSeek did not return a single apple selection") from error
    if (function.get("name") != "select_apple" or set(arguments) != {"target_id"}
            or type(selected) is not int):
        raise ValueError("DeepSeek did not return a valid selection")
    if selected == 0:
        raise ValueError("DeepSeek found no eligible apple for the instruction")
    if selected not in {row["id"] for row in candidates}:
        raise ValueError("DeepSeek did not select an eligible apple")
    return selected


def check_side(instruction, candidates, selected):
    right = any(term in instruction for term in ("更靠右", "最靠右", "最右"))
    left = any(term in instruction for term in ("更靠左", "最靠左", "最左"))
    if right == left:
        return
    front = [row for row in candidates if row["sector"] == "front"]
    group = front if "前方" in instruction and front else candidates
    # The stop-frame ray fixes the lateral order before any arm commands.
    target = min(group, key=lambda row: row["center_in_base_m"][1] * (1 if right else -1))
    if selected != target["id"]:
        raise ValueError("DeepSeek selection disagrees with the requested left/right position")


def choose(instruction, candidates, directory, sectors):
    key = require_config()
    body = json.dumps(request(instruction, candidates, directory, sectors), ensure_ascii=False).encode("utf-8")
    connection = HTTPSConnection("api.deepseek.com", timeout=25)
    try:
        connection.request("POST", "/chat/completions", body,
                           {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        result = connection.getresponse()
        if result.status != 200:
            raise RuntimeError(f"DeepSeek target selection returned HTTP {result.status}")
        selected = parse_choice(json.load(result), candidates)
        check_side(instruction, candidates, selected)
        return selected
    finally:
        connection.close()
