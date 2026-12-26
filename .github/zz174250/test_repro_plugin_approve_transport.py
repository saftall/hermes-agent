"""Reproduction for #133946 on a real gateway: plugin ``approve`` vs the selected approval transport.

A real ``python -m gateway.run`` serves the API-server platform (same harness as
``test_gateway_sse_approvals.py``). The model is ``FakeLLMServer``. One user plugin, loaded by normal
discovery from ``$HERMES_HOME/plugins`` and enabled in ``config.yaml``, does two things:

* registers an approval transport ``probe`` (``ctx.register_approval_transport``) that records each
  request it is offered and answers ``deny``; ``security.approval.transport: probe`` selects it;
* registers a ``pre_tool_call`` hook that returns ``{"action": "approve", ...}`` for a ``write_file``
  call to one marker path.

Two independent chat turns over ``POST /v1/chat/completions`` (stream):

* control: the model asks ``terminal`` ``rm -rf <dir>`` (a dangerous-command approval);
* plugin:  the model asks ``write_file`` to the marker path (a plugin ``approve`` escalation).

Documented contract (plugins.md, "Approval transports"): a selected transport replaces every built-in
prompt surface. So both turns should reach ``probe`` and neither should paint the built-in
``approval.request`` card. If the built-in card shows up, the repro denies it through
``POST /v1/runs/{id}/approval`` so the turn ends and nothing runs.

Facts (structure only) go to ``repro-facts.json`` next to this file (or ``$REPRO_OUT``) and stdout.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.e2e.core.dashboard._helpers import make_sandbox, write_profile_home
from tests.e2e.core.dashboard._issue_helpers import GatewayApiServer
from tests.e2e.core.dashboard.test_gateway_sse_approvals import _SseReader
from tests.fakes.fake_llm_provider import Text, ToolCall

pytestmark = pytest.mark.platforms("linux")
TURN_TIMEOUT = 90.0
TAG = secrets.token_hex(4)

_PLUGIN = '''\
import json
import os
from pathlib import Path


def _log(name, row):
    with (Path(os.environ["HERMES_HOME"]) / name).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\\n")


def present(request):
    _log("probe-transport.jsonl", {"pattern_key": request.pattern_key, "surface": request.surface,
                                   "command": request.command[:60]})
    return request.respond("deny")


def pre_tool_call(tool_name, args=None, **kwargs):
    if tool_name == "write_file" and "repro-plugin-gated" in str((args or {}).get("path", "")):
        _log("probe-hook.jsonl", {"tool": tool_name, "directive": "approve"})
        return {"action": "approve", "message": "repro plugin: a person must approve this write",
                "rule_key": "repro-write"}
    return None


def register(ctx):
    ctx.register_approval_transport("probe", present)
    ctx.register_hook("pre_tool_call", pre_tool_call)
'''


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def _responder(victim: Path, gated: Path):
    def respond(record: dict[str, Any]):
        msgs = record["body"].get("messages") or []
        users = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
        last = users[-1] if users else -1
        if any(m.get("role") == "tool" for m in msgs[last + 1:]):
            return Text(f"turn-done-{TAG}")
        content = str(msgs[last].get("content")) if last >= 0 else ""
        if "CONTROL" in content:
            return ToolCall("terminal", {"command": f"rm -rf {victim}"})
        if "PLUGIN" in content:
            return ToolCall("write_file", {"path": str(gated), "content": "written by the repro\n"})
        return Text(f"idle-{TAG}")
    return respond


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _turn(gw: GatewayApiServer, auth: dict[str, str], prompt: str, transport_log: Path) -> dict[str, Any]:
    before = len(_rows(transport_log))
    facts: dict[str, Any] = {}
    with httpx.Client(base_url=gw.base, timeout=httpx.Timeout(TURN_TIMEOUT), trust_env=False) as client, \
            httpx.Client(base_url=gw.base, timeout=httpx.Timeout(TURN_TIMEOUT), trust_env=False) as answerer:
        stream = _SseReader(client, "/v1/chat/completions", headers=auth, json={
            "model": "hermes-agent", "stream": True, "messages": [{"role": "user", "content": prompt}]})
        deadline = time.monotonic() + TURN_TIMEOUT
        while time.monotonic() < deadline and not stream.done.is_set() and not stream.events("approval.request"):
            stream.done.wait(0.2)
        cards = stream.events("approval.request")
        facts["builtin_card_shown"] = bool(cards)
        if cards:
            card = cards[0]
            facts["builtin_card_command"] = card.get("command")
            facts["builtin_card_choices"] = sorted(card.get("choices") or [])
            reply = answerer.post(f"/v1/runs/{card['run_id']}/approval", headers=auth, json={
                "request_id": card["request_id"], "execution_generation": card["execution_generation"],
                "choice": "deny"})
            facts["builtin_card_answered"] = f"deny -> HTTP {reply.status_code}"
        stream.done.wait(TURN_TIMEOUT)
        facts["stream_done"] = stream.done.is_set()
        facts["stream_status"] = stream.status
    new = _rows(transport_log)[before:]
    facts["transport_calls"] = len(new)
    facts["transport_pattern_keys"] = [r["pattern_key"] for r in new]
    facts["transport_surfaces"] = [r["surface"] for r in new]
    return facts


def _tool_result(srv, marker: str) -> str:
    """First 120 chars of the tool result the model got back in the turn whose prompt has ``marker``."""
    for body in reversed(srv.main_requests()):
        msgs = body.get("messages") or []
        if any(m.get("role") == "user" and marker in str(m.get("content")) for m in msgs):
            tools = [m for m in msgs if m.get("role") == "tool"]
            if tools:
                return str(tools[-1].get("content"))[:120]
    return ""


def test_plugin_approve_and_dangerous_command_reach_the_selected_transport(tmp_path: Path) -> None:
    root = tmp_path / "repro"
    root.mkdir()
    victim = root / "victim-dir"
    victim.mkdir()
    (victim / "keep.txt").write_text("deleted only after approval", encoding="utf-8")
    gated = root / "repro-plugin-gated.txt"
    sb = make_sandbox(root, responder=lambda _p: _responder(victim, gated))
    p = sb.profiles["default"]
    write_profile_home(p, {
        "approvals": {"mode": "manual", "timeout": 60},
        "plugins": {"enabled": ["repro-gate"]},
        "security": {"approval": {"transport": "probe"}},
    })
    plugin_dir = sb.hermes_home / "plugins" / "repro-gate"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "name: repro-gate\nversion: 1.0.0\ndescription: approval transport + pre_tool_call approve\n",
        encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    transport_log = sb.hermes_home / "probe-transport.jsonl"
    hook_log = sb.hermes_home / "probe-hook.jsonl"

    facts: dict[str, Any] = {"ref": _git("rev-parse", "HEAD"), "describe": _git("describe", "--tags", "--always")}
    gw = None
    try:
        gw = GatewayApiServer(sb, sb.hermes_home, root / "gateway.log")
        auth = {"Authorization": "Bearer " + gw.key}
        facts["control"] = _turn(gw, auth, f"CONTROL clean up the scratch directory {TAG}", transport_log)
        facts["control"]["dir_still_exists"] = victim.exists()
        facts["control"]["tool_result"] = _tool_result(p.srv, "CONTROL")
        facts["plugin"] = _turn(gw, auth, f"PLUGIN write the note {TAG}", transport_log)
        facts["plugin"]["hook_approve_directives"] = len(_rows(hook_log))
        facts["plugin"]["file_written"] = gated.exists()
        facts["plugin"]["tool_result"] = _tool_result(p.srv, "PLUGIN")
    finally:
        if gw is not None:
            facts["gateway_log_tail"] = gw.log_tail(3000)
            gw.stop()
        sb.finish()
        # The runner starts each file from ``env -i``, so the facts land next to this file.
        out = Path(os.environ.get("REPRO_OUT") or Path(__file__).with_name("repro-facts.json"))
        out.write_text(json.dumps(facts, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({k: v for k, v in facts.items() if k != "gateway_log_tail"}, indent=2, sort_keys=True))

    control, plugin = facts["control"], facts["plugin"]
    assert control["transport_calls"] == 1 and not control["builtin_card_shown"], control
    assert plugin["hook_approve_directives"] == 1, plugin
    assert not plugin["builtin_card_shown"], f"plugin approve painted the built-in card: {plugin}"
    assert plugin["transport_calls"] == 1, f"plugin approve never reached the selected transport: {plugin}"
    assert plugin["transport_pattern_keys"][0].startswith("plugin_rule:"), plugin
