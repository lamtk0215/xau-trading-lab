#!/usr/bin/env python3
"""
Local stdio MCP server for xau-trading-lab (stdlib-only JSON-RPC 2.0).

Exposes safe, local-first engine tools to MCP clients (Cursor, Claude Code,
Codex, Antigravity) without credentials or direct broker execution.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from engine.pretrade_audit import load_entries, record_decision, summarize


BASE_DIR = Path(__file__).resolve().parent.parent
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "xtl_health",
        "description": "Check local engine scripts, data CSV count, and log file presence.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "xtl_discipline",
        "description": "Run engine/discipline_audit.py and return compliance, Elder 6%, and streak metrics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "xtl_heat",
        "description": "Run engine/portfolio_heat.py and return 20d/60d correlation clusters.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "xtl_audit_summary",
        "description": "Return summary counts of logs/pretrade_audit.jsonl.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "xtl_audit_list",
        "description": "List recent pre-trade audit log entries.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "default": 20}},
        },
    },
    {
        "name": "xtl_audit_record",
        "description": "Evaluate deterministic Playbook gates and append a pre-trade decision (paper_only=true default).",
        "inputSchema": {
            "type": "object",
            "required": ["symbol"],
            "properties": {
                "symbol": {"type": "string"},
                "action": {"type": "string", "default": "ENTRY"},
                "playbook": {"type": "string", "default": "V2.4"},
                "risk_pct": {"type": "number", "default": 0.5},
                "theme": {"type": "string", "default": ""},
                "ai_verdict": {"type": "string", "default": "ALLOW"},
                "reason": {"type": "string", "default": ""},
                "sniper_solo": {"type": "boolean", "default": False},
                "in_blackout": {"type": "boolean", "default": False},
                "elder_used_pct": {"type": "number"},
                "paper_only": {"type": "boolean", "default": True},
            },
        },
    },
]


def _run_cli(cmd: str) -> Any:
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "engine" / "xtl_cli.py"), cmd],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"output": proc.stdout.strip()}


def handle_tool_call(name: str, args: dict[str, Any]) -> Any:
    if name in {"xtl_health", "xtl_discipline", "xtl_heat"}:
        return _run_cli(name.replace("xtl_", ""))
    if name == "xtl_audit_summary":
        return summarize(load_entries())
    if name == "xtl_audit_list":
        limit = max(0, int(args.get("limit", 20)))
        return load_entries()[-limit:]
    if name == "xtl_audit_record":
        return record_decision(
            symbol=str(args["symbol"]),
            action=str(args.get("action", "ENTRY")),
            playbook=str(args.get("playbook", "V2.4")),
            risk_pct=float(args.get("risk_pct", 0.5)),
            theme=str(args.get("theme", "")),
            ai_verdict=str(args.get("ai_verdict", "ALLOW")),
            reason=str(args.get("reason", "")),
            sniper_solo=bool(args.get("sniper_solo", False)),
            in_blackout=bool(args.get("in_blackout", False)),
            elder_used_pct=args.get("elder_used_pct"),
            paper_only=bool(args.get("paper_only", True)),
        )
    raise ValueError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "xau-trading-lab", "version": "0.1.0"},
        }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            payload = handle_tool_call(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
