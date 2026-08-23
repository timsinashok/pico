"""Spoken command -> structured goal.

The rule parser handles the whole command vocabulary and is what runs on the
robot by default: it is instant, offline, and never invents an action. The
Claude parser is opt-in (``voice.llm_intent: true``) for phrasings the rules do
not cover — "you can head back where you came from" — and falls back to the
rules on any error, because a robot that stops working when the wifi drops is
not much of a robot.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

log = logging.getLogger("pico.intent")

ACTIONS = {
    "stop":     "halt the motors",
    "explore":  "wander safely and build memory",
    "find":     "search for a named object and drive to it",
    "goto":     "drive to a remembered place",
    "home":     "return to the first place seen this run",
    "remember": "name the place the robot is at right now",
    "where":    "answer where an object was last seen",
    "report":   "describe what the robot sees and remembers",
    "forget":   "wipe the memory database",
    "help":     "list what can be said",
    "quit":     "shut down",
}


@dataclass
class Intent:
    action: str
    target: str = ""
    raw: str = ""
    source: str = "rules"

    def __str__(self) -> str:
        return f"{self.action}({self.target})" if self.target else self.action


RULES: list[tuple[str, str]] = [
    (r"\b(stop|halt|freeze|stay|wait|brake)\b", "stop"),
    (r"\b(quit|exit|shut ?down|good ?bye)\b", "quit"),
    (r"\b(help|what can (you|i) (do|say)|commands)\b", "help"),
    (r"\b(forget everything|wipe (your )?memory|start over|reset memory)\b", "forget"),
    (r"\b(explore|wander|look around|drive around|roam|patrol)\b", "explore"),
    (r"\b(go (back )?home|come back|return|back to (the )?start)\b", "home"),
    (r"\bwhere (is|are|did you see|was)\b\s*(?:the|a|an|my)?\s*(?P<t>.+)", "where"),
    (r"\b(?:this is|call this|remember this (?:place|spot) as|name this)\b\s*"
     r"(?:the|a|an|my)?\s*(?P<t>.+)", "remember"),
    (r"\b(?:go|drive|head|move|navigate)\s+(?:back\s+)?to\s+(?:the|a|an|my)?\s*(?P<t>.+)", "goto"),
    (r"\b(?:find|look for|search for|fetch|get|locate|approach)\s+"
     r"(?:the|a|an|my)?\s*(?P<t>.+)", "find"),
    (r"\b(what do you (see|remember)|report|status|describe)\b", "report"),
]

# Words that survive from "go to the red cup over there please" -> "red cup".
TRAIL = re.compile(r"\b(please|now|over there|for me|thanks|thank you|ok|okay)\b")


class RuleIntentParser:
    def parse(self, text: str) -> Intent:
        raw = text.strip()
        low = TRAIL.sub("", raw.lower()).strip(" .,!?")
        if not low:
            return Intent("none", raw=raw)
        for pattern, action in RULES:
            m = re.search(pattern, low)
            if m:
                target = ""
                if "t" in (m.groupdict() or {}) and m.group("t"):
                    target = m.group("t").strip(" .,!?")
                return Intent(action, target, raw=raw)
        return Intent("unknown", raw=raw)


class ClaudeIntentParser:
    """Structured-output call that maps free speech onto the same vocabulary.

    Deliberately constrained: Claude picks an action from a fixed enum and pulls
    out a target string. It never touches the motors — the planner and the
    reactive avoider still decide everything about how the robot moves.
    """

    SCHEMA = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": sorted(ACTIONS) + ["unknown", "none"]},
            "target": {"type": "string", "description": "object or place name, else empty"},
        },
        "required": ["action", "target"],
        "additionalProperties": False,
    }

    def __init__(self, model: str = "claude-opus-5", fallback: RuleIntentParser | None = None):
        import anthropic  # noqa: PLC0415

        self.client = anthropic.Anthropic()
        self.model = model
        self.fallback = fallback or RuleIntentParser()
        self.system = (
            "You convert speech into commands for a small desk robot with a camera.\n"
            "Choose exactly one action:\n"
            + "\n".join(f"  {k}: {v}" for k, v in ACTIONS.items())
            + "\nPut the object or place name in `target` (empty string when there is "
              "none). Use `unknown` if nothing fits. Never guess a target that was "
              "not spoken."
        )

    def parse(self, text: str) -> Intent:
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=256,
                system=self.system,
                messages=[{"role": "user", "content": text}],
                output_config={"effort": "low",
                               "format": {"type": "json_schema", "schema": self.SCHEMA}},
            )
            data = json.loads(next(b.text for b in resp.content if b.type == "text"))
            return Intent(data["action"], data.get("target", ""), raw=text, source="claude")
        except Exception as exc:  # noqa: BLE001 - network, auth, quota: fall back and drive on
            log.warning("Claude intent parse failed (%s); using rules", exc.__class__.__name__)
            return self.fallback.parse(text)


def make_parser(use_llm: bool = False, model: str = "claude-opus-5"):
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return ClaudeIntentParser(model)
        except Exception as exc:  # noqa: BLE001
            log.warning("Claude parser unavailable (%s); using rules", exc.__class__.__name__)
    elif use_llm:
        log.warning("voice.llm_intent is on but ANTHROPIC_API_KEY is unset; using rules")
    return RuleIntentParser()
