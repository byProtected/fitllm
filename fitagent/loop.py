"""Multi-step tool execution loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .client import LlmClient
from .tools import TOOL_SCHEMAS, SessionTracker, ToolExecutor
from .tui import ConsoleUI

SYSTEM_PROMPT_TEMPLATE = """You are a local coding assistant working inside: {workspace}.
You can read/write/edit files, run shell commands, search the web, and fetch URLs.
Constraints:
1. Never modify OS system files or format/wipe drives.
2. Never POST or upload local files to external hosts without user confirmation.

Use native tool calls when available, or emit:
<tool_call>{{"name": "<tool>", "arguments": {{...}}}}</tool_call>
Verify edits and builds before reporting completion."""


class AgentSession:
    def __init__(
        self,
        client: LlmClient,
        workspace: str | Path = ".",
        max_steps: int = 24,
        auto_deny_exfil: bool = False,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.client = client
        self.max_steps = max_steps
        self.tracker = SessionTracker()
        self.ui = ConsoleUI(client.model, client.api_base, self.tracker)
        confirm_cb = None if auto_deny_exfil else self.ui.confirm_network
        self.executor = ToolExecutor(self.workspace, tracker=self.tracker, confirm_network_cb=confirm_cb)
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(workspace=self.workspace)}
        ]

    def run_turn(self, user_prompt: str) -> str:
        self.messages.append({"role": "user", "content": user_prompt})
        last_text = ""

        for _ in range(self.max_steps):
            self.ui.set_action("thinking")
            self.ui.render_status_bar()
            resp = self.client.chat_stream(
                self.messages,
                tools=TOOL_SCHEMAS,
                on_token=self.ui.on_stream_token,
            )
            self.ui.finish_stream(resp.tokens_generated, resp.tok_per_sec, resp.model_reported)
            last_text = resp.content

            if not resp.tool_calls:
                self.messages.append({"role": "assistant", "content": resp.content})
                return resp.content

            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                    }
                    for tc in resp.tool_calls
                ],
            }
            self.messages.append(assistant_msg)

            for tc in resp.tool_calls:
                preview = json.dumps(tc.arguments, ensure_ascii=False)
                self.ui.log_tool(tc.name, preview)
                result = self.executor.execute(tc.name, tc.arguments)
                self.ui.log_tool_result(tc.name, result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result[:14000],
                    }
                )

        return last_text
