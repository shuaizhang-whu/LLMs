"""Qwen3.5 MoE with the JSON tool protocol used by HTTP SPORK."""
from __future__ import annotations

import json

from jsonschema import Draft202012Validator

from .qwen import FORK_PREFIX, QwenToolCallAdapter
from .qwen35_native import NativeQwen35Adapter, visible_text


class JsonQwen35Adapter(QwenToolCallAdapter):
    name = "qwen3.5_json_tool_call"
    tool_open_token_id = 248058
    history_policy = "drop_completed_reasoning_keep_visible_text_and_canonical_json_tools"
    token_metrics = NativeQwen35Adapter.token_metrics
    validate_actor_completion = NativeQwen35Adapter.validate_actor_completion

    def __init__(self, tokenizer, tools):
        super().__init__(tokenizer, tools)
        if tokenizer.encode("<tool_call>", add_special_tokens=False) != [self.tool_open_token_id]:
            raise ValueError("Unexpected MoE tool boundary")
        functions = [tool.get("function", tool) for tool in tools]
        self.validators = {f["name"]: Draft202012Validator(
            {**f["parameters"], "additionalProperties": False}) for f in functions}
        signatures = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
        self.instructions = (
            "\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> tags:"
            "\n<tools>\n" + signatures + "\n</tools>\n\nFor each function call, return a JSON object"
            " with function name and arguments within <tool_call></tool_call> tags:\n"
            '<tool_call>\n{"name": "<function-name>", "arguments": {}}\n</tool_call>'
        )

    def _parse(self, text):
        text = visible_text(text)
        if text.count("<tool_call>") != 1:
            return None
        body = text.partition("<tool_call>")[2].partition("</tool_call>")[0]
        try:
            call = json.loads(body)
        except ValueError:
            return None
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            return None
        name, args = call["name"], call["arguments"]
        if not isinstance(name, str) or name not in self.validators or not isinstance(args, dict):
            return None
        return call if self.validators[name].is_valid(args) else None

    parse_main_tool_call = _parse

    def parse_probe_tool_call(self, text):
        return self._parse(FORK_PREFIX + text)

    def speculative_tool_message(self, call):
        return "<tool_call>\n" + json.dumps(
            {"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False
        ) + "\n</tool_call>"

    def render_main_prompt(self, messages, *, enable_thinking):
        normalized = []
        for original in messages:
            message = original.copy()
            if message["role"] == "system":
                message["content"] += self.instructions
            elif message["role"] == "assistant":
                text = visible_text(message["content"])
                call = self._parse(text)
                if call:
                    before, _, tail = text.partition("<tool_call>")
                    after = tail.partition("</tool_call>")[2]
                    text = before + self.speculative_tool_message(call) + after
                message.update(content=text, reasoning_content="")
            normalized.append(message)
        # Supplying tools= here would silently reinstate the model's native XML instruction.
        return self.tokenizer.apply_chat_template(normalized, tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking)

    def build_probe_prompt(self, messages, *, enable_thinking, observed_main_prefix=None):
        prompt = self.render_main_prompt(messages, enable_thinking=enable_thinking)
        observed = (observed_main_prefix or "").removeprefix("<think>\n")
        if enable_thinking and "</think>" not in observed:
            observed += "\n</think>\n\n"
        return prompt + observed + FORK_PREFIX
