"""Qwen4 native segmented xhigh prompts for the existing XML D1+D2 and raw successor runner."""
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator
from spork_core.qwen import QwenToolCallAdapter
from spork_core.qwen35_native import NativeQwen35Adapter, typed_value, FUNCTION, PARAMETER

WEIGHTS = Path(os.environ["SPORK_CODEX_MODEL"])
EFFORT = "xhigh"


class NativeTokens:
    """The core encodes a rendered prompt once. Pass already-segmented IDs through unchanged."""
    def __init__(self):
        from transformers import AutoTokenizer
        self.native = AutoTokenizer.from_pretrained(WEIGHTS, trust_remote_code=True, local_files_only=True)
        if self.native.__class__.__name__ != "Qwen4Tokenizer":
            raise ValueError(f"Unexpected tokenizer {type(self.native)}")
        if self.encode("<tool_call>") != [248058] or self.encode("</think>") != [248069]:
            raise ValueError("Unexpected tool or reasoning token")

    def encode(self, prompt, **kwargs):
        if isinstance(prompt, list):
            return prompt
        return self.native.encode(prompt)

    def decode(self, ids, **kwargs):
        return self.native.decode(ids)


class Qwen4Adapter(NativeQwen35Adapter):
    # Inherit the XML protocol name used by timed_retry and the native XML
    # confidence rule (minimum logprob across the generated function header).
    history_policy = "fixed-user tau2: omit completed reasoning and tool-turn prose, keep schema-ordered XML and observations"
    main_stop = ("</tool_call>", "<|im_end|>")
    probe_stop = main_stop

    def __init__(self, tokenizer, tools, runtime_tools):
        QwenToolCallAdapter.__init__(self, tokenizer, tools)
        functions = [t.get("function", t) for t in runtime_tools]
        self.schemas = {f["name"]: f["parameters"] for f in functions}
        self.validators = {k: Draft202012Validator({**v, "additionalProperties":False})
                           for k,v in self.schemas.items()}

    @staticmethod
    def visible_answer(text):
        return text.rsplit("</think>",1)[-1].removesuffix("<|im_end|>").strip()

    def _parse(self, text):
        visible = self.visible_answer(text)
        if visible.count("<tool_call>") != 1:
            return None
        xml = visible[visible.index("<tool_call>"):].strip()
        if not xml.endswith("</tool_call>"):
            return None
        match = FUNCTION.fullmatch(xml.removesuffix("</tool_call>").strip())
        if not match or match[1] not in self.schemas:
            return None
        name, body = match.groups()
        properties = self.schemas[name].get("properties", {})
        arguments = {}
        if PARAMETER.sub("", body).strip():
            return None
        for key, value in PARAMETER.findall(body):
            if key in arguments or key not in properties:
                return None
            try:
                arguments[key] = typed_value(value, properties[key])
            except (ValueError, TypeError):
                return None
        if self.validators[name].is_valid(arguments):
            return {"name":name, "arguments":arguments}
        return None

    def validate_actor_completion(self, text):
        call = self._parse(text)
        if "</think>" not in text and not call:
            raise RuntimeError("Qwen4 returned neither a reasoning end nor a valid tool call")
        visible = self.visible_answer(text)
        if ("<tool_call>" in visible or "<function=" in visible) and not call:
            raise RuntimeError("Qwen4 produced a malformed or schema-invalid tool call")

    def prediction_prompt_ids(self, prompt_ids, visible_ids, text):
        # Only the D1/D2 tool predictor forces a call. The actor remains unconstrained.
        prefix = "" if "</think>" in text else "</think>"
        return list(prompt_ids) + list(visible_ids) + self.tokenizer.encode(prefix + "<tool_call>\n<function")

    def speculative_tool_message(self, call):
        return super().speculative_tool_message(call) + "</tool_call>"

    def render_main_prompt(self, messages, *, enable_thinking, effort=EFFORT):
        normalized = []
        for message in messages:
            if message["role"] != "assistant":
                normalized.append(message)
                continue
            text = message["content"]
            call = self._parse(text)
            if not call:
                raise ValueError("Tool history lacks a validated assistant call")
            # Fixed-user tau2 only. Never edit the recorded generation or the tool executor's call.
            # Canonicalize both provisional and committed historical inputs, including earlier turns.
            props = self.schemas[call["name"]]["properties"]
            args = call["arguments"]
            ordered = {k:args[k] for k in props if k in args}
            if ordered != args:
                raise ValueError("Schema order changed arguments")
            call = dict(name=call["name"], arguments=ordered)
            normalized.append(dict(role="assistant", content="", reasoning_content="",
                                   tool_calls=[{"type":"function","function":call}]))
        return self.tokenizer.native.apply_chat_template(
            normalized, tools=self.tools, add_generation_prompt=True, tokenize=True, return_dict=False,
            enable_thinking=enable_thinking, reasoning_effort=effort, preserve_thinking=False)
