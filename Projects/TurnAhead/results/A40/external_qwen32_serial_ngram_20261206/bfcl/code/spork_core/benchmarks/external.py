"""Independent, local Qwen3 tool workloads. Gold material is used only by score()."""
import copy
import hashlib
import importlib
import io
import json
import pickle
import random
import re
import time
import uuid
from collections import Counter
from decimal import localcontext
from pathlib import Path
from threading import Lock

from spork_core.executors import Tau2ToolExecutor
from spork_core.qwen import QwenToolCallAdapter

WORKLOADS = ("bfcl", "hotpotqa")
ARMS = ["Origin", "spork", "raw"]
NGRAM = dict(method="ngram", num_speculative_tokens=20, prompt_lookup_min=2, prompt_lookup_max=20)
DATA = Path(__file__).resolve().parents[4] / "Datasets/turnahead_external"
BFCL_FILE = "BFCL_v4_multi_turn_base.json"
_MATH_LOCK = Lock()


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def bfcl_data():
    import bfcl_eval
    return Path(bfcl_eval.__file__).parent / "data"


def task_plan(workload, seed, requested):
    if workload == "bfcl":
        data = bfcl_data()
        files = [data / BFCL_FILE, data / "possible_answer" / BFCL_FILE]
        cases = json_lines(files[0])
        gold = {r["id"]: r["ground_truth"] for r in json_lines(files[1])}
        for case in cases:
            case["gold"] = gold[case["id"]]
        if len(cases) != 200 or len({c["id"] for c in cases}) != 200:
            raise ValueError("Expected the complete 200-case BFCL Multi-Turn Base release")
        files += sorted((data / "multi_turn_func_doc").glob("*.json"))
        files += sorted((data.parent / "eval_checker/multi_turn_eval").rglob("*.py"))
        files.append(data.parent / "constants/executable_backend_config.py")
    else:
        import pyarrow.parquet as pq
        files = [DATA / "hotpot.parquet", DATA / "hotpot_evaluate_v1.py"]
        table = pq.read_table(files[0])
        ids = table.column("id").to_pylist()
        if len(ids) != 7405 or len(set(ids)) != len(ids):
            raise ValueError("Expected 7405 unique HotpotQA distractor development IDs")
        chosen = random.Random(seed).sample(sorted(ids), 200)
        index = {v: i for i, v in enumerate(ids)}
        cases = table.take([index[k] for k in chosen]).to_pylist()

    by_id = {row["id"]: row for row in cases}
    keys = requested.split(",") if requested else list(by_id)
    if len(set(keys)) != len(keys) or not set(keys) <= by_id.keys():
        raise ValueError("Requested IDs must be unique members of the frozen workload")
    split = "validation" if workload == "hotpotqa" else "test"
    selected = [dict(domain=workload, task_id=k, group_id=k, split=split) for k in keys]
    return selected, by_id, files


def schema(value):
    if isinstance(value, list):
        return [schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: schema(v) for k, v in value.items()}
    if isinstance(result.get("type"), str):
        result["type"] = {"dict": "object", "float": "number"}.get(result["type"], result["type"])
    return result


class BfclEnv:
    def __init__(self, case):
        from bfcl_eval.constants.executable_backend_config import (
            CLASS_FILE_PATH_MAPPING, MULTI_TURN_FUNC_DOC_FILE_MAPPING, STATELESS_CLASSES)
        self.instances = {}
        self.owners = {}
        self.schemas = []
        for name in case["involved_classes"]:
            cls = getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[name]), name)
            instance = cls()
            if name not in STATELESS_CLASSES:
                instance._load_scenario(copy.deepcopy(case["initial_config"].get(name, {})), long_context=False)
            self.instances[name] = instance
            docs = bfcl_data() / "multi_turn_func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[name]
            for doc in json_lines(docs):
                func = doc["name"]
                self.owners[func] = name
                self.schemas.append({"type": "function", "function": {
                    "name": func, "description": doc["description"], "parameters": schema(doc["parameters"])}})

    @staticmethod
    def format_result(value):
        if isinstance(value, dict):
            try:
                return json.dumps(value)
            except TypeError:
                pass  # The upstream checker stringifies non-JSON math results.
        return str(value)

    def invoke(self, name, args):
        owner = self.owners.get(name)
        if owner is None:
            return f"Error during execution: unknown tool {name}"
        try:
            method = getattr(self.instances[owner], name)
            if owner == "MathAPI":
                # Upstream changes process-global mpmath precision inside logarithm.
                import mpmath
                with _MATH_LOCK, localcontext(), mpmath.workdps(15):
                    return self.format_result(method(**args))
            return self.format_result(method(**args))
        except Exception as exc:  # BFCL returns tool exceptions as observations.
            return f"Error during execution: {exc}"

    def get_db_hash(self):
        # BFCL File._last_modified is write-only and excluded by File.__eq__.
        # Keep filesystem links, ordering, current directory and RNG state intact.
        from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system import File
        buf = io.BytesIO()
        encoder = pickle.Pickler(buf, protocol=4)
        encoder.dispatch_table = {File: lambda file: (File, (file.name, file.content))}
        encoder.dump(self.instances)
        return hashlib.sha256(buf.getvalue()).hexdigest()

    def get_user_db_hash(self):
        return None


def text_tool(name, description, arg):
    return {"type":"function", "function":{"name":name, "description":description, "parameters":{
        "type":"object", "properties":{arg:{"type":"string"}}, "required":[arg]}}}


class HotpotEnv:
    schemas = [text_tool("search", "Search this question's local evidence collection. Returns up to five titles by lexical overlap.", "query"),
               text_tool("read", "Read a paragraph by exact title. Sentence numbers start at zero.", "title")]

    def __init__(self, case):
        self.docs = dict(zip(case["context"]["title"], case["context"]["sentences"], strict=True))
        self.task_id = case["id"]

    def invoke(self, name, args):
        if name == "read" and isinstance(args.get("title"), str) and args["title"] in self.docs:
            return json.dumps(list(enumerate(self.docs[args["title"]])), ensure_ascii=False)
        if name == "search" and isinstance(args.get("query"), str):
            words = set(re.findall(r"\w+", args["query"].casefold()))
            def rank(title):
                title_words = set(re.findall(r"\w+", title.casefold()))
                body = set(re.findall(r"\w+", " ".join(self.docs[title]).casefold()))
                return -(3 * len(words & title_words) + len(words & body)), title
            hits = [title for score, title in sorted(map(rank, self.docs)) if score < 0]
            return json.dumps(hits[:5], ensure_ascii=False)
        return "Unknown tool, invalid argument or missing title."

    def get_db_hash(self):
        return self.task_id  # read-only corpus, frozen by the input hash

    def get_user_db_hash(self):
        return None


class ExternalExecutor(Tau2ToolExecutor):
    def _execute_on_env(self, env, tool_call):
        start = time.perf_counter()
        text = env.invoke(tool_call["name"], tool_call["arguments"])
        real = time.perf_counter() - start
        delay = max(0., self.floor_s - real)
        if delay:
            time.sleep(delay)
        return text, time.perf_counter() - start, real, delay


def setup(workload, tokenizer, case, floor):
    system = "Use one tool call at a time. Answer the current user once their request is complete."
    if workload == "bfcl":
        env = BfclEnv(case)
        turns = case["question"]
    else:
        env = HotpotEnv(case)
        # Only titles are initially visible. The order carries no gold labels.
        system += (' Use search and read to gather evidence. Reply with JSON only: '
                   '{"answer":"short answer","supporting_facts":[["exact title",0]]}. '
                   'Available titles: ' + json.dumps(sorted(env.docs), ensure_ascii=False))
        turns = [[{"role":"user","content":case["question"]}]]
    messages = [{"role":"system","content":system}, *copy.deepcopy(turns[0])]
    return QwenToolCallAdapter(tokenizer, env.schemas), messages, ExternalExecutor(env, floor), turns[1:]


def bfcl_score(case, turns):
    """Replay canonical calls, never evaluate model-generated Python expressions."""
    import mpmath
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as upstream
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import state_checker, response_checker
    env = BfclEnv(case)
    responses = []
    run = "turnahead_" + uuid.uuid4().hex
    try:
        for i, expected in enumerate(case["gold"]):
            calls = [t for t in turns if t["user_turn"] == i and t["baseline_has_tool_call"]]
            if expected and not calls:
                return {"accuracy": 0}
            for call in calls:
                value = env.invoke(call["baseline_tool_name"], call["baseline_tool_args"])
                if hashlib.sha256(value.encode()).hexdigest() != call["tool_result_sha256"]:
                    raise ValueError("BFCL canonical tool replay disagrees with measured observation")
                responses.append(value)
            # Only the trusted fixed reference trajectory enters upstream's Python interpreter.
            with localcontext(), mpmath.workdps(15):
                results, instances = upstream.execute_multi_turn_func_call(
                    expected, case["initial_config"], case["involved_classes"],
                    run, case["id"], is_evaL_run=True)
            if expected and not (state_checker(env.instances, instances)["valid"]
                                 and response_checker(responses, results, i)["valid"]):
                return {"accuracy": 0}
        return {"accuracy": 1}
    finally:
        for key in list(vars(upstream)):
            if key.startswith(run + "_eval_"):
                delattr(upstream, key)


def score(workload, case, record):
    if workload == "bfcl":
        if record["errors"] or record["turn_limit_reached"]:
            return {"accuracy": 0}
        return bfcl_score(case, record["turns"])
    import hotpot_evaluate_v1 as official
    pred = {}
    if not record["errors"] and not record["turn_limit_reached"]:
        visible = record["turns"][-1]["final_answer"].split("</think>")[-1].strip()
        try:
            obj = json.loads(visible)
            if isinstance(obj, dict):
                pred = obj
        except ValueError:
            pass
    facts = pred.get("supporting_facts")
    if not isinstance(facts, list) or not all(isinstance(f, list) and len(f)==2 and
            isinstance(f[0], str) and type(f[1]) is int for f in facts):
        facts = []
    labels = case["supporting_facts"]
    counts = Counter()
    answer = pred.get("answer")
    em, p, r = official.update_answer(counts, answer if isinstance(answer, str) else "", case["answer"])
    sem, sp, sr = official.update_sp(counts, facts, zip(labels["title"], labels["sent_id"]))
    jp, jr = p*sp, r*sr
    return {"answer_em": float(em), "answer_f1": counts["f1"], "support_em": sem,
            "support_f1": counts["sp_f1"], "joint_em": float(em*sem),
            "joint_f1": (2*jp*jr/(jp+jr) if jp+jr else 0.)}


def verify_server(status, manifest, phase, root):
    config = status["server_config"]
    profile = manifest["serving_profile"]
    startup = config["startup_serving"]
    expected = profile["token_speculation"][{"origin": "Origin", "methods": "spork", "nospec": "nospec"}[phase]]
    workers = status["workers"]
    if (config["project_root"] != str(root) or config["vllm_version"] != manifest["vllm_version"]
            or config.get("experiment_profile") != "external_qwen32"
            or startup.get("speculative_config", "missing") != expected
            or startup["model"] != manifest["model"]
            or any(startup[k] != profile[k] for k in profile if k != "token_speculation")
            or not config["batch_invariant_requested"] or len(workers) != 2
            or any(w["effective_speculation"] != expected or w["has_drafter"] != (expected is not None)
                   for w in workers)):
        raise RuntimeError(f"Wrong Qwen3-32B server for phase {phase}: {status}")
    for name in ("launch_vllm_spork_http.py", "spork_core/vllm029_d3.py"):
        if config["startup_source_sha256"][name] != manifest["code_sha256"][name]:
            raise RuntimeError(f"Server source mismatch: {name}")


async def run_case(session, client, adapter, messages, executor, make_cfg, arm,
                   later_messages, max_turns, checkpoint, trace):
    from spork_core.successor_task import run_successor_task
    trace.update(errors=[], pairs=[], adopted=0, observed_wasted_child_tokens=0, turn_limit_reached=False)
    for user_turn, new in enumerate([[], *later_messages]):
        messages.extend(copy.deepcopy(new))
        segment = {}

        def save(entry):
            checkpoint({**entry, "user_turn": user_turn})

        entries, _ = await run_successor_task(session, client, adapter, messages, executor,
            make_cfg, mode="raw" if arm == "raw" else "baseline", max_turns=max_turns,
            on_turn=save, trace=segment)
        trace["pairs"].extend({**pair, "user_turn": user_turn} for pair in segment["pairs"])
        trace["errors"].extend(segment["errors"])
        trace["adopted"] += segment["adopted"]
        trace["observed_wasted_child_tokens"] += segment["observed_wasted_child_tokens"]
        trace["turn_limit_reached"] = segment["turn_limit_reached"]
        if trace["errors"] or trace["turn_limit_reached"]:
            break
        # Tool turns already appended their own history. Carry only the visible
        # assistant reply across user turns; expose the next request on the next iteration.
        reply = entries[-1]["final_answer"].split("</think>")[-1].strip()
        messages.append({"role": "assistant", "content": reply})
