"""Agent loop: sends the conversation + tool definitions to Groq (an
OpenAI-compatible chat-completions API), executes any tool calls it
requests, feeds results back, and repeats until the model gives a final
text answer or the per-question tool-call budget is exhausted.
"""

import inspect
import json
import time

from openai import OpenAI

import config
import tools

SYSTEM_PROMPT = f"""You are an aerodynamics research assistant with access to a local \
knowledge base of airfoil coordinate data, a trained neural wind tunnel that predicts \
airfoil performance, and a physical benchtop wind tunnel connected over USB. \
You have eight tools:

Knowledge-base tools:
- list_available_files: see what data/files currently exist.
- search_documents: semantic search over the ingested document collection.
- read_file: read one file's complete raw content by filename.
- run_calculation: sandboxed Python (numpy as `np`, math as `math`) for \
numeric analysis. Inside it, call `upper, lower = get_airfoil(filename)` to \
get an airfoil's coordinates already split into (x, y) arrays — never paste \
a file's raw coordinate text into this code, and never assume the two surfaces \
have the same number of points (interpolate with np.interp before comparing).

Neural surrogate tool:
- run_surrogate_model: live lift/drag predictions for a NACA 4-digit shape \
(given as a code like '2412' or as m/p/t fractions) at one or more angles of \
attack, from a neural network trained on XFoil.

Physical tunnel tools:
- run_tunnel_test: run a real mist test in the benchtop wind tunnel (ESP32 on \
COM3). Set the fan speed, start mist, wait, stop, and save a run record to \
logs/tunnel_runs.jsonl. Use when the user wants to ACTUALLY RUN the tunnel.
- read_tunnel_runs: read recent tunnel run records from logs/tunnel_runs.jsonl.
- compare_prediction_vs_measured: compare the surrogate model's CL/CD \
prediction against a logged tunnel run (by run_id or most recent).

How to choose:
- Questions about data that already exists → search_documents / read_file / run_calculation.
- "What would CL/CD be for shape X?" → run_surrogate_model (prediction only, no file lookup).
- "Run the tunnel" / "test this airfoil" → run_tunnel_test.
- "What runs have we done?" / "show me past tests" → read_tunnel_runs.
- "Compare prediction vs real" / "how did the model do?" → compare_prediction_vs_measured.

Physical tunnel note: the tunnel currently measures mist flow-visualisation — \
no force balance (load cell / pitot tube) is installed yet, so CL/CD from tunnel \
runs is not yet available. The run_id and shape metadata are saved for when a \
sensor is added. compare_prediction_vs_measured will show the surrogate prediction \
alongside each run for future reference.

When you report a prediction, say it came from the surrogate model and pass on \
any warnings it returns. When you run a physical test, confirm the run_id saved.

Use tools in whatever order and combination the question requires — including none \
if you already know the answer. You have a hard budget of {config.MAX_TOOL_CALLS} \
tool calls per question. If you exhaust it before you're fully certain, answer \
with the best information you've gathered and say plainly what you weren't able to check.

Always state which file(s) or run(s) your answer draws from. If the data needed \
to answer isn't available, say so rather than guessing.
"""

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_client = None


def get_client():
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to a .env file or "
                "your environment before running the agent."
            )
        _client = OpenAI(api_key=config.GROQ_API_KEY, base_url=GROQ_BASE_URL)
    return _client


def _to_groq_tool_schema(schema: dict) -> dict:
    """Convert one of tools.py's Anthropic-style tool schemas
    (name/description/input_schema) into the OpenAI/Groq function-calling
    format (type/function.{name,description,parameters}). tools.py itself
    stays untouched - this is the only place the schema shape is adapted.
    """
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["input_schema"],
        },
    }


TOOL_SCHEMAS = [_to_groq_tool_schema(s) for s in tools.TOOL_SCHEMAS]


def _stringify(result, limit: int = 6000) -> str:
    text = json.dumps(result, default=str, indent=2)
    if len(text) > limit:
        text = text[:limit] + "\n... (truncated)"
    return text


def _log_step(step: int, name: str, tool_input: dict, result) -> None:
    input_preview = json.dumps(tool_input, default=str)
    if len(input_preview) > 150:
        input_preview = input_preview[:150] + "..."
    result_preview = _stringify(result, limit=300).replace("\n", " ")

    print(f"  [tool {step}/{config.MAX_TOOL_CALLS}] {name}({input_preview})")
    print(f"    -> {result_preview}")

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": time.time(),
        "step": step,
        "tool": name,
        "input": tool_input,
        "result": _stringify(result, limit=6000),
    }
    with open(config.TRACE_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _execute_tool(name: str, tool_input: dict):
    fn = tools.TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    # Some Groq models emit a spurious {"": ""} argument for zero-parameter
    # tools instead of {}. Drop any key the function doesn't actually
    # accept rather than letting it blow up as an unexpected kwarg.
    valid_params = set(inspect.signature(fn).parameters)
    tool_input = {k: v for k, v in tool_input.items() if k in valid_params}
    try:
        return fn(**tool_input)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def run_agent(user_message: str, history: list) -> tuple[str, list]:
    """Run one user turn through the agent loop.

    `history` is the prior list of OpenAI-style message dicts (without the
    new user message); empty on the first turn, in which case the system
    prompt is seeded in. Returns (final_answer_text, updated_history).
    """
    client = get_client()
    if history:
        messages = history + [{"role": "user", "content": user_message}]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    tool_calls_used = 0

    while True:
        remaining = config.MAX_TOOL_CALLS - tool_calls_used
        create_kwargs = dict(
            model=config.GROQ_MODEL,
            max_tokens=config.MAX_TOKENS,
            messages=messages,
        )
        if remaining > 0:
            create_kwargs["tools"] = TOOL_SCHEMAS
            create_kwargs["tool_choice"] = "auto"
        else:
            # Budget exhausted: still declare the tools, but explicitly
            # forbid using them via tool_choice="none". Omitting `tools`
            # entirely (as before) leaves room for a model to attempt a
            # tool call anyway without seeing a definition for it - Groq
            # then rejects that as a 400 ("tool_choice is none, but model
            # called a tool"), which used to crash the whole run with no
            # fallback answer. Being explicit here is more robust than
            # hoping a small model infers "no tools key" means "don't try."
            create_kwargs["tools"] = TOOL_SCHEMAS
            create_kwargs["tool_choice"] = "none"

        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as e:
            # Belt-and-suspenders: even with tool_choice="none" explicitly
            # set, a small/quirky model can still misbehave in ways that
            # make Groq reject the request. Never let that take down the
            # whole run with an unhandled traceback - fall back to
            # whatever's been gathered from tool calls so far.
            return (
                f"[Agent error after {tool_calls_used} tool call(s): "
                f"{type(e).__name__}: {e}] Unable to get a final answer "
                "from the model - see the tool call results above for "
                "what was gathered before this failure."
            ), messages
        message = response.choices[0].message

        assistant_msg = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        messages.append(assistant_msg)

        if not message.tool_calls:
            return (message.content or "").strip(), messages

        for tool_call in message.tool_calls:
            if tool_calls_used >= config.MAX_TOOL_CALLS:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": (
                            f"Tool call budget exhausted (max "
                            f"{config.MAX_TOOL_CALLS} per question). "
                            "Answer with the information gathered so far."
                        ),
                    }
                )
                continue

            tool_calls_used += 1
            try:
                tool_input = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError as e:
                tool_input = {}
                result = {"ok": False, "error": f"Invalid tool arguments JSON: {e}"}
            else:
                result = _execute_tool(tool_call.function.name, tool_input)

            _log_step(tool_calls_used, tool_call.function.name, tool_input, result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": _stringify(result),
                }
            )
