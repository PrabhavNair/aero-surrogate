# Benchmark the agent on questions with known answers.
#
# Every answer key is computed here from the same code the agent's tools use
# (the surrogate model, the .dat files), so the check is "did the agent pick
# the right tool and report the right number", not "does it agree with me".
#
# Scores per question:
#   tool  - did it call a tool from the expected set (or no tool, when none is needed)
#   answer - does the final answer contain the right value / name (where checkable)
#
# usage (from the repo root, with GROQ_API_KEY in .env and ingest.py already run):
#   python benchmark.py              # agent with tools
#   python benchmark.py --no-tools   # same model, no tools, numeric questions only

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np

import agent
import config
import tools

ROOT = Path(__file__).resolve().parent
PAUSE_S = 3            # between questions, to stay under Groq's free-tier limits
RATE_LIMIT_WAIT_S = 60
MAX_RETRIES = 4

KB_TOOLS = {"search_documents", "list_available_files", "read_file"}

NO_TOOLS_PROMPT = (
    "You are an aerodynamics assistant. You have no tools and no files. "
    "Answer each question directly with your best numeric estimate."
)


# ---- answer keys, from the same functions the tools call ----

def surrogate(alphas, **shape):
    r = tools.run_surrogate_model(alphas=alphas, **shape)
    if not r.get("ok"):
        raise RuntimeError(r)
    return r["predictions"]


def airfoil_stats(filename):
    """Max thickness and max camber, % of chord."""
    upper, lower = (np.asarray(a, dtype=float) for a in tools.get_airfoil(filename))
    upper, lower = upper[np.argsort(upper[:, 0])], lower[np.argsort(lower[:, 0])]
    x0 = max(upper[0, 0], lower[0, 0])
    x1 = min(upper[-1, 0], lower[-1, 0])
    x = np.linspace(x0, x1, 500)
    yu = np.interp(x, upper[:, 0], upper[:, 1])
    yl = np.interp(x, lower[:, 0], lower[:, 1])
    chord = x1 - x0
    return 100 * (yu - yl).max() / chord, 100 * ((yu + yl) / 2).max() / chord


# ---- checks ----

NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")


DASHES = str.maketrans({"\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-"})


def numbers(text):
    # models often write minus signs as unicode dashes (e.g. "\u2011 0.188")
    return [float(n) for n in NUM.findall(text.translate(DASHES).replace(",", ""))]


def has_value(text, value, rel, abs_):
    tol = max(abs_, rel * abs(value))
    return any(abs(n - value) <= tol for n in numbers(text))


def has_angle(text, a):
    return re.search(rf"(?<![\d.]){a:g}\s*(°|deg|degree)", text, re.I) is not None


def has_any(text, words):
    # whole words only, so "no" doesn't match "knowledge"
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I) for w in words)


def check_cl_cd(cl, cd):
    return lambda ans: has_value(ans, cl, 0.03, 0.01) and has_value(ans, cd, 0.05, 0.0005)


# ---- questions ----

def build_questions():
    qs = []

    def add(cat, q, expect, check=None, numeric=False):
        qs.append({"category": cat, "question": q, "expect": expect,
                   "check": check, "numeric": numeric})

    # surrogate predictions
    for code, a in [("2412", 4), ("0012", 0), ("4412", 6), ("2415", 8), ("0009", 2),
                    ("6409", 10), ("1408", -2), ("3318", 12)]:
        p = surrogate([a], naca=code)[0]
        add("surrogate", f"What lift and drag coefficients does the model predict for a "
            f"NACA {code} at {a} degrees angle of attack?",
            {"run_surrogate_model"}, check_cl_cd(p["cl"], p["cd"]), numeric=True)

    p = surrogate([6], m=0.03, p=0.4, t=0.15)[0]
    add("surrogate", "An airfoil has 3% max camber at 40% chord and is 15% thick. "
        "What CL and CD does the surrogate predict at 6 degrees?",
        {"run_surrogate_model"}, check_cl_cd(p["cl"], p["cd"]), numeric=True)

    for code in ("4412", "2412"):
        preds = surrogate([0, 2, 4, 6, 8, 10], naca=code)
        best = max(preds, key=lambda r: r["l_over_d"])["alpha_deg"]
        add("surrogate", f"For a NACA {code}, which angle of attack between 0 and 10 degrees "
            f"(in 2-degree steps) gives the highest lift-to-drag ratio?",
            {"run_surrogate_model"}, lambda ans, b=best: has_angle(ans, b), numeric=True)

    # geometry from the .dat files
    files = sorted(f["filename"] for f in tools.list_available_files()
                   if f["filename"].lower().endswith(".dat"))
    stats = {f: airfoil_stats(f) for f in files}
    # loaders.py stores each file's max thickness and camber in the knowledge
    # base, so retrieving them with search_documents is as valid as computing them
    GEOM_TOOLS = {"run_calculation", "search_documents"}
    for f in files:
        name = f.removesuffix(".dat")
        thick, camber = stats[f]
        add("geometry", f"What is the maximum thickness of the {name}, as a percent of chord?",
            GEOM_TOOLS, lambda ans, v=thick: has_value(ans, v, 0.0, 0.3), numeric=True)
        add("geometry", f"What is the maximum camber of the {name}, as a percent of chord?",
            GEOM_TOOLS, lambda ans, v=camber: has_value(ans, v, 0.0, 0.2), numeric=True)
    thickest = max(stats, key=lambda f: stats[f][0])
    generic = {"airfoil", "root", "general", "aviation", "rc", "sailplane", "naca"}
    words = [w for w in thickest.removesuffix(".dat").split() if w.lower() not in generic]
    add("geometry", "Which airfoil in the knowledge base is the thickest?",
        {"run_calculation"}, lambda ans, w=words: has_any(ans, w))

    # knowledge base lookups
    add("knowledge", "How many airfoil coordinate files are in the knowledge base?",
        KB_TOOLS, lambda ans, n=len(files): has_value(ans, n, 0, 0) or
        has_any(ans, [["zero", "one", "two", "three", "four", "five", "six"][n]] if n < 7 else []))
    add("knowledge", "Which airfoil in the data is designed for RC sailplanes?",
        KB_TOOLS, lambda ans: has_any(ans, ["Quabeck", "HQ"]))
    add("knowledge", "Which airfoil in the knowledge base is meant for general aviation?",
        KB_TOOLS, lambda ans: has_any(ans, ["Eppler", "E1214"]))
    add("knowledge", "Is there an airfoil from a World War II bomber in the data? Which one?",
        KB_TOOLS, lambda ans: has_any(ans, ["B-29", "B29"]))

    # tunnel records (no hardware needed: just reads the log)
    add("tunnel", "Show me the wind tunnel runs we've done so far.",
        {"read_tunnel_runs"})
    add("tunnel", "Has the physical tunnel measured CL or CD yet?",
        {"read_tunnel_runs", "compare_prediction_vs_measured", None},
        lambda ans: has_any(ans, ["no", "not yet", "isn't", "hasn't", "not available", "none"]))

    # general knowledge: no tool should be needed
    add("no-tool", "What does the lift coefficient CL measure, in one sentence?", {None})
    add("no-tool", "Why does drag usually rise sharply after stall?", {None})
    return qs


# ---- running ----

def tools_called(messages):
    called = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            called.append(tc["function"]["name"])
    return called


def rate_limited(text):
    t = text.lower()
    return "429" in t or "rate limit" in t or "rate_limit" in t


def ask_agent(question):
    for attempt in range(MAX_RETRIES):
        t0 = time.perf_counter()
        answer, messages = agent.run_agent(question, [])
        latency = time.perf_counter() - t0
        if not (answer.startswith("[Agent error") and rate_limited(answer)):
            return answer, tools_called(messages), latency
        print(f"  rate limited, waiting {RATE_LIMIT_WAIT_S}s (attempt {attempt + 1})")
        time.sleep(RATE_LIMIT_WAIT_S)
    return answer, tools_called(messages), latency


def ask_no_tools(question):
    client = agent.get_client()
    for attempt in range(MAX_RETRIES):
        try:
            t0 = time.perf_counter()
            r = client.chat.completions.create(
                model=config.GROQ_MODEL, max_tokens=config.MAX_TOKENS,
                messages=[{"role": "system", "content": NO_TOOLS_PROMPT},
                          {"role": "user", "content": question}])
            return (r.choices[0].message.content or "").strip(), [], time.perf_counter() - t0
        except Exception as e:
            if not rate_limited(str(e)):
                return f"[error: {e}]", [], 0.0
            print(f"  rate limited, waiting {RATE_LIMIT_WAIT_S}s (attempt {attempt + 1})")
            time.sleep(RATE_LIMIT_WAIT_S)
    return "[error: rate limited]", [], 0.0


def score_row(q, called, answer, no_tools):
    tool_ok = None
    if not no_tools:
        if q["expect"] == {None}:
            tool_ok = not called
        else:
            tool_ok = bool(set(called) & (q["expect"] - {None})) or (None in q["expect"] and not called)
    answer_ok = q["check"](answer) if q["check"] else None
    return tool_ok, answer_ok


def summarize(rows, mode):
    def rate(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return (sum(vals), len(vals))

    fmt = lambda x: f"{x[0]}/{x[1]}" if x[1] else "-"
    print(f"{'category':12s} {'tool choice':>14s} {'correct answer':>16s}")
    summary = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        sub = [r for r in rows if r["category"] == cat]
        t, a = rate("tool_ok", sub), rate("answer_ok", sub)
        summary[cat] = {"tool_ok": t, "answer_ok": a}
        print(f"{cat:12s} {fmt(t):>14s} {fmt(a):>16s}")
    t, a = rate("tool_ok", rows), rate("answer_ok", rows)
    lat = statistics.median(r["latency_s"] for r in rows)
    print(f"{'overall':12s} {fmt(t):>14s} {fmt(a):>16s}")
    print(f"\nmedian latency {lat:.1f}s")

    out = ROOT / f"benchmark_{mode}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "model": config.GROQ_MODEL, "summary": summary,
                   "tool_ok": t, "answer_ok": a, "median_latency_s": lat, "rows": rows},
                  f, indent=2)
    print(f"saved {out.name}")


def rescore(mode):
    """Re-apply the current checks to a saved run without asking the model again."""
    path = ROOT / f"benchmark_{mode}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    qs = {q["question"]: q for q in build_questions()}
    for r in rows:
        r["tool_ok"], r["answer_ok"] = score_row(qs[r["question"]], r["tools"], r["answer"],
                                                 mode == "no-tools")
    summarize(rows, mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tools", action="store_true",
                    help="same model without tools, numeric questions only")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score the saved results with the current checks, no API calls")
    args = ap.parse_args()
    mode = "no-tools" if args.no_tools else "agent"
    if args.rescore:
        rescore(mode)
        return

    qs = build_questions()
    if args.no_tools:
        qs = [q for q in qs if q["numeric"]]
    print(f"{len(qs)} questions, mode: {mode}, model: {config.GROQ_MODEL}\n")

    rows = []
    for i, q in enumerate(qs, 1):
        print(f"[{i}/{len(qs)}] {q['question']}")
        answer, called, latency = (ask_no_tools if args.no_tools else ask_agent)(q["question"])

        tool_ok, answer_ok = score_row(q, called, answer, args.no_tools)
        rows.append({"category": q["category"], "question": q["question"], "tools": called,
                     "tool_ok": tool_ok, "answer_ok": answer_ok,
                     "latency_s": round(latency, 2), "answer": answer})
        print(f"  tools={called} tool_ok={tool_ok} answer_ok={answer_ok} ({latency:.1f}s)\n")
        time.sleep(PAUSE_S)

    summarize(rows, mode)


if __name__ == "__main__":
    main()
