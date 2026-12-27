"""Agent tools: each is a function plus an Anthropic-style schema."""

import ast
import builtins as _builtins
import math
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import config
import vector_store

MAX_READ_CHARS = 20_000
CALCULATION_TIMEOUT_SECONDS = 5
MAX_RESULT_REPR_CHARS = 4_000


MAX_SEARCH_CONTENT_CHARS = 800


def search_documents(query: str, n_results: int = 3) -> list[dict]:
    """Semantic search over the ingested documents.

    Content is capped to stay under Groq's free-tier token limit;
    use read_file for the full text.
    """
    collection = vector_store.get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)

    hits = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    for doc, meta, dist in zip(docs, metas, dists):
        content = doc
        truncated = False
        if len(content) > MAX_SEARCH_CONTENT_CHARS:
            content = content[:MAX_SEARCH_CONTENT_CHARS] + "... (truncated, use read_file for the complete content)"
            truncated = True
        hits.append(
            {
                "filename": meta.get("filename"),
                "title": meta.get("title"),
                "kind": meta.get("kind"),
                "path": meta.get("path"),
                "similarity": round(1 - dist, 4),
                "content": content,
                "truncated": truncated,
            }
        )
    return hits


SEARCH_DOCUMENTS_SCHEMA = {
    "name": "search_documents",
    "description": (
        "Semantic search over the ingested aerodynamics document "
        "collection (airfoil coordinate files and any other ingested "
        "data). Returns the most relevant chunks, each with its source "
        "filename, title, and a content preview (may be truncated - call "
        "read_file for the complete, exact content). Use this to find "
        "which file(s) are relevant to a question before reading them in "
        "full or computing over their data."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language search query.",
            },
            "n_results": {
                "type": "integer",
                "description": "Number of top matches to return (default 3).",
                "default": 3,
            },
        },
        "required": ["query"],
    },
}


def list_available_files() -> list[dict]:
    """List every file in the data folders."""
    files = []
    for data_dir in config.DATA_DIRS:
        data_dir = Path(data_dir)
        if not data_dir.exists():
            continue
        for path in sorted(data_dir.rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "filename": path.name,
                        "relative_path": str(path.relative_to(data_dir)),
                        "source_dir": str(data_dir),
                        "size_bytes": path.stat().st_size,
                        "extension": path.suffix.lower(),
                    }
                )
    return files


LIST_AVAILABLE_FILES_SCHEMA = {
    "name": "list_available_files",
    "description": (
        "List every file currently available in the ingested data "
        "folders, with filename, size, and extension. Use this to see "
        "what data exists before searching or reading, or when the "
        "user asks what documents/data are available."
    ),
    "input_schema": {"type": "object", "properties": {}},
}


def _resolve_data_file(filename: str) -> Path | None:
    """Find a data file by name or relative path, only inside DATA_DIRS."""
    for data_dir in config.DATA_DIRS:
        data_dir = Path(data_dir)
        if not data_dir.exists():
            continue
        for path in data_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.name == filename or str(path.relative_to(data_dir)) == filename:
                resolved = path.resolve()
                if str(resolved).startswith(str(data_dir.resolve())):
                    return resolved
    return None


def read_file(filename: str) -> dict:
    """Read one data file by name."""
    path = _resolve_data_file(filename)
    if path is None:
        return {
            "ok": False,
            "error": f"No file named '{filename}' found in configured data folders.",
        }

    text = path.read_text(encoding="utf-8", errors="replace")
    truncated = len(text) > MAX_READ_CHARS
    return {
        "ok": True,
        "filename": path.name,
        "content": text[:MAX_READ_CHARS],
        "truncated": truncated,
    }


READ_FILE_SCHEMA = {
    "name": "read_file",
    "description": (
        "Read the complete raw contents of one file from the data "
        "folders by filename (e.g. 'Clark Y airfoil.dat'). Use this "
        "when you need the full, exact data (e.g. every coordinate "
        "point) rather than the summary returned by search_documents."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "Filename (or relative path) as returned by list_available_files or search_documents.",
            }
        },
        "required": ["filename"],
    },
}


def _parse_airfoil_dat(text: str) -> tuple:
    """Parse a Lednicer .dat file into (upper, lower) point arrays.

    Exists so the model doesn't parse raw text itself, which caused shape
    mismatches and truncated tool-call JSON.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    header_idx = None
    n_upper = n_lower = None
    for i, line in enumerate(lines[:3]):
        parts = line.split()
        if len(parts) == 2:
            try:
                n_upper, n_lower = int(float(parts[0])), int(float(parts[1]))
                header_idx = i
                break
            except ValueError:
                continue
    if header_idx is None:
        raise ValueError(
            "Could not find a point-count header line (two numbers) in "
            "the first few lines of this file."
        )

    coords = []
    for line in lines[header_idx + 1:]:
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            coords.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue

    needed = n_upper + n_lower
    if len(coords) < needed:
        raise ValueError(
            f"Header says {n_upper} upper + {n_lower} lower = {needed} "
            f"points, but only found {len(coords)} parseable coordinate "
            "lines in the file."
        )

    return np.array(coords[:n_upper]), np.array(coords[n_upper:needed])


def get_airfoil(filename: str) -> tuple:
    """Return (upper, lower) (x, y) arrays for one airfoil file.

    The two can differ in length. Raises FileNotFoundError or ValueError.
    """
    path = _resolve_data_file(filename)
    if path is None:
        raise FileNotFoundError(
            f"No file named '{filename}' found in configured data folders."
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    return _parse_airfoil_dat(text)


_FORBIDDEN_NODE_MSG = (
    "Code rejected: import statements, match statements and dunder ('__x__') "
    "names are not allowed in the sandbox."
)

# The sandbox gets only these, not the numpy module. None of them touch files.
_NUMPY_NAMES = """
    array asarray arange linspace logspace zeros ones full zeros_like ones_like
    full_like eye concatenate stack vstack hstack column_stack meshgrid append
    interp diff gradient cumsum cumprod trapz trapezoid polyfit polyval roots
    sum prod mean median average std var min max amin amax ptp percentile
    quantile argmin argmax argsort sort unique where nonzero searchsorted
    clip abs absolute sign sqrt square power exp log log10 log2 sin cos tan
    arcsin arccos arctan arctan2 degrees radians deg2rad rad2deg hypot
    floor ceil round around maximum minimum isnan isinf isfinite isclose
    allclose any all count_nonzero dot cross outer reshape ravel transpose
    flip roll pi e inf nan float32 float64 int32 int64
""".split()
_LINALG_NAMES = ("norm", "solve", "lstsq", "inv", "det", "eig")
_SANDBOX_NUMPY = SimpleNamespace(
    linalg=SimpleNamespace(**{n: getattr(np.linalg, n) for n in _LINALG_NAMES}),
    # trapz and trapezoid depend on the numpy version.
    **{n: getattr(np, n) for n in _NUMPY_NAMES if hasattr(np, n)},
)

# Arrays have methods that write files or reach ctypes (tofile, dump, ctypes),
# and str.format can read dunders, so attributes are allowed by name only.
_METHOD_NAMES = """
    T shape size ndim dtype real imag flat astype tolist item copy flatten
    squeeze repeat take fill conj
    append extend insert pop remove index count reverse
    get items keys values update setdefault
    add union intersection difference
    split splitlines strip join replace startswith endswith lower upper
    args
""".split()
_ALLOWED_ATTRIBUTES = frozenset(
    _NUMPY_NAMES
    + _METHOD_NAMES
    + ["linalg", *_LINALG_NAMES]
    + [n for n in dir(math) if not n.startswith("_")]
)

# Small models often add these imports anyway. np and math are already
# available, so blank them rather than waste a tool call on a rejection.
_REDUNDANT_IMPORT_LINES = {
    "import numpy as np",
    "import numpy",
    "import math",
}


def _strip_redundant_imports(code: str) -> str:
    lines = code.split("\n")
    return "\n".join(
        "" if line.strip() in _REDUNDANT_IMPORT_LINES else line for line in lines
    )


def _validate_calculation_code(code: str) -> str | None:
    """Return an error if the code isn't allowed to run, else None."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return f"Syntax error: {e}"

    for node in ast.walk(tree):
        # match patterns read attributes without an ast.Attribute node.
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Match)):
            return _FORBIDDEN_NODE_MSG
        if isinstance(node, ast.Attribute) and node.attr not in _ALLOWED_ATTRIBUTES:
            return f"Code rejected: '.{node.attr}' is not available in the sandbox."
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return _FORBIDDEN_NODE_MSG
    return None


_SAFE_BUILTINS = {
    name: getattr(_builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
        "int", "isinstance", "len", "list", "map", "max", "min", "pow",
        "print", "range", "round", "set", "sorted", "str", "sum", "tuple",
        "zip",
    )
    # No getattr/setattr/hasattr: a string argument such as '__class__'
    # would get past the AST check.
}
_SAFE_BUILTINS.update({"True": True, "False": False, "None": None})
# Needed for try/except inside the sandbox.
_SAFE_BUILTINS.update(
    {
        name: getattr(_builtins, name)
        for name in (
            "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
            "AttributeError", "ZeroDivisionError", "ArithmeticError",
            "OverflowError", "RuntimeError", "StopIteration",
            "FileNotFoundError", "NotImplementedError", "AssertionError",
        )
    }
)


def _numpy_only_import(name, *args, **kwargs):
    # a.mean() and a.std() import numpy internals using the caller's builtins.
    # Sandboxed code can't call this: import and dunder names are rejected.
    if name.split(".")[0] != "numpy":
        raise ImportError(f"import of '{name}' is not allowed")
    return __import__(name, *args, **kwargs)


_SAFE_BUILTINS["__import__"] = _numpy_only_import


def _sandbox_worker(code: str, conn):
    """Run sandboxed code in a child process.

    Module-level so it can be pickled on Windows. get_airfoil is exposed on
    purpose: it only reads files inside DATA_DIRS, like read_file.
    """
    import contextlib
    import io

    namespace = {
        "__builtins__": _SAFE_BUILTINS,
        "np": _SANDBOX_NUMPY,
        "numpy": _SANDBOX_NUMPY,
        "math": math,
        "get_airfoil": get_airfoil,
    }
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, namespace)
        result_repr = None
        if "result" in namespace:
            try:
                result_repr = repr(namespace["result"])
                if len(result_repr) > MAX_RESULT_REPR_CHARS:
                    result_repr = result_repr[:MAX_RESULT_REPR_CHARS] + "... (truncated)"
            except Exception:
                result_repr = "<unrepresentable result>"
        conn.send(
            {"ok": True, "stdout": stdout_buf.getvalue(), "result": result_repr}
        )
    except Exception as e:
        conn.send(
            {
                "ok": False,
                "stdout": stdout_buf.getvalue(),
                "error": f"{type(e).__name__}: {e}",
            }
        )
    finally:
        conn.close()


def run_calculation(code: str) -> dict:
    """Run Python in a subprocess with restricted builtins and a time limit."""
    code = _strip_redundant_imports(code)
    error = _validate_calculation_code(code)
    if error:
        return {"ok": False, "error": error}

    parent_conn, child_conn = multiprocessing.Pipe()
    proc = multiprocessing.Process(target=_sandbox_worker, args=(code, child_conn))
    proc.start()
    proc.join(timeout=CALCULATION_TIMEOUT_SECONDS)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {
            "ok": False,
            "error": f"Execution timed out ({CALCULATION_TIMEOUT_SECONDS}s limit).",
        }

    if parent_conn.poll():
        return parent_conn.recv()
    return {"ok": False, "error": "No output received from sandboxed execution."}


RUN_CALCULATION_SCHEMA = {
    "name": "run_calculation",
    "description": (
        "Run Python code in a sandbox for numeric analysis (e.g. "
        "comparing thickness/camber across airfoils, interpolation, "
        "unit conversion, statistics over tabular data). `math` is "
        "pre-loaded, and `np` holds a LIMITED set of NumPy functions: "
        "array creation, interp, polyfit, trapz/trapezoid, statistics, "
        "sorting, trig and other elementwise math, and np.linalg (norm, "
        "solve, lstsq, inv, det, eig). There is no np.random and no file "
        "loading or saving. Only common array, list, dict and string "
        "methods work; use f-strings, not .format(). For any airfoil .dat file, "
        "call `upper, lower = get_airfoil(filename)` to get its "
        "coordinates already split into (x, y) numpy arrays - do NOT "
        "paste raw file text into this code, get_airfoil already has "
        "it. Standard try/except works (Exception, ValueError, "
        "FileNotFoundError, etc. are all available). The two surfaces "
        "are frequently different lengths; use "
        "np.interp to line them up before comparing/subtracting them "
        "(never assume upper and lower have the same number of points). "
        "No imports, file access (other than get_airfoil) or network "
        "access. Assign your final answer to a "
        "variable named `result`; print() output is also captured. "
        "5-second execution limit."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute. Set a `result` variable with the final answer.",
            }
        },
        "required": ["code"],
    },
}


_surrogate_predict = None


def _load_surrogate():
    """Import predict() on first use.

    A top-level import would load PyTorch in every run_calculation child
    process and eat into its 5s limit.
    """
    global _surrogate_predict
    if _surrogate_predict is None:
        import sys

        surrogate_dir = str(Path(config.SURROGATE_DIR).resolve())
        if surrogate_dir not in sys.path:
            sys.path.insert(0, surrogate_dir)
        from predict import predict  # neural-wind-tunnel/predict.py

        _surrogate_predict = predict
    return _surrogate_predict


def _as_fraction(name: str, value: float, notes: list) -> float:
    """Treat values above 1 as percentages (small models pass 2 for 0.02)."""
    value = float(value)
    if value > 1:
        notes.append(f"interpreted {name}={value:g} as {value:g}% ({value / 100:g})")
        value /= 100
    return value


def run_surrogate_model(
    alphas,
    naca: str | None = None,
    m: float | None = None,
    p: float | None = None,
    t: float | None = None,
) -> dict:
    """Predict CL/CD for a NACA 4-digit shape with the surrogate model."""
    notes = []

    if naca:
        digits = str(naca).upper().replace("NACA", "").strip()
        if len(digits) != 4 or not digits.isdigit():
            return {
                "ok": False,
                "error": f"'{naca}' is not a NACA 4-digit code (expected e.g. '2412').",
            }
        m = int(digits[0]) / 100
        p = int(digits[1]) / 10
        t = int(digits[2:]) / 100
    elif None in (m, p, t):
        return {
            "ok": False,
            "error": "Provide either `naca` (e.g. '2412') or all three of m, p, t.",
        }
    else:
        m = _as_fraction("m", m, notes)
        p = _as_fraction("p", p, notes)
        t = _as_fraction("t", t, notes)

    if m == 0:
        # p means nothing when symmetric; keep it in range to avoid a false warning.
        p = 0.4

    if not isinstance(alphas, list):
        alphas = [alphas]

    try:
        predict = _load_surrogate()
    except Exception as e:
        return {
            "ok": False,
            "error": (
                f"Could not load the surrogate model from {config.SURROGATE_DIR}: "
                f"{type(e).__name__}: {e}"
            ),
        }

    predictions, warnings = [], set()
    for a in alphas:
        r = predict(m=m, p=p, t=t, alpha=float(a))
        warnings.update(r["warnings"])
        predictions.append(
            {
                "alpha_deg": float(a),
                "cl": r["cl"],
                "cd": r["cd"],
                "l_over_d": round(r["cl"] / r["cd"], 1) if r["cd"] > 0 else None,
            }
        )

    return {
        "ok": True,
        "shape": {"m": round(m, 4), "p": round(p, 4), "t": round(t, 4)},
        "reynolds_number": 200_000,
        "predictions": predictions,
        "warnings": sorted(warnings),
        "notes": notes,
        "source": (
            "Neural-network surrogate trained on XFoil data (Re=200,000). "
            "Mean absolute error vs XFoil on 60 unseen shapes: CL 0.019, CD 0.0015. "
            "This is a prediction, not a measurement or a stored result."
        ),
    }


RUN_SURROGATE_MODEL_SCHEMA = {
    "name": "run_surrogate_model",
    "description": (
        "Get a LIVE prediction of lift coefficient (CL), drag coefficient "
        "(CD) and lift-to-drag ratio for a NACA 4-digit airfoil shape at "
        "one or more angles of attack, from the trained neural wind tunnel "
        "(a neural network trained on XFoil results). Use this for 'what "
        "if' questions about a shape's aerodynamic performance, including "
        "shapes nobody has tested - there is no file to look up for those. "
        "Do NOT use it to answer questions about the airfoil .dat files in "
        "the knowledge base (e.g. Clark Y): those aren't NACA 4-digit "
        "shapes; use search_documents/read_file for them. Describe the "
        "shape EITHER with `naca` (e.g. '2412') OR with m, p, t as "
        "fractions of chord (m = max camber 0-0.06, p = camber location "
        "0.2-0.6, t = thickness 0.06-0.18). Pass every angle you need in "
        "one call via `alphas` (valid range -6 to 14 degrees). If the "
        "result has warnings, the shape/angle is outside what the model "
        "was trained on - tell the user the number is unreliable."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "alphas": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Angles of attack in degrees, e.g. [0, 4, 8].",
            },
            "naca": {
                "type": "string",
                "description": "NACA 4-digit code, e.g. '2412'. Use this OR m/p/t.",
            },
            "m": {"type": "number", "description": "Max camber as a fraction of chord, e.g. 0.02."},
            "p": {"type": "number", "description": "Location of max camber as a fraction of chord, e.g. 0.4."},
            "t": {"type": "number", "description": "Max thickness as a fraction of chord, e.g. 0.12."},
        },
        "required": ["alphas"],
    },
}


def run_tunnel_test(
    naca: str | None = None,
    m: float | None = None,
    p: float | None = None,
    t: float | None = None,
    alpha: float = 0.0,
    fan_speed: int = 180,
    mist_seconds: int = 8,
    port: str = "COM3",
    notes: str = "",
) -> dict:
    """Run one mist test on the physical tunnel and log it."""
    try:
        import tunnel_serial
    except ImportError:
        return {
            "ok": False,
            "error": (
                "tunnel_serial.py not found on sys.path. "
                "Make sure it lives in the aero-agent directory."
            ),
        }
    return tunnel_serial.run_tunnel_test(
        naca=naca, m=m, p=p, t=t,
        alpha=alpha, fan_speed=fan_speed, mist_seconds=mist_seconds,
        port=port, notes=notes,
    )


RUN_TUNNEL_TEST_SCHEMA = {
    "name": "run_tunnel_test",
    "description": (
        "Run a PHYSICAL mist test in the benchtop wind tunnel. "
        "Connects to the ESP32 over USB (port COM3 by default), sets the "
        "fan speed, starts the mist for the specified number of seconds, "
        "then stops and saves a run record to logs/tunnel_runs.jsonl. "
        "Use this when the user wants to actually run the tunnel — not just "
        "get a surrogate prediction. Provide either `naca` (e.g. '2412') or "
        "all three of m, p, t (as fractions of chord). `alpha` is the "
        "angle of attack in degrees (metadata only — set physically on the "
        "model sting before calling this). Returns the saved run record "
        "including the run_id, shape, alpha, fan_speed, and ESP32 status "
        "before/after. If the ESP32 is not connected the call fails with a "
        "clear error message."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "naca":         {"type": "string",  "description": "NACA 4-digit code, e.g. '2412'."},
            "m":            {"type": "number",  "description": "Max camber as fraction of chord."},
            "p":            {"type": "number",  "description": "Camber location as fraction of chord."},
            "t":            {"type": "number",  "description": "Max thickness as fraction of chord."},
            "alpha":        {"type": "number",  "description": "Angle of attack in degrees (default 0)."},
            "fan_speed":    {"type": "integer", "description": "Fan PWM 0-255 (default 180)."},
            "mist_seconds": {"type": "integer", "description": "Mist duration in seconds (default 8, max 120)."},
            "port":         {"type": "string",  "description": "COM port, e.g. 'COM3' (default COM3)."},
            "notes":        {"type": "string",  "description": "Free-text note stored with the run."},
        },
        "required": [],
    },
}


def read_tunnel_runs(n: int = 20) -> dict:
    """Return the last n tunnel runs."""
    try:
        import tunnel_serial
    except ImportError:
        return {
            "ok": False,
            "error": "tunnel_serial.py not found on sys.path.",
        }
    runs = tunnel_serial.read_tunnel_runs(n)
    return {"ok": True, "count": len(runs), "runs": runs}


READ_TUNNEL_RUNS_SCHEMA = {
    "name": "read_tunnel_runs",
    "description": (
        "Read the most recent wind-tunnel test runs from "
        "logs/tunnel_runs.jsonl (newest first). Each record includes the "
        "run_id, timestamp, airfoil shape (naca / m / p / t), angle of "
        "attack, fan speed, mist duration, and the raw ESP32 status before "
        "and after. Use this to review past experiments or pick a run_id "
        "for compare_prediction_vs_measured."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "n": {
                "type": "integer",
                "description": "How many recent runs to return (default 20).",
                "default": 20,
            }
        },
        "required": [],
    },
}


def compare_prediction_vs_measured(run_id: str | None = None) -> dict:
    """Show the surrogate prediction next to a tunnel run (default: latest)."""
    try:
        import tunnel_serial
    except ImportError:
        return {
            "ok": False,
            "error": "tunnel_serial.py not found on sys.path.",
        }

    runs = tunnel_serial.read_tunnel_runs(50)
    if not runs:
        return {"ok": False, "error": "No tunnel runs found in logs/tunnel_runs.jsonl."}

    if run_id:
        matches = [r for r in runs if r.get("run_id") == run_id]
        if not matches:
            return {"ok": False, "error": f"No run with run_id='{run_id}' found."}
        run = matches[0]
    else:
        run = runs[0]  # most recent (list is newest-first)

    shape = run.get("shape", {})
    alpha = run.get("alpha_deg", 0.0)
    naca  = shape.get("naca")
    mv    = shape.get("m")
    pv    = shape.get("p")
    tv    = shape.get("t")

    pred = run_surrogate_model(
        alphas=[alpha],
        naca=naca if naca else None,
        m=mv if not naca else None,
        p=pv if not naca else None,
        t=tv if not naca else None,
    )

    return {
        "ok": True,
        "run_id":    run["run_id"],
        "timestamp": run.get("timestamp"),
        "shape":     shape,
        "alpha_deg": alpha,
        "tunnel_run": {
            "fan_speed":    run.get("fan_speed"),
            "mist_seconds": run.get("mist_seconds"),
            "notes":        run.get("notes", ""),
            "status_after": run.get("status_after"),
        },
        "surrogate_prediction": pred,
        "note": (
            "The tunnel currently measures mist flow-visualisation only — "
            "no force balance is installed yet. CL/CD comparison will be "
            "available once a load cell or pitot tube is added. "
            "The surrogate prediction is shown here for future reference."
        ),
    }


COMPARE_PREDICTION_VS_MEASURED_SCHEMA = {
    "name": "compare_prediction_vs_measured",
    "description": (
        "Compare the neural-net surrogate's CL/CD prediction against the "
        "logged data from a real tunnel run. Pass a `run_id` (from "
        "read_tunnel_runs) to compare a specific run, or omit it to use "
        "the most recent run. Returns the run metadata, the surrogate's "
        "prediction for the same shape and angle of attack, and a note "
        "about what the tunnel currently measures. Use this to show the "
        "user how the model's prediction relates to an actual tunnel "
        "experiment."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "description": "run_id from read_tunnel_runs (e.g. 'run_20261027T143200Z'). Omit for most recent.",
            }
        },
        "required": [],
    },
}


TOOL_SCHEMAS = [
    SEARCH_DOCUMENTS_SCHEMA,
    LIST_AVAILABLE_FILES_SCHEMA,
    READ_FILE_SCHEMA,
    RUN_CALCULATION_SCHEMA,
    RUN_SURROGATE_MODEL_SCHEMA,
    RUN_TUNNEL_TEST_SCHEMA,
    READ_TUNNEL_RUNS_SCHEMA,
    COMPARE_PREDICTION_VS_MEASURED_SCHEMA,
]
TOOL_FUNCTIONS = {
    "search_documents": search_documents,
    "list_available_files": list_available_files,
    "read_file": read_file,
    "run_calculation": run_calculation,
    "run_surrogate_model": run_surrogate_model,
    "run_tunnel_test": run_tunnel_test,
    "read_tunnel_runs": read_tunnel_runs,
    "compare_prediction_vs_measured": compare_prediction_vs_measured,
}


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "thick airfoil"
    print(f"Query: {query!r}\n")
    for hit in search_documents(query):
        print(f"[{hit['similarity']:.4f}] {hit['title']}  ({hit['filename']})")
        print(hit["content"][:200].replace("\n", " ") + "...")
        print()
