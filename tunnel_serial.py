"""tunnel_serial.py — ESP32 ↔ Python serial interface for the wind tunnel.

The ESP32 (running mist_controller.ino) speaks plain-text commands over USB
at 115200 baud.  This module lets agent tools and manual scripts:

    * send commands  (on / off / fan <n> / status)
    * read the live status line the firmware emits
    * run a complete timed test and save the result to logs/tunnel_runs.jsonl

Quick manual test (from the aero-agent directory):
    python tunnel_serial.py --port COM3 status
    python tunnel_serial.py --port COM3 on
    python tunnel_serial.py --port COM3 run --alpha 4 --naca 2412 --seconds 10

Design note
-----------
ESP32 dev boards reset every time the serial port is opened (the DTR line
pulls EN low through a capacitor).  Opening/closing for each command would
reset the board between every call, losing any state set by the previous
command.  TunnelSession keeps the port open for the life of the object so
the board resets only once (on __enter__) and all subsequent commands run
without a reset.  The module-level send_command / get_status / run_tunnel_test
helpers open their own TunnelSession internally so they still work as
one-liners, each paying exactly one reset per call.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import serial  # pip install pyserial

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_PORT    = "COM3"
DEFAULT_BAUD    = 115200
DEFAULT_TIMEOUT = 2.0          # seconds to wait for a single readline
BOOT_TIMEOUT    = 4.0          # seconds to wait for "ready" after reset
RUNS_LOG        = Path(__file__).parent / "logs" / "tunnel_runs.jsonl"


# ── TunnelSession: persistent connection ─────────────────────────────────────

class TunnelSession:
    """Open the ESP32 serial port once and send multiple commands without
    triggering extra resets.

    Usage::

        with TunnelSession("COM3") as ts:
            ts.send("fan 200")
            ts.send("on")
            time.sleep(10)
            ts.send("off")
            print(ts.status())

    Or as a one-shot convenience via the module-level helpers.
    """

    def __init__(self, port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD):
        self.port = port
        self.baud = baud
        self._ser: serial.Serial | None = None

    def __enter__(self) -> "TunnelSession":
        self._ser = serial.Serial(self.port, self.baud, timeout=DEFAULT_TIMEOUT)
        # Drain the boot log that the reset-on-connect triggers.
        # Wait up to BOOT_TIMEOUT for "Mist controller ready".
        boot_deadline = time.monotonic() + BOOT_TIMEOUT
        while time.monotonic() < boot_deadline:
            raw = self._ser.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if "ready" in line.lower():
                break
        self._ser.reset_input_buffer()
        return self

    def __exit__(self, *_):
        if self._ser and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def send(self, cmd: str) -> list[str]:
        """Send one command; collect response lines until the port goes quiet.

        No reset happens here — the board already booted in __enter__.
        """
        if self._ser is None or not self._ser.is_open:
            raise RuntimeError("TunnelSession is not open — use as a context manager.")
        self._ser.write((cmd.strip() + "\n").encode())
        self._ser.flush()

        lines: list[str] = []
        deadline = time.monotonic() + DEFAULT_TIMEOUT
        while time.monotonic() < deadline:
            raw = self._ser.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                lines.append(line)
                deadline = time.monotonic() + DEFAULT_TIMEOUT
        return lines

    def status(self) -> dict:
        """Ask the firmware for its state and return a parsed dict."""
        return _parse_status(self.send("status"))


# ── low-level helpers (one-shot, pay one reset each) ─────────────────────────

def send_command(cmd: str, port: str = DEFAULT_PORT) -> list[str]:
    """Open the port, boot-drain, send one command, close.  Returns response lines.

    Each call resets the ESP32 once (unavoidable on dev boards).  Use
    TunnelSession directly when you need to send several commands in a row.
    """
    with TunnelSession(port) as ts:
        return ts.send(cmd)


def _parse_status(lines: list[str]) -> dict:
    raw = " | ".join(lines)
    result: dict = {"mist": None, "fan_speed": None, "seconds_on": None, "raw": raw}
    for line in lines:
        m = re.search(r"mist=(\w+)", line)
        if m:
            result["mist"] = m.group(1)
        m = re.search(r"fan_speed=(\d+)", line)
        if m:
            result["fan_speed"] = int(m.group(1))
        m = re.search(r"seconds_on=(\d+)", line)
        if m:
            result["seconds_on"] = int(m.group(1))
    return result


def get_status(port: str = DEFAULT_PORT) -> dict:
    """One-shot status check (resets the board once).

    Returns a dict like::

        {"mist": "off", "fan_speed": 140, "seconds_on": None, "raw": "..."}
    """
    return _parse_status(send_command("status", port))


# ── high-level test runner ────────────────────────────────────────────────────

def run_tunnel_test(
    *,
    naca: str | None = None,
    m: float | None = None,
    p: float | None = None,
    t: float | None = None,
    alpha: float = 0.0,
    fan_speed: int = 180,
    mist_seconds: int = 8,
    port: str = DEFAULT_PORT,
    notes: str = "",
) -> dict:
    """Run one timed mist test and record the result.

    Opens the serial port ONCE for the entire test sequence (status check,
    fan set, on, wait, off, status check) so the board never resets mid-run.

    Parameters
    ----------
    naca        NACA 4-digit code, e.g. '2412'.  Use this OR m/p/t.
    m, p, t     Airfoil shape parameters (fractions of chord).
    alpha       Angle of attack in degrees (metadata only).
    fan_speed   PWM duty cycle 0-255 sent to the ESP32 before the test.
    mist_seconds  How long to run the mist (firmware safety timeout is 120 s).
    port        Serial port the ESP32 is on.
    notes       Free-text field stored in the run record.
    """
    # --- resolve shape --------------------------------------------------------
    shape_meta: dict = {}
    if naca:
        digits = str(naca).upper().replace("NACA", "").strip()
        if len(digits) != 4 or not digits.isdigit():
            return {"ok": False, "error": f"'{naca}' is not a NACA 4-digit code."}
        shape_meta = {
            "naca": digits,
            "m": int(digits[0]) / 100,
            "p": int(digits[1]) / 10,
            "t": int(digits[2:]) / 100,
        }
    elif all(v is not None for v in (m, p, t)):
        shape_meta = {"m": float(m), "p": float(p), "t": float(t)}
    else:
        return {
            "ok": False,
            "error": "Provide either `naca` (e.g. '2412') or all three of m, p, t.",
        }

    # --- run everything inside one open session (one reset) -------------------
    try:
        with TunnelSession(port) as ts:
            status_before = ts.status()

            if status_before["mist"] == "on":
                return {
                    "ok": False,
                    "error": "Mist is already ON. Stop it before starting a new run.",
                }

            ts.send(f"fan {fan_speed}")
            time.sleep(0.3)

            print(f"[tunnel] starting mist for {mist_seconds}s …")
            ts.send("on")
            time.sleep(mist_seconds)
            off_lines = ts.send("off")
            time.sleep(0.5)

            status_after = ts.status()

    except serial.SerialException as e:
        return {"ok": False, "error": f"Cannot open {port}: {e}. Is the ESP32 connected?"}

    # --- record ---------------------------------------------------------------
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    record = {
        "run_id":        run_id,
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "shape":         shape_meta,
        "alpha_deg":     float(alpha),
        "fan_speed":     fan_speed,
        "mist_seconds":  mist_seconds,
        "status_before": status_before,
        "status_after":  status_after,
        "off_response":  off_lines,
        "notes":         notes,
        "port":          port,
        "ok":            True,
    }

    RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    print(f"[tunnel] run complete → {run_id}  (saved to {RUNS_LOG})")
    return record


# ── log reader ────────────────────────────────────────────────────────────────

def read_tunnel_runs(n: int = 20) -> list[dict]:
    """Return the last ``n`` records from logs/tunnel_runs.jsonl (newest first)."""
    if not RUNS_LOG.exists():
        return []
    lines = RUNS_LOG.read_text(encoding="utf-8").splitlines()
    records = []
    for line in lines:
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return list(reversed(records))[:n]


# ── CLI entry point ───────────────────────────────────────────────────────────

def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Wind-tunnel ESP32 serial tool")
    parser.add_argument("--port", default=DEFAULT_PORT)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("on")
    sub.add_parser("off")

    fan_p = sub.add_parser("fan")
    fan_p.add_argument("speed", type=int)

    run_p = sub.add_parser("run")
    run_p.add_argument("--naca",    default=None)
    run_p.add_argument("--alpha",   type=float, default=0.0)
    run_p.add_argument("--fan",     type=int,   default=180)
    run_p.add_argument("--seconds", type=int,   default=8)
    run_p.add_argument("--notes",   default="")

    sub.add_parser("runs")

    args = parser.parse_args()

    if args.cmd == "status":
        print(get_status(args.port))
    elif args.cmd == "on":
        print(send_command("on", args.port))
    elif args.cmd == "off":
        print(send_command("off", args.port))
    elif args.cmd == "fan":
        print(send_command(f"fan {args.speed}", args.port))
    elif args.cmd == "run":
        result = run_tunnel_test(
            naca=args.naca, alpha=args.alpha,
            fan_speed=args.fan, mist_seconds=args.seconds,
            notes=args.notes, port=args.port,
        )
        print(json.dumps(result, indent=2))
    elif args.cmd == "runs":
        for r in read_tunnel_runs():
            shp = r.get("shape", {})
            a   = r.get("alpha_deg", "?")
            print(f"  {r['run_id']}  shape={shp}  α={a}°")


if __name__ == "__main__":
    _cli()
