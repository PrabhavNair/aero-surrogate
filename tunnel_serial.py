"""Serial interface to the wind tunnel's ESP32 (fan_controller.ino).

Manual test:
    python tunnel_serial.py --port COM3 status
    python tunnel_serial.py --port COM3 run --alpha 4 --naca 2412 --seconds 10

ESP32 boards reset whenever the port is opened, losing state, so use one
TunnelSession to send several commands.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import serial  # pip install pyserial

DEFAULT_PORT    = "COM3"
DEFAULT_BAUD    = 115200
DEFAULT_TIMEOUT = 2.0          # seconds to wait for a single readline
BOOT_TIMEOUT    = 4.0          # seconds to wait for "ready" after reset
RUNS_LOG        = Path(__file__).parent / "logs" / "tunnel_runs.jsonl"


class TunnelSession:
    """Holds the port open so the board only resets once."""

    def __init__(self, port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD):
        self.port = port
        self.baud = baud
        self._ser: serial.Serial | None = None

    def __enter__(self) -> "TunnelSession":
        self._ser = serial.Serial(self.port, self.baud, timeout=DEFAULT_TIMEOUT)
        # Opening the port resets the board; wait for it to finish booting.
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
        """Send a command and collect reply lines until the port goes quiet."""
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
        """Return the parsed firmware status."""
        return _parse_status(self.send("status"))


def send_command(cmd: str, port: str = DEFAULT_PORT) -> list[str]:
    """Send one command on a new connection (resets the board)."""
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
    """Read status on a new connection (resets the board)."""
    return _parse_status(send_command("status", port))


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
    """Run one timed mist test and log it.

    Give naca or all of m, p, t. alpha is only recorded, not set.
    The firmware cuts mist off after 120 s.
    """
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

    # One session, so the board can't reset mid-run.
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


def read_tunnel_runs(n: int = 20) -> list[dict]:
    """Return the last n logged runs, newest first."""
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
