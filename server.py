"""Local Resistance Lab web server and ngspice simulation API."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import math
import random
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_POST(self):
        if self.path != "/api/simulate":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 1_000_000:
                raise ValueError("Request body is empty or too large.")
            config = json.loads(self.rfile.read(length))
            payload = simulate(config)
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ValueError, KeyError, TypeError) as exc:
            self.respond_error(400, str(exc))
        except RuntimeError as exc:
            self.respond_error(503, str(exc))
        except Exception as exc:
            self.respond_error(500, str(exc))

    def respond_error(self, status, message):
        body = message.encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def number(value, name, minimum=None, maximum=None):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.")
    if not math.isfinite(result) or (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        raise ValueError(f"{name} is outside its allowed range.")
    return result


def parse_range(value, name):
    match = re.fullmatch(r"\s*(\d*\.?\d+)\s*[-–]\s*(\d*\.?\d+)\s*", str(value))
    if not match:
        raise ValueError(f"{name} must use min-max Ω values.")
    low, high = map(float, match.groups())
    if not all(map(math.isfinite, (low, high))) or low < 0 or high <= low:
        raise ValueError(f"{name} must have a nonnegative minimum below its maximum.")
    return low, high


def simulate(config):
    executable = shutil.which("ngspice")
    if not executable:
        raise RuntimeError("ngspice executable was not found. Install ngspice and restart this server; no substitute data was generated.")
    voltage = number(config.get("source_voltage_v"), "Source voltage", 0.000001)
    voltage_noise = number(config.get("voltage_noise_mv"), "Voltage noise", 0) / 1000
    current_noise = number(config.get("current_noise_ma"), "Current noise", 0) / 1000
    runs = number(config.get("repeated_runs"), "Repeated runs", 1, 1000)
    if int(runs) != runs:
        raise ValueError("Repeated runs must be a whole number.")
    loads = config.get("load_resistances_ohms")
    if not isinstance(loads, list) or not loads:
        raise ValueError("At least one load resistance is required.")
    loads = [number(item, "Load resistance", 0.000001) for item in loads]
    ranges = config.get("ranges", {})
    severity_ranges = [
        ("Normal", parse_range(ranges.get("normal"), "Normal range")),
        ("Early loose", parse_range(ranges.get("early_loose"), "Early loose range")),
        ("Moderate loose", parse_range(ranges.get("moderate_loose"), "Moderate loose range")),
        ("Severe loose", parse_range(ranges.get("severe_loose"), "Severe loose range")),
    ]
    rows = []
    with tempfile.TemporaryDirectory(prefix="resistance-lab-") as work:
        deck = Path(work) / "circuit.cir"
        for severity, bounds in severity_ranges:
            for load_index, load in enumerate(loads):
                for seed in range(int(runs)):
                    randomizer = random.Random(20261218 + seed * 1000003 + load_index * 1009 + severity_ranges.index((severity, bounds)) * 97)
                    contact_r = randomizer.uniform(*bounds)
                    deck.write_text(
                        f"Resistance Lab DC series operating point\n"
                        f"V1 source 0 DC {voltage:.12g}\n"
                        f"Rcontact source contact {contact_r:.12g}\n"
                        f"Rload contact 0 {load:.12g}\n"
                        f".control\nset noaskquit\nop\nprint (v(source)-v(contact))\nprint -i(V1)\nquit\n.endc\n.end\n",
                        encoding="ascii",
                    )
                    result = subprocess.run([executable, "-b", str(deck)], capture_output=True, text=True, timeout=20)
                    if result.returncode != 0:
                        raise RuntimeError("ngspice failed: " + (result.stderr.strip() or result.stdout.strip() or "unknown simulator error"))
                    text = result.stdout + "\n" + result.stderr
                    # ngspice print output is a numeric vector; parse the two requested scalar values.
                    values = re.findall(
                        r"(?:=|\s)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
                        text,
                        re.MULTILINE,
                    )
                    if len(values) < 2:
                        raise RuntimeError("Could not read the operating point from ngspice output.")
                    ideal_contact_v, ideal_current = map(float, values[-2:])
                    if ideal_current <= 0:
                        raise RuntimeError("ngspice returned a nonpositive circuit current.")
                    measured_v = max(0.0, ideal_contact_v + randomizer.gauss(0, voltage_noise))
                    measured_i = max(1e-12, ideal_current + randomizer.gauss(0, current_noise))
                    rows.append({
                        "simulation_run_id": f"S{seed + 1:03d}-L{load:g}-{severity.replace(' ', '')}",
                        "severity": severity,
                        "contact_resistance_ohms": contact_r,
                        "load_ohms": load,
                        "ideal_contact_voltage_v": ideal_contact_v,
                        "contact_voltage_v": measured_v,
                        "ideal_current_a": ideal_current,
                        "current_a": measured_i,
                        "voltage_noise_mv": voltage_noise * 1000,
                        "current_noise_ma": current_noise * 1000,
                        "seed": seed,
                    })
    return {"engine": "ngspice", "rows": rows}


if __name__ == "__main__":
    print("Resistance Lab at http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
