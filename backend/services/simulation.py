"""ngspice-backed DC series simulation service.

This preserves the original Sections 1-4 simulation behavior. When ngspice is
unavailable, the API reports the failure and never generates substitute rows.
"""
from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..errors import AppError, ServiceUnavailableError


def _number(value: Any, name: str, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        if isinstance(value, bool):
            raise TypeError
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError(400, f"{name} must be numeric.") from exc
    if not math.isfinite(result) or (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        raise AppError(400, f"{name} is outside its allowed range.")
    return result


def _parse_range(value: Any, name: str) -> tuple[float, float]:
    match = re.fullmatch(r"\s*(\d*\.?\d+)\s*[-–]\s*(\d*\.?\d+)\s*", str(value))
    if not match:
        raise AppError(400, f"{name} must use min-max Ω values.")
    low, high = map(float, match.groups())
    if not all(map(math.isfinite, (low, high))) or low < 0 or high <= low:
        raise AppError(400, f"{name} must have a nonnegative minimum below its maximum.")
    return low, high


def validate_simulation_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise AppError(400, "Simulation configuration must be a JSON object.")
    voltage = _number(config.get("source_voltage_v"), "Source voltage", 0.000001)
    voltage_noise = _number(config.get("voltage_noise_mv"), "Voltage noise", 0) / 1000
    current_noise = _number(config.get("current_noise_ma"), "Current noise", 0) / 1000
    runs = _number(config.get("repeated_runs"), "Repeated runs", 1, 1000)
    if int(runs) != runs:
        raise AppError(400, "Repeated runs must be a whole number.")
    loads = config.get("load_resistances_ohms")
    if not isinstance(loads, list) or not loads:
        raise AppError(400, "At least one load resistance is required.")
    parsed_loads = [_number(item, "Load resistance", 0.000001) for item in loads]
    ranges = config.get("ranges", {})
    if not isinstance(ranges, dict):
        raise AppError(400, "Resistance ranges must be an object.")
    severity_ranges = [
        ("Normal", _parse_range(ranges.get("normal"), "Normal range")),
        ("Early loose", _parse_range(ranges.get("early_loose"), "Early loose range")),
        ("Moderate loose", _parse_range(ranges.get("moderate_loose"), "Moderate loose range")),
        ("Severe loose", _parse_range(ranges.get("severe_loose"), "Severe loose range")),
    ]
    return {
        "voltage": voltage,
        "voltage_noise": voltage_noise,
        "current_noise": current_noise,
        "runs": int(runs),
        "loads": parsed_loads,
        "severity_ranges": severity_ranges,
    }


def simulate_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    executable = shutil.which("ngspice")
    if not executable:
        raise ServiceUnavailableError(
            "ngspice executable was not found. Install ngspice and restart this server; no substitute data was generated."
        )
    parsed = validate_simulation_config(config)
    voltage = parsed["voltage"]
    voltage_noise = parsed["voltage_noise"]
    current_noise = parsed["current_noise"]
    runs = parsed["runs"]
    loads = parsed["loads"]
    severity_ranges = parsed["severity_ranges"]

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="resistance-lab-") as work:
        deck = Path(work) / "circuit.cir"
        for severity_index, (severity, bounds) in enumerate(severity_ranges):
            for load_index, load in enumerate(loads):
                for seed in range(runs):
                    randomizer = random.Random(
                        20261218 + seed * 1000003 + load_index * 1009 + severity_index * 97
                    )
                    contact_r = randomizer.uniform(*bounds)
                    deck.write_text(
                        "Resistance Lab DC series operating point\n"
                        f"V1 source 0 DC {voltage:.12g}\n"
                        f"Rcontact source contact {contact_r:.12g}\n"
                        f"Rload contact 0 {load:.12g}\n"
                        ".control\nset noaskquit\nop\nprint (v(source)-v(contact))\n"
                        "print -i(V1)\nquit\n.endc\n.end\n",
                        encoding="ascii",
                    )
                    try:
                        result = subprocess.run(
                            [executable, "-b", str(deck)],
                            capture_output=True,
                            text=True,
                            timeout=20,
                        )
                    except subprocess.TimeoutExpired as exc:
                        raise ServiceUnavailableError("ngspice timed out while simulating the circuit.") from exc
                    except OSError as exc:
                        raise ServiceUnavailableError(f"Could not execute ngspice: {exc}") from exc
                    if result.returncode != 0:
                        raise ServiceUnavailableError(
                            "ngspice failed: "
                            + (result.stderr.strip() or result.stdout.strip() or "unknown simulator error")
                        )
                    text = result.stdout + "\n" + result.stderr
                    values = re.findall(
                        r"(?:=|\s)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
                        text,
                        re.MULTILINE,
                    )
                    if len(values) < 2:
                        raise ServiceUnavailableError("Could not read the operating point from ngspice output.")
                    ideal_contact_v, ideal_current = map(float, values[-2:])
                    if ideal_current <= 0:
                        raise ServiceUnavailableError("ngspice returned a nonpositive circuit current.")
                    measured_v = max(0.0, ideal_contact_v + randomizer.gauss(0, voltage_noise))
                    measured_i = max(1e-12, ideal_current + randomizer.gauss(0, current_noise))
                    rows.append(
                        {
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
                        }
                    )
    return rows
