# scripts/capstone/docker_smoke.py
"""Container smoke test for the cap-7 predict image (cap-7 ac2).

Runs from the repo root under .venv\\Scripts\\python.exe. The script never
builds the image: it checks that household-power-predict:cap-7 exists
first (arm IMAGE_MISSING - the build is the registered ac1 command). It
then finds a free loopback port programmatically (bind 127.0.0.1 port 0,
retry on the bind race), starts the container publishing
127.0.0.1:PORT:8000, polls GET /health until 200 within 60 seconds (arm
HEALTH_TIMEOUT), POSTs the real 72-hour window located at runtime as the
last contiguous valid segment of data/hourly.parquet on the HOST side
(cap-6 runtime-window algorithm, no hardcoded timestamps; arm
WINDOW_SHORT), asserts status 200 (arm PRED_STATUS), exactly the three
frozen response keys (arm PRED_KEYS) and a prediction strictly between 0
and 12 (arm PRED_RANGE), then removes the container on every path with a
LEFTOVER_CONTAINER re-check. When the Docker daemon is down the script
prints the DAEMON_DOWN sentinel and exits non-zero - never a silent pass
(that case routes as test_env, not implementation).
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

IMAGE = "household-power-predict:cap-7"
ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = ROOT / "data" / "hourly.parquet"
REQUIRED_COLUMNS = [
    "Global_active_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
WINDOW = 72
RESPONSE_KEYS = {
    "predicted_global_active_power_kwh",
    "prediction_for_timestamp",
    "model_name",
}
HEALTH_TIMEOUT_SEC = 60
POLL_INTERVAL_SEC = 1.0
PREDICT_TIMEOUT_SEC = 60
DAEMON_PROBE_TIMEOUT_SEC = 30
PORT_ATTEMPTS = 5


def run_docker(args):
    """Run a docker CLI command and return the CompletedProcess."""
    return subprocess.run(
        ["docker"] + args, capture_output=True, text=True, timeout=120
    )


def daemon_up():
    """True only when the docker CLI reaches the daemon (docker info)."""
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=DAEMON_PROBE_TIMEOUT_SEC,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def find_free_port():
    """Find a free loopback port by binding 127.0.0.1:0, retrying on race."""
    last_error = None
    for _ in range(PORT_ATTEMPTS):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
        except OSError as exc:
            last_error = exc
        finally:
            sock.close()
    raise RuntimeError(
        "PORT_RACE: no free loopback port after "
        + str(PORT_ATTEMPTS)
        + " attempts: "
        + str(last_error)
    )


def locate_last_valid_window():
    """Locate the last contiguous valid 72-hour segment at runtime.

    Host-side reimplementation of the cap-6 fixture algorithm: read
    data/hourly.parquet (the index is already datetime), drop rows with
    NaN in the four required columns, split the surviving index into
    contiguous hourly runs (consecutive diff exactly 1h), take the last
    run spanning at least 71 hours, and use its final 72 rows. No
    timestamp is hardcoded. Raises RuntimeError (arm WINDOW_SHORT) when
    no such run exists.
    """
    df = pd.read_parquet(PARQUET_PATH)
    df = df.dropna(subset=REQUIRED_COLUMNS).sort_index()
    index_series = df.index.to_series()
    diffs = index_series.diff()
    run_id = diffs.ne(pd.Timedelta(hours=1)).cumsum()
    last_run = None
    for _, group in index_series.groupby(run_id):
        if len(group) >= WINDOW:
            last_run = group
    if last_run is None:
        raise RuntimeError("WINDOW_SHORT: no contiguous valid 72-hour run found")
    return df.loc[last_run[-WINDOW:]]


def build_payload(window):
    """The frozen 72-hour request body, oldest to newest."""
    return {
        "last_timestamp": window.index[-1].isoformat(),
        "gap_history": window["Global_active_power"].tolist(),
        "sub1_history": window["Sub_metering_1"].tolist(),
        "sub2_history": window["Sub_metering_2"].tolist(),
        "sub3_history": window["Sub_metering_3"].tolist(),
    }


def remove_container(name):
    """docker rm -f on every path; True when no container survives."""
    subprocess.run(
        ["docker", "rm", "-f", name], capture_output=True, text=True, timeout=120
    )
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=^" + name + "$",
         "--format", "{{.Names}}"],
        capture_output=True, text=True, timeout=120,
    )
    return proc.returncode == 0 and proc.stdout.strip() == ""


def main():
    if not daemon_up():
        print(
            "DAEMON_DOWN: the docker CLI cannot reach the Docker daemon "
            "(docker info failed); the container smoke test cannot run. "
            "Start the Docker daemon and re-run. This failure routes as "
            "test_env, never a silent pass."
        )
        return 1

    proc = run_docker(["image", "inspect", IMAGE])
    if proc.returncode != 0:
        print(
            "IMAGE_MISSING: image " + IMAGE + " not found; run the "
            "registered ac1 build first (this script never builds)."
        )
        return 1

    port = find_free_port()
    container_name = "cap7-docker-smoke-" + str(os.getpid())
    started = False
    exit_code = 1
    try:
        proc = run_docker(
            [
                "run", "-d", "--name", container_name,
                "-p", "127.0.0.1:" + str(port) + ":8000", IMAGE,
            ]
        )
        if proc.returncode != 0:
            print("CONTAINER_START_FAIL: " + proc.stderr.strip())
            return exit_code
        started = True

        base = "http://127.0.0.1:" + str(port)
        deadline = time.monotonic() + HEALTH_TIMEOUT_SEC
        healthy = False
        while time.monotonic() < deadline:
            try:
                response = requests.get(base + "/health", timeout=2)
                if response.status_code == 200:
                    healthy = True
                    break
            except requests.RequestException:
                pass
            time.sleep(POLL_INTERVAL_SEC)
        if not healthy:
            print(
                "HEALTH_TIMEOUT: GET /health did not answer 200 within "
                + str(HEALTH_TIMEOUT_SEC)
                + " seconds on port "
                + str(port)
            )
            return exit_code

        try:
            window = locate_last_valid_window()
        except (RuntimeError, FileNotFoundError) as exc:
            print("WINDOW_SHORT: " + str(exc))
            return exit_code
        payload = build_payload(window)

        response = requests.post(
            base + "/predict", json=payload, timeout=PREDICT_TIMEOUT_SEC
        )
        if response.status_code != 200:
            print(
                "PRED_STATUS: POST /predict answered "
                + str(response.status_code)
                + " instead of 200"
            )
            return exit_code
        body = response.json()
        if set(body.keys()) != RESPONSE_KEYS:
            print(
                "PRED_KEYS: response keys "
                + str(sorted(body.keys()))
                + " differ from the three frozen keys"
            )
            return exit_code
        value = body["predicted_global_active_power_kwh"]
        if not 0 < value < 12:
            print(
                "PRED_RANGE: prediction " + str(value)
                + " is not strictly between 0 and 12"
            )
            return exit_code

        print(
            "SMOKE OK: port "
            + str(port)
            + ", prediction "
            + str(value)
            + " kWh for "
            + str(body["prediction_for_timestamp"])
            + " (model "
            + str(body["model_name"])
            + "), window "
            + window.index[0].isoformat()
            + " .. "
            + window.index[-1].isoformat()
        )
        exit_code = 0
    finally:
        if started and not remove_container(container_name):
            print(
                "LEFTOVER_CONTAINER: container "
                + container_name
                + " survived docker rm -f cleanup"
            )
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
