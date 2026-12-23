"""Compare a built m2max checkout to this checkout on one local Qwen model.

Run with python -m dev.benchmarks.mixer_serving BASE_CHECKOUT MODEL_DIR MODEL_ID OUT.
Each letter starts a new service. A is stock m2max, B enables the PR's default
split, G matches the old gate settings, D leaves the PR's mixer off.
"""

import argparse
import csv
import hashlib
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from dev.benchmarks.serving import clients

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    (512, "series"),
    (4096, "code"),
    (1024, "series"),
    (8192, "series"),
    (2048, "series"),
    (4096, "series"),
]
SETTINGS = {
    "A": {},
    "B": {"SPLASH_ANE_MIXER": "1"},
    "G": {
        "SPLASH_ANE_MIXER": "1",
        "SPLASH_ANE_MIXER_SPLIT": "0",
        "SPLASH_ANE_MIXER_MIN_ROWS": "256",
    },
    "D": {},
}


def request(model, size, task, limit):
    messages = clients.serve1_messages(size, {"warm": 4, "series": 1, "code": 2}[task])
    if task == "code":
        messages[0]["content"] = messages[0]["content"].split("Ignore the log.")[0] + (
            "Ignore the log. Implement a production-quality LRU cache in Python with type hints, "
            "docstrings, complexity analysis, unit tests, and usage examples. Include the complete code and tests."
        )
    return dict(
        model=model,
        messages=messages,
        max_tokens=limit,
        temperature=0,
        seed=42,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )


def measure(model, label, port, size, task, limit=64):
    payload = request(model, size, task, limit)
    data = json.dumps(payload)
    before = clients.wait_idle(port, 0.45)
    stream = clients.Stream(port, data, timeout=180)
    if not stream.ok or not stream.began:
        raise RuntimeError((stream.status, stream.error_body))
    after = clients.wait_idle(port, 0)
    usage = stream.usage

    def delta(group, key):
        return after[group][key] - before[group][key]

    def gpu(phase):
        return (
            after["model_timing"][phase]["total_gpu_ms"]
            - before["model_timing"][phase]["total_gpu_ms"]
        )

    mixer = "ane_mixer" if label[-1] in "BG" else "ane_ffn"
    budget = after["memory_plan"]["budget"]
    row = dict(
        model=model.split("/")[0],
        label=label,
        size=size,
        task=task,
        prompt=usage["prompt_tokens"],
        cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        output=usage["completion_tokens"],
        wall_ms=(stream.ended - stream.sent) * 1000,
        ttft_ms=(stream.began - stream.sent) * 1000,
        prefill_tokens=delta("metrics", "prefill_input_tokens"),
        prefill_ms=delta("metrics", "prefill_wall_ms"),
        prefill_gpu_ms=gpu("prefill"),
        decode_gpu_ms=gpu("decode"),
        steps=delta("scheduler", "decode_batches"),
        drafted=delta("metrics", "drafted_tokens"),
        accepted=delta("metrics", "accepted_draft_tokens"),
        ane_mode=after[mixer].get("mode", after[mixer]["state"]),
        min_rows=after[mixer]["minimum_rows"],
        ane_bytes=budget["ane_ffn_bytes"] + budget.get("ane_mixer_bytes", 0),
        evaluations=delta(mixer, "evaluations"),
        reruns=delta(mixer, "reruns"),
        thermal_start=before["thermal_state"],
        thermal=after["thermal_state"],
        pressure=after["memory_pressure"],
        prompt_hash=hashlib.sha256(data.encode()).hexdigest()[:16],
        sha=hashlib.sha256(
            "".join(stream.reasoning + stream.text).encode()
        ).hexdigest()[:16],
    )
    print(
        time.strftime("%T"),
        label,
        task,
        size,
        round(row["prefill_tokens"] * 1000 / row["prefill_ms"]),
        "tok/s",
        round(row["wall_ms"]),
        "ms",
        row["evaluations"],
        "evals",
        row["thermal"],
        flush=True,
    )
    if (
        row["output"] != payload["max_tokens"]
        or row["cached"]
        or abs(row["prefill_tokens"] - row["prompt"]) > 1
        or row["reruns"]
        or after["metrics"]["metal_failures"]
        or after["metrics"]["capacity_failures"]
        or row["min_rows"] != {"A": 256, "B": 640, "G": 256, "D": 0}[label[-1]]
        or row["ane_mode"]
        != {"A": "split", "B": "vq_gates", "G": "gates", "D": "off"}[label[-1]]
        or (label[-1] == "D" and row["evaluations"])
        or (label[-1] != "D" and size >= 1024 and not row["evaluations"])
    ):
        raise ValueError(row)
    return row


def check_release(model, label, port, target):
    before = clients.wait_idle(port, 0)["ane_mixer"]
    clients.get_json(port, "/v1/memory/release", method="POST", body="{}")
    released = clients.get_json(port, "/status")["ane_mixer"]
    row = measure(model, label, port, 2048, "series")
    restored = clients.get_json(port, "/status")["ane_mixer"]
    states = [before, released, restored]
    print("mixer release", states, flush=True)
    if (
        [s["state"] for s in states] != ["active", "released", "active"]
        or released["allocated_bytes"] != 0
        or not before["allocated_bytes"]
        or restored["allocated_bytes"] != before["allocated_bytes"]
        or not row["evaluations"]
    ):
        raise RuntimeError(states)
    (target / "release.json").write_text(json.dumps(states, indent=2) + "\n")


def serve(args, label):
    variant = label[-1]
    path = args.base.resolve() if variant == "A" else ROOT
    binary = path / "build/splash"
    target = args.output / label
    target.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        sys.executable,
        "-s",
        "-u",
        "-P",
        "-m",
        "server.server",
        str(args.model_dir.resolve()),
        "--binary",
        str(binary),
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "--max-context",
        "32768",
        "--max-concurrent-requests",
        "1",
        "--max-cache-disk",
        "0",
        "--kv-format",
        "int8",
        "--weights",
        "auto",
        "--verify-rows",
        "all" if args.prefill else "auto",
        "--activations",
        "bf16",
        "--state-format",
        "fp32",
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SPLASH_", "MTL_", "PYTHON", "HF_"))
    }
    env.update(
        TRANSFORMERS_VERBOSITY="error",
        PYTHONPATH=str(path),
        SPLASH_DATA_DIR=str(target.resolve() / "data"),
        SPLASH_API_KEY=secrets.token_hex(16),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        **SETTINGS[variant],
    )
    clients.HEADERS["Authorization"] = "Bearer " + env["SPLASH_API_KEY"]
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()[:16]
    print(time.strftime("%T"), args.model, label, "starting", digest, flush=True)
    log = target / "server.log"
    with log.open("w") as output:
        start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=target,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while time.monotonic() - start < 420:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text()[-1500:])
                try:
                    state = clients.get_json(port, "/status", timeout=8)
                    if state.get("ready") and state.get("thermal_state") == "nominal":
                        break
                except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                    pass
                time.sleep(0.4)
            else:
                raise TimeoutError(log.read_text()[-1500:])
            print(
                "ready",
                round(time.monotonic() - start, 1),
                state.get("ane_mixer", state["ane_ffn"]),
                flush=True,
            )
            measure(args.model, label, port, 1024, "warm")
            if args.check_release:
                check_release(args.model, label, port, target)
            elif args.prefill:
                records = [
                    measure(args.model, label, port, n, "series")
                    for n in (1024, 4096, 8192)
                ]
            else:
                records = [
                    measure(args.model, label, port, n, task, 256) for n, task in CASES
                ]
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(45)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(20)
    if proc.returncode:
        raise RuntimeError(log.read_text()[-1500:])
    if args.check_release:
        return
    with (target / "samples.csv").open("x", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=[*records[0], "binary"], lineterminator="\n"
        )
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                | {"binary": digest}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", default="ABGDDGBA")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prefill",
        action="store_true",
        help="short fixed-output series with all verification rows",
    )
    mode.add_argument(
        "--check-release",
        action="store_true",
        help="test idle release and restore instead of timing",
    )
    args = parser.parse_args()
    if not args.order or not set(args.order) <= SETTINGS.keys():
        parser.error("invalid run order")
    if args.check_release and not set(args.order) <= {"B", "G"}:
        parser.error("--check-release requires --order B or G")
    args.output.mkdir(parents=True, exist_ok=False)
    for i, variant in enumerate(args.order, 1):
        label = f"{i:02}-{variant}"
        serve(args, label)


if __name__ == "__main__":
    main()
