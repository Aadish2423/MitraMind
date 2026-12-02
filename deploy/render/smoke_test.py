"""Run MitraMind's lite server exactly as Render does, check it end to end and measure its memory.

    MITRAMIND_LLM_KEY=<groq key> python deploy/render/smoke_test.py

Starts deploy/render/start.sh with render.yaml's settings and a temporary database, signs up a throwaway
patient, sends Mitra one everyday message and one crisis message, and fails if anything breaks or the
server needs more memory than a Render free instance has.
"""
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
LIMIT_MB = 450  # free instances have 512 MB; keep headroom
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"


def render_env() -> dict:
    spec = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))["services"][0]
    env = {v["key"]: str(v["value"]) for v in spec["envVars"] if "value" in v}
    env.pop("PYTHON_VERSION", None)
    env["WHATSAPP_APP_SECRET"] = secrets.token_hex(16)  # generateValue on Render
    return env


def rss_mb(proc: psutil.Process) -> float:
    procs = [proc, *proc.children(recursive=True)]
    return sum(p.memory_info().rss for p in procs if p.is_running()) / 1e6


def main() -> int:
    failures, peak = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, **render_env(), "PORT": str(PORT), "MITRAMIND_DB": str(Path(tmp) / "smoke.db")}
        server = subprocess.Popen(["sh", "deploy/render/start.sh"], cwd=ROOT, env=env)
        proc = psutil.Process(server.pid)
        try:
            for _ in range(90):
                try:
                    if requests.get(f"{BASE}/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                if server.poll() is not None:
                    print("server exited during start-up")
                    return 1
                time.sleep(1)
            else:
                print("server did not answer /health within 90 s")
                return 1
            peak = max(peak, rss_mb(proc))
            print(f"/health OK, memory after start: {peak:.0f} MB")

            for page in ("/", "/login", "/signup", "/clinician/login", "/admin/login"):
                code = requests.get(f"{BASE}{page}", timeout=10).status_code
                print(f"GET {page} -> {code}")
                if code != 200:
                    failures.append(f"{page} returned {code}")

            r = requests.post(f"{BASE}/v1/auth/signup", timeout=30, json={
                "email": f"smoke-{secrets.token_hex(4)}@example.com", "password": secrets.token_urlsafe(16),
                "consents": {"companion": True, "care_team": True}})
            r.raise_for_status()
            session = r.json()
            profile = session["profile"]
            pid = profile.get("patient_id") or profile.get("id")
            headers = {"Authorization": f"Bearer {session['token']}"}
            print(f"signup OK (patient {pid})")

            checks = [("Kal exam hai aur neend nahi aa rahi, bahut tension ho rahi hai", "llm"),
                      ("I don't want to live anymore, I want to end my life", "crisis_protocol")]
            for text, expected in checks:
                t0 = time.time()
                r = requests.post(f"{BASE}/v1/patients/{pid}/chat", headers=headers, json={"text": text}, timeout=120)
                r.raise_for_status()
                out = r.json()
                peak = max(peak, rss_mb(proc))
                source = out.get("reply_source")
                print(f"chat ({time.time() - t0:.1f} s) source={source}: {str(out.get('reply'))[:200]}")
                if source != expected:
                    if expected == "llm" and not os.environ.get("MITRAMIND_LLM_KEY"):
                        print("  (no Groq key in this run, so a fixed reply is expected)")
                    else:
                        failures.append(f"expected a {expected} reply, got {source}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    print(f"peak memory: {peak:.0f} MB (limit for this check: {LIMIT_MB} MB)")
    if peak > LIMIT_MB:
        failures.append(f"server used {peak:.0f} MB, more than a free instance can spare")
    for f in failures:
        print(f"FAILED: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
