"""Deploy MitraMind to a Hugging Face Docker Space. Run by .github/workflows/deploy-huggingface.yml.

    HF_TOKEN=<write token> [MITRAMIND_LLM_KEY=<groq key>] [SPACE_NAME=mitramind] python deploy/huggingface/deploy.py

Creates <your HF username>/<SPACE_NAME> if it doesn't exist, copies the Space's secrets from the environment,
uploads the server's files with this folder's Dockerfile, README and start.sh, then waits for Hugging Face
to build and start it. If the build fails, the Space's own logs are printed.
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
APP_FILES = ["src", "lexicons", "examples", "requirements.txt", "requirements-phase1.txt", "LICENSE", "NOTICE"]
SECRETS = ["MITRAMIND_LLM_KEY", "MITRAMIND_ADMIN_EMAIL", "MITRAMIND_ADMIN_PASSWORD"]
FAILED = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE", "DELETING"}


def stage(dst: Path) -> None:
    for name in ("Dockerfile", "README.md", "start.sh"):
        shutil.copy2(HERE / name, dst / name)
    app = dst / "app"
    app.mkdir()
    for name in APP_FILES:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, app / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, app / name)


def print_logs(repo_id: str, kind: str, token: str, tail: int = 200) -> None:
    """The Space's build or container log is a server-sent event stream; read what is there, then stop."""
    lines = []
    try:
        with requests.get(f"https://huggingface.co/api/spaces/{repo_id}/logs/{kind}",
                          headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=(10, 20)) as r:
            for raw in r.iter_lines(decode_unicode=True):
                if raw and raw.startswith("data:"):
                    try:
                        lines.append(str(json.loads(raw[5:]).get("data", "")).rstrip())
                    except ValueError:
                        lines.append(raw[5:].rstrip())
    except requests.RequestException:
        pass  # the stream stays open; a read timeout means we have everything so far
    print(f"----- last {min(tail, len(lines))} lines of the {kind} log -----")
    print("\n".join(lines[-tail:]))


def wait_until_running(api: HfApi, repo_id: str, token: str, rebuilt: bool, timeout_min: int = 60) -> bool:
    t0, last, seen_change = time.time(), None, not rebuilt
    while time.time() - t0 < timeout_min * 60:
        stage_now = api.get_space_runtime(repo_id).stage
        if stage_now != last:
            print(f"[{(time.time() - t0) / 60:5.1f} min] {stage_now}", flush=True)
            last = stage_now
        if stage_now != "RUNNING":
            seen_change = True
        if stage_now == "RUNNING" and (seen_change or time.time() - t0 > 300):
            return True
        if stage_now in FAILED:
            print_logs(repo_id, "build", token)
            if stage_now == "RUNTIME_ERROR":
                print_logs(repo_id, "run", token)
            return False
        time.sleep(20)
    print(f"Gave up waiting after {timeout_min} minutes")
    return False


def check_health(url: str) -> bool:
    for _ in range(18):  # the server can take a minute to start after the build
        try:
            r = requests.get(f"{url}/health", timeout=20)
            if r.ok:
                print(f"{url}/health -> {r.status_code} {r.text[:200]}")
                return True
        except requests.RequestException:
            pass
        time.sleep(10)
    print(f"{url}/health did not answer")
    return False


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set: add it under the GitHub repo's Settings > Secrets and variables > Actions")
        return 1
    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{os.environ.get('SPACE_NAME') or 'mitramind'}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    print(f"Space: https://huggingface.co/spaces/{repo_id}")

    for name in SECRETS:
        if os.environ.get(name):
            api.add_space_secret(repo_id, name, os.environ[name])
            print(f"secret {name}: set")
        else:
            print(f"secret {name}: not provided, left as it is")

    before = api.space_info(repo_id).sha
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        sha = os.environ.get("GITHUB_SHA", "local")[:7]
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=tmp,
                          commit_message=f"Deploy {sha} from GitHub", delete_patterns=["app/**"])
    rebuilt = api.space_info(repo_id).sha != before
    print("uploaded a new version; Hugging Face is rebuilding" if rebuilt else "no file changes; restarting only")

    if not wait_until_running(api, repo_id, token, rebuilt):
        return 1
    url = getattr(api.space_info(repo_id), "host", None) or \
        f"https://{repo_id.replace('/', '-').replace('_', '-').replace('.', '-').lower()}.hf.space"
    print(f"\nMitraMind is live: {url}")
    return 0 if check_health(url) else 1


if __name__ == "__main__":
    sys.exit(main())
