#!/bin/sh
# Starts MitraMind on Render (see render.yaml); run from the repository root.
# The SQLite database is on Render's temporary disk, so the superuser is recreated at every start
# from MITRAMIND_ADMIN_EMAIL / MITRAMIND_ADMIN_PASSWORD when both are set in the service's environment.
set -e

if [ -n "$MITRAMIND_ADMIN_EMAIL" ] && [ -n "$MITRAMIND_ADMIN_PASSWORD" ]; then
  python - <<'EOF'
import os
import sys

sys.path.insert(0, "src")
from care.service import CareService
from care.store import Store

try:
    prof = CareService(Store(), orchestrator=None).create_superuser(
        os.environ["MITRAMIND_ADMIN_EMAIL"], os.environ["MITRAMIND_ADMIN_PASSWORD"], "Admin")
    print(f"superuser ready: {prof['email']}", flush=True)
except ValueError as e:
    print(f"superuser not created: {e}", flush=True)
EOF
fi

if [ -z "$MITRAMIND_LLM_KEY" ]; then
  echo "MITRAMIND_LLM_KEY is not set: Mitra will use its fixed safe replies until the Groq key is added." >&2
fi

exec python -m uvicorn api:app --app-dir src --host 0.0.0.0 --port "${PORT:-10000}" \
  --proxy-headers --forwarded-allow-ips="*"
