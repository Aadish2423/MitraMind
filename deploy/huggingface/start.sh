#!/bin/sh
# Starts MitraMind on the Space. The database lives on the Space's temporary disk, so it starts empty
# after every restart; the superuser is recreated from the Space secrets each time.
set -e
cd /home/user/app

# Dev mode accepts unsigned WhatsApp webhooks. On a public URL, require a signature even when WhatsApp
# isn't set up, by using a random app secret nobody knows.
if [ -z "$WHATSAPP_APP_SECRET" ]; then
  WHATSAPP_APP_SECRET=$(python -c "import secrets; print(secrets.token_hex(32))")
  export WHATSAPP_APP_SECRET
fi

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
  echo "MITRAMIND_LLM_KEY is not set: Mitra will use its fixed safe replies until you add the Groq key." >&2
fi

exec python -m uvicorn api:app --app-dir src --host 0.0.0.0 --port 7860 \
  --proxy-headers --forwarded-allow-ips="*"
