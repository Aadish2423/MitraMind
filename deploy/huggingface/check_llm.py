"""Check that the hosted LLM (Groq by default) works with MitraMind's JSON schemas, before deploying.

    MITRAMIND_CHAT_LLM=openai:<model>@<base_url>  MITRAMIND_LLM_KEY=<key>  python deploy/huggingface/check_llm.py

Runs one companion reply and one pre-visit summary (demo_student_01) through the same code the server uses.
Exits 1 if either falls back to the rule-based path, after printing the API's own error message.
"""
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from care.companion import SYSTEM_PROMPT, CompanionReply, reply_issues  # noqa: E402
from phase1.llm import OpenAICompatBackend, generate, inline_schema  # noqa: E402
from phase1.orchestrator import Phase1Orchestrator  # noqa: E402
from phase1.schema import PatientBundle  # noqa: E402


def explain(backend, schema: dict) -> None:
    """Repeat one request outside the backend so the API's error body is printed, not just the status."""
    body = {"model": backend.model, "temperature": 0,
            "messages": [{"role": "system", "content": "Reply in JSON."}, {"role": "user", "content": "Hello"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "narrative", "strict": True, "schema": schema}}}
    r = requests.post(f"{backend.base_url}/chat/completions", json=body, headers=backend._headers(), timeout=60)
    print(f"  API answered {r.status_code}: {r.text[:1500]}")


def main() -> int:
    spec = os.environ.get("MITRAMIND_CHAT_LLM", "")
    kind, _, rest = spec.partition(":")
    if kind != "openai":
        print(f"MITRAMIND_CHAT_LLM={spec!r} is not an openai:<model>@<url> backend; nothing to check")
        return 0
    model, _, base = rest.partition("@")
    backend = OpenAICompatBackend(model, base, os.environ.get("MITRAMIND_LLM_KEY"))
    ok, why = backend.available()
    if not ok:
        print(f"LLM not reachable ({backend.name}): {why}. Is the GROQ_API_KEY secret set and valid?")
        return 1

    failed = False
    schema = inline_schema(CompanionReply)
    out, log = generate(backend, SYSTEM_PROMPT,
                        "The patient says: I have exams tomorrow and I can't sleep, my mind keeps racing.",
                        CompanionReply, reply_issues, schema=schema)
    if out is None:
        failed = True
        print(f"Companion reply: FAILED after {len(log)} attempt(s): {log}")
        explain(backend, schema)
    else:
        print(f"Companion reply: OK ({backend.name})\n  mind_pause={out.mind_pause}\n  {out.reply[:300]}")

    bundle = PatientBundle.model_validate_json(
        (ROOT / "examples" / "patients" / "demo_student_01.json").read_text(encoding="utf-8"))
    card, _ = Phase1Orchestrator(backend=backend, enable_neural=False).build_card(bundle, use_llm=True)
    if card.narrative_source != "llm":
        failed = True
        print(f"Pre-visit summary: FAILED, fell back to {card.narrative_source} (attempts: {card.llm_attempts})")
    else:
        print(f"Pre-visit summary: OK ({card.llm_model}, {card.llm_attempts} attempt(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
