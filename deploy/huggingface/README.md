---
title: MitraMind
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Safety-first AI companion for patients between visits
---

# MitraMind (demo)

A safety-first AI companion for patients between hospital visits, with a clinician dashboard.
Source code: <https://github.com/Aadish2423/MitraMind>

**This is a demo for feedback.** Please use made-up details. Chat messages are sent to Groq's API to write
replies, and the database is wiped whenever the Space restarts. If you are in distress, call Tele-MANAS on
14416 or emergency services on 112.

| Site | Link |
|---|---|
| Patient app | `/login` (sign up at `/signup`) |
| Clinician dashboard | `/clinician/login` (sign up at `/clinician/signup`) |
| Superuser view | `/admin/login` |

Email isn't set up on this demo, so sign-up and password-reset codes are shown on screen.

This Space is deployed from GitHub by `.github/workflows/deploy-huggingface.yml`: every push to `main`
updates it. The Groq key and the optional superuser login come from that repository's Actions secrets.
