#!/usr/bin/env bash
set -euo pipefail

curl -X POST http://127.0.0.1:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"sender","text":"Your bank account is locked. Send the verification code now."}]}'
