#!/usr/bin/env bash
# End-to-end demo against a running stack (docker compose up, or the local runtime:
#   uvicorn agentrail.api.main:app). Requires curl and jq.
set -euo pipefail
API=${API:-http://localhost:8000}
KEY=${KEY:-dev-acme-key}
H=(-H "X-API-Key: $KEY" -H "Content-Type: application/json")

echo "== ingest the sample corpus"
for f in evals/corpus/*.md; do
  jq -n --arg id "$(basename "$f" .md)" --rawfile text "$f" '{doc_id:$id, text:$text}' |
    curl -s "${H[@]}" -X POST "$API/v1/documents" -d @- ; echo
done

poll() {  # poll a run until it finishes or waits for approval
  while true; do
    snap=$(curl -s "${H[@]}" "$API/v1/runs/$1")
    status=$(jq -r .status <<<"$snap")
    [[ "$status" != "running" ]] && { echo "$snap"; return; }
    sleep 1
  done
}

echo "== knowledge agent"
run=$(curl -s "${H[@]}" -X POST "$API/v1/runs" \
  -d '{"agent":"knowledge","input":"How quickly must on-call acknowledge a SEV-1 page?"}' | jq -r .run_id)
poll "$run" | jq '{status, output, cost: .usage.cost_usd}'

echo "== index advisor agent (pauses for approval)"
run=$(curl -s "${H[@]}" -X POST "$API/v1/runs" \
  -d '{"agent":"index_advisor","input":"Our orders page is slow. Find and fix the worst query."}' | jq -r .run_id)
snap=$(poll "$run")
jq '{status, pending: .pending_approval.tool_call}' <<<"$snap"
call=$(jq -r .pending_approval.tool_call.id <<<"$snap")
if [[ "$call" != "null" ]]; then
  read -rp "Approve this index? [y/N] " yn
  approved=$([[ "$yn" == "y" ]] && echo true || echo false)
  curl -s "${H[@]}" -H "X-Reviewer: $(whoami)" -X POST "$API/v1/runs/$run/approvals" \
    -d "{\"tool_call_id\":\"$call\",\"approved\":$approved}" ; echo
  poll "$run" | jq '{status, output, cost: .usage.cost_usd, trace: [.trace[] | {step, type, detail}]}'
fi
