#!/usr/bin/env bash
# Live AgentX benchmark of one routing policy:
#   Dynamo frontend (KV router, optional worker-selection policy YAML)
#   + P prefill and D decode mocker workers (file-based discovery, no etcd/NATS)
#   + AIPerf `--scenario agentx` as the client.
#
# Required environment:
#   DYN_PY   python with Dynamo and the cs221-learned-router plugin (the bindings venv)
#   AIPERF   aiperf executable (0.14.0 or newer)
#   TRACES   directory of Weka trace JSON files (one session per file)
#   OUT      output directory for this run
# Optional:
#   POLICY   router-policy YAML (empty: Dynamo's built-in KV-aware selector)
#   ROUTER_EXTRA  extra frontend router flags, e.g. "--router-queue-threshold 0 --router-queue-policy wspt"
#   P D KV_TOKENS CONC DURATION PORT BOOT MODEL AIPERF_EXTRA
set -euo pipefail

: "${DYN_PY:?}" "${AIPERF:?}" "${TRACES:?}" "${OUT:?}"
POLICY=${POLICY:-}
P=${P:-20}
D=${D:-10}
KV_TOKENS=${KV_TOKENS:-16000000}   # per worker; mocker blocks are 64 tokens
CONC=${CONC:-8}
DURATION=${DURATION:-3600}
PORT=${PORT:-18321}
BOOT=${BOOT:-51100}
MODEL=${MODEL:-Qwen/Qwen3-0.6B}    # tokenizer only; mocker timing does not depend on it
AIPERF_EXTRA=${AIPERF_EXTRA:-}

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export DYN_DISCOVERY_BACKEND=file
export DYN_FILE_KV="$OUT/discovery"   # private discovery dir: never shared with other runs
rm -rf "$DYN_FILE_KV"
export DYN_LOG=${DYN_LOG:-warn}

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

ROUTER_ARGS=(--router-mode kv)
# shellcheck disable=SC2206
[[ -n "${ROUTER_EXTRA:-}" ]] && ROUTER_ARGS+=($ROUTER_EXTRA)
if [[ -n "$POLICY" ]]; then
  ROUTER_ARGS+=(--router-policy-config "$POLICY")
  cp "$POLICY" "$OUT/policy.yaml"
fi
"$DYN_PY" -m dynamo.frontend --http-port "$PORT" --discovery-backend file "${ROUTER_ARGS[@]}" \
  > "$OUT/frontend.log" 2>&1 &
PIDS+=($!)

BLOCKS=$((KV_TOKENS / 64))
PORTS=$(seq -s, "$BOOT" $((BOOT + P - 1)))
"$DYN_PY" -m dynamo.mocker --model-path "$MODEL" --discovery-backend file \
  --disaggregation-mode prefill --num-workers "$P" --bootstrap-ports "$PORTS" \
  --num-gpu-blocks-override "$BLOCKS" --block-size 64 > "$OUT/prefill.log" 2>&1 &
PIDS+=($!)
"$DYN_PY" -m dynamo.mocker --model-path "$MODEL" --discovery-backend file \
  --disaggregation-mode decode --num-workers "$D" \
  --num-gpu-blocks-override "$BLOCKS" --block-size 64 > "$OUT/decode.log" 2>&1 &
PIDS+=($!)

# Ready when a real request makes it through prefill and decode.
for i in $(seq 1 180); do
  if curl -sf -m 10 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ready?\"}],\"max_tokens\":4}" \
      > "$OUT/ready.json" 2>/dev/null; then
    echo "ready after ${i}s"
    break
  fi
  for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null || { echo "a server process exited; see $OUT/*.log"; exit 1; }; done
  sleep 1
  [[ $i == 180 ]] && { echo "not ready after 180s; see $OUT/*.log"; exit 1; }
done

# shellcheck disable=SC2086
"$AIPERF" profile \
  --scenario agentx \
  --url "http://127.0.0.1:$PORT" \
  --model "$MODEL" --tokenizer "$MODEL" \
  --input-file "$TRACES" --custom-dataset-type weka-trace \
  --concurrency "$CONC" \
  --benchmark-duration "$DURATION" \
  --output-artifact-dir "$OUT/aiperf" \
  --ui none \
  $AIPERF_EXTRA 2>&1 | tee "$OUT/aiperf.log"
