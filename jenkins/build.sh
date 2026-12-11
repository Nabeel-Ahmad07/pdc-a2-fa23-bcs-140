#!/usr/bin/env bash
# Jenkins "Execute shell" build step for pdc-a2-fa23-bcs-140.
# Paste into the job as:   bash jenkins/build.sh
# Needs (Jenkins Credentials -> "Use secret text(s) or file(s)" bindings):
#   KAGGLE_USERNAME / KAGGLE_KEY        (Username and password credential "kaggle-api")
#   DOCKERHUB_USER  / DOCKERHUB_TOKEN   (Username and password credential "dockerhub")
# Optional job env: APP_URL (default http://localhost:8000), APP_PORT (default 8000)
set -euo pipefail

ROLL=fa23-bcs-140
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
BATCH_DS="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-batches"
CKPT_DS="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-checkpoint"
KERNEL="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-train"
APP_URL="${APP_URL:-http://localhost:8000}"
APP_PORT="${APP_PORT:-8000}"
WORK="$WORKSPACE/.build"
export PATH="$HOME/.local/bin:$PATH"
# new-style Kaggle tokens (KGAT_...) are read from KAGGLE_API_TOKEN
case "${KAGGLE_KEY:-}" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY";; esac
MODE="${MODE:-retrain}"            # retrain (webhook job) | bootstrap (first training + first deploy)
VERSION_TAG="${VERSION_TAG:-build-${BUILD_NUMBER}}"
POLL_LIMIT="${POLL_LIMIT:-2400}"   # 40 min for retrains
rm -rf "$WORK" && mkdir -p "$WORK"

ensure_dataset() {  # create a private dataset with a placeholder file if it does not exist yet
  if ! kaggle datasets files "$1" >/dev/null 2>&1; then
    mkdir -p "$WORK/init-$2"; echo "placeholder" > "$WORK/init-$2/README.txt"
    printf '{"title": "%s", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}' "$2" "$1" > "$WORK/init-$2/dataset-metadata.json"
    kaggle datasets create -p "$WORK/init-$2"
    for i in $(seq 1 60); do kaggle datasets status "$1" 2>&1 | grep -qi ready && break; sleep 10; done
  fi
}

if [ "$MODE" = bootstrap ]; then
  echo "== BOOTSTRAP: create Kaggle datasets (if needed) and run the FIRST full training"
  ensure_dataset "$BATCH_DS" "pdc-a2-${ROLL}-batches"
  ensure_dataset "$CKPT_DS" "pdc-a2-${ROLL}-checkpoint"
  POLL_LIMIT=7200; VERSION_TAG=build-0
else

echo "== (1) look for a new data batch in the latest commit"
git log -1 --oneline
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH" ]; then
  echo "No new/changed batch file under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH" .csv)
echo "batch file: $BATCH  ($(($(wc -l < "$BATCH") - 1)) rows)"

echo "== upload batch as a new version of $BATCH_DS"
mkdir -p "$WORK/batch"
cp "$BATCH" "$WORK/batch/"
cat > "$WORK/batch/dataset-metadata.json" <<EOF
{"title": "pdc-a2-${ROLL}-batches", "id": "${BATCH_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$WORK/batch" -m "jenkins build ${BUILD_NUMBER}: ${BATCH_NAME}"
for i in $(seq 1 60); do
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 | tail -n 1)
  echo "dataset status: $S"
  echo "$S" | grep -qi ready && break
  [ "$i" = 60 ] && { echo "dataset never became ready"; exit 1; }
  sleep 10
done

fi

echo "== (2) start training on Kaggle (GPU T4 x2)"
cp -r "$WORKSPACE/kaggle" "$WORK/kernel"
sed -i "s/KAGGLE_USER/${KAGGLE_USERNAME}/g" "$WORK/kernel/kernel-metadata.json"
kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

echo "== (3) poll kernel status ($((POLL_LIMIT / 60))-minute timeout)"
START=$(date +%s); SEEN_RUNNING=0
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 | tail -n 1)
  EL=$(( $(date +%s) - START ))
  echo "[$((EL / 60))m$((EL % 60))s] $S"
  if echo "$S" | grep -qiE 'running|queued'; then SEEN_RUNNING=1; fi
  if echo "$S" | grep -qiE 'error|cancel|fail'; then
    echo "Kaggle run failed - last log lines:"
    kaggle kernels output "$KERNEL" -p "$WORK/fail" -o >/dev/null 2>&1 || true
    tail -n 60 "$WORK"/fail/*.log 2>/dev/null || true
    exit 1
  fi
  # 'complete' right after a push may still be the PREVIOUS run, so only trust it
  # once the new run was seen queued/running (or after 5 minutes).
  if echo "$S" | grep -qi complete && { [ $SEEN_RUNNING = 1 ] || [ $EL -gt 300 ]; }; then break; fi
  if [ $EL -gt $POLL_LIMIT ]; then echo "TIMEOUT: Kaggle run took longer than $((POLL_LIMIT / 60)) minutes"; exit 1; fi
  sleep 30
done

echo "== (4) download model.pt and metrics.json"
kaggle kernels output "$KERNEL" -p "$WORK/out" -o
ls -la "$WORK/out"
grep -E "GPUs visible|world_size|TEST top-1" "$WORK"/out/*.log 2>/dev/null | head -n 5 || true
test -s "$WORK/out/model.pt" && test -s "$WORK/out/metrics.json"

echo "== gate: new model vs. running app"
NEW_ACC=$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json'))['accuracy'])")
OLD_ACC=$(curl -s --max-time 15 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "new accuracy = $NEW_ACC   running app accuracy = $OLD_ACC"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$OLD_ACC') else 1)"; then
  VERSION="$VERSION_TAG"
  python3 - "$WORK/out/metrics.json" "$VERSION" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = v
json.dump(m, open(p, "w"), indent=2)
PY
  echo "== upload checkpoint as a new version of $CKPT_DS"
  mkdir -p "$WORK/ckpt"
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
  cat > "$WORK/ckpt/dataset-metadata.json" <<EOF
{"title": "pdc-a2-${ROLL}-checkpoint", "id": "${CKPT_DS}", "licenses": [{"name": "CC0-1.0"}]}
EOF
  kaggle datasets version -p "$WORK/ckpt" -m "jenkins build ${BUILD_NUMBER} (${NEW_ACC})" --delete-old-versions

  echo "== docker build + push"
  rm -rf "$WORKSPACE/model" && mkdir -p "$WORKSPACE/model"
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORKSPACE/model/"
  docker build -t "$IMAGE:latest" -t "$IMAGE:$VERSION" "$WORKSPACE"
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:$VERSION"
  docker push "$IMAGE:latest"
  docker logout

  echo "== replace the running container"
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p "${APP_PORT}:8000" "$IMAGE:$VERSION"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 3; done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
