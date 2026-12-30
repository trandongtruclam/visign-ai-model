#!/bin/sh
# Train on the real dataset, gate, and release into artifacts/ for the image build.
set -eu
SHARED=${SHARED:-/shared}
# The timestamp keeps versions unique even when Jenkins restarts and resets BUILD_NUMBER.
VERSION="jenkins-${BUILD_NUMBER}-$(date -u +%Y%m%dt%H%M%S)-$(echo "$GIT_COMMIT" | cut -c1-7)-s${SEED}"
echo "$VERSION" > "$SHARED/version"

if [ -z "${SKIP_INSTALL:-}" ]; then
  pip install -q --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
  pip install -q --no-cache-dir -r requirements-train.txt
fi
python -m unittest discover -s tests
REHEARSAL_FLAG=""
[ "${REHEARSAL:-false}" != true ] || REHEARSAL_FLAG=--rehearsal

set +e
python -m mlops.pipeline run \
  --data-dir "$SHARED/dataset/$DATASET_VERSION" \
  --register --version "$VERSION" \
  --epochs "$EPOCHS" --n-augment "$N_AUGMENT" --seed "$SEED" \
  $REHEARSAL_FLAG
status=$?
set -e
rm -rf work "$SHARED/dataset"
[ "$status" -eq 0 ] || { echo "candidate $VERSION was not accepted"; exit "$status"; }

python -c "import json; print(json.load(open('registry/registry.json', encoding='utf-8')).get('approved') or '')" > "$SHARED/previous"
echo "$VERSION" > "$SHARED/released"
python -m mlops.pipeline registry release "$VERSION" --out artifacts
