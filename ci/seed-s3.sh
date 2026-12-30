#!/bin/sh
# Validate and upload a dataset version. The registry is uploaded only when S3 has none.
# Usage from ai-model/: sh ci/seed-s3.sh [bucket] [dataset-version], reads dataset/<dataset-version>/
set -eu
BUCKET=${1:-${BUCKET:-visign-staging-artifacts-121728644258}}
VERSION=${2:-keypoints-v2}
DATA="dataset/${VERSION}"
[ -d "$DATA" ] || { echo "$DATA not found"; exit 1; }
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-ap-southeast-2}

PYTHON=${PYTHON:-python}
for venv in .venv/Scripts/python.exe .venv/bin/python; do [ -x "$venv" ] && PYTHON=$venv; done
PYTHONUTF8=1 "$PYTHON" -m mlops.pipeline check-data --data-dir "$DATA" --report "reports/data/${VERSION}.json"

if aws s3api head-object --bucket "$BUCKET" --key "datasets/${VERSION}/data_report.json" >/dev/null 2>&1; then
  echo "datasets/${VERSION} already exists. Dataset versions are immutable, choose a new name."
  exit 1
fi
aws s3 sync "$DATA" "s3://${BUCKET}/datasets/${VERSION}" --exclude '*' --include '*.npz' --only-show-errors
# Uploaded last, so its presence means the version is complete.
aws s3 cp "reports/data/${VERSION}.json" "s3://${BUCKET}/datasets/${VERSION}/data_report.json" --only-show-errors

# Jenkins owns the registry after the first upload. Never overwrite it from a laptop.
if aws s3api head-object --bucket "$BUCKET" --key registry/registry.json >/dev/null 2>&1; then
  echo "registry already on S3, left unchanged"
elif [ -f registry/registry.json ]; then
  aws s3 sync registry "s3://${BUCKET}/registry" --exclude '*' --include 'registry.json' --include 'models/*' --only-show-errors
fi
echo "seeded s3://${BUCKET}/datasets/${VERSION}"
