#!/usr/bin/env bash
# Put an earlier released model back on staging and record it in the S3 registry.
# Usage from ai-model/ (no arguments lists the versions):
#   bash ci/rollback.sh
#   bash ci/rollback.sh <version> "<reason>"
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-ap-southeast-2} PYTHONUTF8=1
ACCOUNT=121728644258
BUCKET=${BUCKET:-visign-staging-artifacts-$ACCOUNT}
IMAGE=${IMAGE:-$ACCOUNT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com/visign-model}
KUBE_CONTEXT=${KUBE_CONTEXT:-visign-staging}
PYTHON=${PYTHON:-python}
for venv in .venv/Scripts/python.exe .venv/bin/python; do [ -x "$venv" ] && PYTHON=$venv; done
k() { kubectl --context "$KUBE_CONTEXT" -n visign "$@"; }

DIR=reports/rollback   # relative path, so it works for aws.exe and python.exe on Windows too
rm -rf "$DIR"; mkdir -p "$DIR"
aws s3 cp "s3://$BUCKET/registry/registry.json" "$DIR/registry.json" --only-show-errors
if [ $# -lt 2 ]; then
  "$PYTHON" - "$DIR/registry.json" <<'EOF'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print("approved:", data["approved"])
for name, item in data["models"].items():
    print(f"{item['updated_at']}  {item['status']:<9} {name}  {item['reason']}")
EOF
  exit 0
fi
VERSION=$1; REASON=$2

for f in metadata.json gate_report.json; do
  aws s3 cp "s3://$BUCKET/registry/models/$VERSION/$f" "$DIR/models/$VERSION/$f" --only-show-errors
done
DIGEST=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('image_digest') or '')" \
  "$DIR/models/$VERSION/metadata.json" | tr -d '\r')
[ -n "$DIGEST" ] || { echo "$VERSION has no image digest, it was never built by Jenkins"; exit 1; }

"$PYTHON" -m mlops.pipeline registry rollback "$VERSION" --reason "$REASON" --registry-dir "$DIR"
k set image deployment/model-api "model-api=$IMAGE@$DIGEST"
k rollout status deployment/model-api --timeout=300s
k exec deployment/model-api -- python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/metadata').read().decode())"
aws s3 cp "$DIR/registry.json" "s3://$BUCKET/registry/registry.json" --only-show-errors
echo "rolled back to $VERSION"
