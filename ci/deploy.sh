#!/bin/sh
# Roll model-api to the new digest, smoke test it, and restore the old image on failure.
set -eu
SHARED=${SHARED:-/shared}
NS=${NAMESPACE:-visign}
VERSION=$(cat "$SHARED/version")
NEW="${REGISTRY}/${IMAGE}@$(tr -d '\r\n' < "$SHARED/digest")"
OLD=$(kubectl -n "$NS" get deployment/model-api -o jsonpath='{.spec.template.spec.containers[0].image}')

smoke() {
  # Pick a pod running the new image; an old pod may still be terminating.
  POD=$(kubectl -n "$NS" get pods -l app=model-api \
    -o jsonpath='{range .items[*]}{.metadata.name} {.spec.containers[0].image} {.status.phase}{"\n"}{end}' \
    | awk -v img="$NEW" '$2 == img && $3 == "Running" { print $1; exit }')
  [ -n "$POD" ] || { echo "no running pod for $NEW"; return 1; }
  kubectl -n "$NS" exec "$POD" -c model-api -- python -c '
import json, sys
from urllib import request
def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request("http://127.0.0.1:8000" + path, data, {"content-type": "application/json"})
    return json.load(request.urlopen(req, timeout=30))
meta = call("/metadata")
assert meta["model_version"] == sys.argv[1], meta
frame = {"pose": [[0.5, 0.5, 0.0]] * 25, "left_hand": [[0.4, 0.6, 0.0]] * 21,
         "right_hand": [[0.6, 0.6, 0.0]] * 21, "face": []}
out = call("/api/predict-keypoints", {"keypoints": [frame] * 30})
assert out["predictions"] and out["model_version"] == sys.argv[1], out
print("smoke ok", meta["model_version"])
' "$VERSION"
}

if kubectl -n "$NS" set image deployment/model-api "model-api=$NEW" \
  && kubectl -n "$NS" rollout status deployment/model-api --timeout=600s \
  && smoke; then
  echo "deployed $VERSION"
  exit 0
fi

echo "deploy failed, restoring $OLD"
kubectl -n "$NS" set image deployment/model-api "model-api=$OLD"
kubectl -n "$NS" rollout status deployment/model-api --timeout=600s || echo "restored image is not ready"
exit 1
