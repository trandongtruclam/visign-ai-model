"""List the released models, or prepare a rollback for ci/deploy.sh.

    python ci/rollback_plan.py <registry>
    python ci/rollback_plan.py <registry> <version> "<reason>" <shared>

Needs only the standard library, so the Jenkins job starts without installing the training stack.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.registry import approved_digest, load_registry, read_metadata, rollback  # noqa: E402


def main(argv) -> int:
    root = Path(argv[0])
    data = load_registry(root)
    if len(argv) == 1:
        print("approved:", data["approved"])
        for name, item in data["models"].items():
            print(f"{item['updated_at']}  {item['status']:<9} {name}  {item['reason']}")
        return 0

    version, reason, shared = argv[1], argv[2].strip(), Path(argv[3])
    if not reason:
        raise SystemExit("REASON is required")
    if data["approved"] == version:
        raise SystemExit(f"{version} is already the approved model")
    if version not in data["models"]:
        raise SystemExit(f"unknown model version: {version}")
    digest = approved_digest(root, version)
    if not digest:
        raise SystemExit(f"{version} has no image digest, it was never built by Jenkins")
    rollback(root, version, reason)
    (shared / "version").write_text(version, encoding="utf-8")
    (shared / "digest").write_text(digest, encoding="utf-8")
    print(json.dumps({"restoring": version, "image_digest": digest, "commit": read_metadata(root, version).get("commit")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
