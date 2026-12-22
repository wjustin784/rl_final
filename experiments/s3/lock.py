"""Append a record of the spec and code hashes before an experiment is run.

  python -m s3.lock "what is about to run, and which results have been seen so far"
"""
import datetime as dt
import hashlib
import json
import sys

from s3.h3a import BASE, HERE, LOCK, SPEC


def main():
    files = {p.name: p for p in [SPEC, *sorted(HERE.glob("*.py")), *sorted(HERE.glob("*.json"))]}
    files.update({f"{v}/{p.name}": p for v in ("v2", "v3") for p in [*sorted((HERE / v).glob("*.py")), *sorted((HERE / v).glob("*.json"))]})
    files.update({p: HERE.parent / p for p in ("harness.py", "human_likeness.py", "pools.py")})
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    (BASE / f"spec_at_lock_{sha[SPEC.name][:8]}.md").write_bytes(SPEC.read_bytes())
    rec = dict(time=dt.datetime.now().astimezone().isoformat(timespec="seconds"), note=sys.argv[1], sha256=sha)
    with open(LOCK, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec["time"], rec["note"], f"({len(sha)} files)")


if __name__ == "__main__":
    main()
