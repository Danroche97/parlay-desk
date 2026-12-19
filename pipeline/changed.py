"""Exit 0 if the new data is worth committing: something real changed (lines, injuries,
weather, projections, verdicts), or the last data commit is 3+ hours old (so the app's
"updated" time stays fresh). Exit 1 otherwise, so frequent runs don't flood the history."""
import json
import subprocess
import sys
import time

NOISE = {"built", "props"}  # build time and "fetched Nh ago" change every run


def strip(d):
    return {k: v for k, v in d.items() if k not in NOISE} if isinstance(d, dict) else d


def main():
    try:
        old = json.loads(subprocess.check_output(["git", "show", "HEAD:data/slate.json"]))
    except Exception:
        return 0
    import os
    new = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "slate.json")))
    if strip(old) != strip(new):
        print("slate changed")
        return 0
    others = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/", ":!data/slate.json"]).returncode
    if others:
        print("other data changed")
        return 0
    last = int(subprocess.check_output(["git", "log", "-1", "--format=%ct", "--", "data/slate.json"]).strip() or 0)
    if time.time() - last >= 3 * 3600:
        print("refreshing the updated time")
        return 0
    print("nothing new")
    return 1


if __name__ == "__main__":
    sys.exit(main())
