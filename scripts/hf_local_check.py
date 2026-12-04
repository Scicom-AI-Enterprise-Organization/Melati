#!/usr/bin/env python3
"""A downloaded repo's large files against the Hub's own checksums: every LFS file under --dir is hashed (sha256) and
compared with what the Hub lists for it at --revision. A download that was interrupted and resumed can leave a file of
the right size and the wrong bytes, which a reader finds only at the page that is damaged. --delete removes the files
that differ, so the same download command fetches them again. Exits 1 while any differ.

    python scripts/hf_local_check.py --repo Scicom-intl/Melati --type dataset --revision main --dir $D/hf [--delete]
"""
import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", required=True)
ap.add_argument("--type", default="model", choices=("model", "dataset", "space"))
ap.add_argument("--revision", default="main")
ap.add_argument("--dir", type=Path, required=True, help="where the repo was downloaded (--local-dir)")
ap.add_argument("--delete", action="store_true", help="remove the files that differ")
a = ap.parse_args()
from huggingface_hub import HfApi  # noqa: E402

want = {f.path: f.lfs.sha256 for f in HfApi().list_repo_tree(a.repo, repo_type=a.type, revision=a.revision,
                                                             recursive=True, expand=True)
        if getattr(f, "lfs", None) and (a.dir / f.path).exists()}


def sha(path):
    h = hashlib.sha256()
    with open(a.dir / path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return path, h.hexdigest()


with ThreadPoolExecutor(32) as pool:
    bad = sorted(p for p, h in pool.map(sha, sorted(want)) if h != want[p])
print(f"[sha256] {len(want)} files of {a.repo} at {a.revision[:12]} under {a.dir}: {len(bad)} differ from the Hub's",
      flush=True)
for p in bad:
    print(f"  {p}" + (" (removed)" if a.delete else ""))
    if a.delete:
        (a.dir / p).unlink()
        for meta in (a.dir / ".cache" / "huggingface" / "download").rglob(Path(p).name + ".*"):
            meta.unlink()
sys.exit(1 if bad else 0)
