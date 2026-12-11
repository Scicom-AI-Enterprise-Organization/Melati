#!/usr/bin/env python3
"""Upload Melati's dataset folder to Hugging Face, resumably, and publish it once it reads back. RUNS ON THE BOX.

    python scripts/hf_dataset_upload.py --folder $MELATI_DATA/podcast/hf --repo Scicom-intl/Melati
    python scripts/hf_dataset_upload.py --repo Scicom-intl/Melati --public      # after check_hf_dataset.py --repo
    python scripts/hf_dataset_upload.py --folder ... --repo Scicom-intl/Melati --one-commit --message "..."
    python scripts/hf_dataset_upload.py --folder ... --repo Scicom-intl/Melati --one-commit --prune --message "..."

The repo is created private and stays private until --public: a half-uploaded dataset is never visible.
upload_large_folder keeps its progress in <folder>/.cache/huggingface, so a re-run after a failure sends only
what is missing. --one-commit replaces every file at once instead (upload_folder: the blobs go up first and one
commit swaps them in), for a re-pack whose shards change their columns: upload_large_folder commits in batches, and
a reader in between would meet old and new shards with two schemas. A failed --one-commit re-run sends only the blobs
the repo does not hold yet. --prune also removes, in that same commit, the shards and figures the repo holds and the
folder does not: a release smaller than the one it replaces (scripts/repack_release.py). They stay in the repo's
history, at the commit before.

--rate-mb N holds the upload to N megabytes a second, every thread together: the Xet and hf_transfer uploaders
(Rust, out of reach) are turned off, so every byte goes through Python's TLS sockets, whose writes are paced.
"""
import argparse
import os
import ssl
import threading
import time
from pathlib import Path


def throttle(rate: float, chunk: int = 1 << 16):
    """Every TLS write in this process at no more than `rate` bytes a second, all threads sharing one budget."""
    lock, due = threading.Lock(), [time.monotonic()]   # due: when the bytes reserved so far may all have gone
    sendall = ssl.SSLSocket.sendall

    def paced(self, data, flags=0):
        view = memoryview(data).cast("B")
        for i in range(0, len(view), chunk):
            part = view[i:i + chunk]
            with lock:
                now = time.monotonic()
                due[0] = max(due[0], now) + len(part) / rate
                wait = due[0] - now
            if wait > 0:
                time.sleep(wait)
            sendall(self, part, flags)
    ssl.SSLSocket.sendall = paced


ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--folder", type=Path, default=None)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--public", action="store_true", help="make the repo public (nothing is uploaded)")
ap.add_argument("--one-commit", action="store_true", help="every file in a single commit (a re-pack)")
ap.add_argument("--message", default=None, help="the commit message, with --one-commit")
ap.add_argument("--prune", action="store_true", help="with --one-commit: remove the repo's shards and figures not in the folder")
ap.add_argument("--only", nargs="+", default=None, help="send these patterns alone (README.md roundtrip/*): a part "
                "of the folder, the rest of the repo untouched")
ap.add_argument("--delete", nargs="+", default=None, help="with --one-commit: repo paths matching these go, unless sent")
ap.add_argument("--rate-mb", type=float, default=None, help="upload at no more than this many MB (10^6 bytes) a second")
args = ap.parse_args()
if args.rate_mb:
    os.environ["HF_HUB_DISABLE_XET"] = "1"              # read when huggingface_hub is imported, so before it
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    throttle(args.rate_mb * 1e6)
from huggingface_hub import HfApi  # noqa: E402

api = HfApi()
if args.public:
    api.update_repo_settings(args.repo, repo_type="dataset", private=False)
else:
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    patterns = args.only or ["README.md", "export_config.json", "stats.json", "figures/*.png", "data/*.parquet",
                             "conversations/*.parquet",   # the second configuration, where the folder has it
                             "roundtrip/*.parquet", "roundtrip/stats.json"]   # and the third
    if args.one_commit:
        api.upload_folder(repo_id=args.repo, folder_path=str(args.folder), repo_type="dataset",
                          allow_patterns=patterns, commit_message=args.message or "Re-pack every shard",
                          delete_patterns=(["data/*.parquet", "conversations/*.parquet", "figures/*.png"]
                                           if args.prune else []) + (args.delete or []) or None)
    else:
        api.upload_large_folder(repo_id=args.repo, folder_path=str(args.folder), repo_type="dataset",
                                allow_patterns=patterns, num_workers=args.workers, print_report_every=300)
info = api.dataset_info(args.repo, files_metadata=True)
files = [f for f in info.siblings if f.rfilename.startswith("data/")]
print(f"{args.repo}: private={info.private}, {len(files)} data files, "
      f"{sum(f.size or 0 for f in files) / 2 ** 30:.1f} GiB, {len(info.siblings)} files in all")
print("HF_UPLOAD_DONE")
