"""Which result file holds each comparison set, for make_tables.py and plot_figs.py alike.

Emilia-Pipe and Melati were measured on the same recordings by scripts/compare_emilia.py in one file per set (the
newest run of the pipeline as it ships, else the one before). Emilia2-Pipe was run on the same recordings later and
measured by the same script into a file of its own; it is merged in at read time, so the earlier file is never
rewritten.
"""
import copy
import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
ORDER = {"vox": ("compare/voxconverse_rel.json", "compare/voxconverse_ft.json", "compare/voxconverse.json"),
         "pil": ("compare/pilot_nvrel4.json", "compare/pilot_nvrel2.json", "compare/pilot_nvwhisper3.json",
                 "compare/pilot_nvwhisper.json", "compare/pilot_rel.json", "compare/pilot_ft.json")}
EMILIA2 = {"vox": "compare/voxconverse_emilia2.json", "pil": "compare/pilot_emilia2.json"}
NV_META = ("recordings", "floor", "source_events")


def J(rel):
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


def with_emilia2(d, e2):
    """d with e2's pipelines, edges, non-verbal results and throughput added beside its own."""
    if not d or not e2:
        return d
    d = copy.deepcopy(d)
    d["pipelines"].update(e2["pipelines"])
    for key in ("edges_by_alignment", "throughput"):
        d.setdefault(key, {}).update(e2.get(key) or {})
    nv = e2.get("nonverbal") or {}
    d.setdefault("nonverbal", {}).update({k: v for k, v in nv.items() if k not in NV_META})
    d["emilia2_source_events"] = nv.get("source_events")
    d["emilia2_recordings"] = e2["recordings"]
    d["emilia2_input_hours"] = e2["input_hours"]
    return d


def compare_file(src):
    """The newest comparison of a set (vox, pil), with Emilia2-Pipe's measurement merged in once it exists."""
    d = next((J(r) for r in ORDER[src] if J(r)), None)
    return with_emilia2(d, J(EMILIA2[src]))
