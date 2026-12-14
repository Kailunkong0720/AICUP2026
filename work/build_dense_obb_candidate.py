# -*- coding: utf-8 -*-
"""Reproducibly replace the IR-gray dense modality with the completed OBB1024 branch.
No image-specific exceptions or manual polygon edits. Both branches are generated
by auto_chain.py and modality membership comes from auto-generated test_kinds.json.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "FINAL_submission_AUTO_OBBT_EOP.json"
DENSE_BRANCH = ROOT / "work" / "auto_obbt_d" / "a15_IJ.json"
KINDS = ROOT / "work" / "test_kinds.json"
OUT = ROOT / "codex_aicup_upload" / "submission_AUTO_OBBT_EOP_IRD1024.json"

base = json.loads(BASE.read_text(encoding="utf-8"))
dense = json.loads(DENSE_BRANCH.read_text(encoding="utf-8"))
kinds = json.loads(KINDS.read_text(encoding="utf-8"))
assert base.keys() == dense.keys() == kinds.keys(), "submission keys differ"
selected = [k for k, v in kinds.items() if v == "IRgray_dense"]
assert len(selected) == 75, f"expected 75 IRgray_dense images, got {len(selected)}"
out = dict(base)
for k in selected:
    out[k] = dense[k]

# Guard the intended scope and labels.
changed = [k for k in base if base[k] != out[k]]
assert set(changed).issubset(selected), "a non-dense modality changed"
counts = lambda d: {label: sum(o.get("label") == label for arr in d.values() for o in arr)
                    for label in ("solar_panel", "hotspot", "crack")}
assert counts(base)["hotspot"] == counts(out)["hotspot"], "hotspot labels changed"
assert counts(base)["crack"] == counts(out)["crack"], "crack labels changed"
OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
sha = hashlib.sha256(OUT.read_bytes()).hexdigest().upper()
print({"output": str(OUT), "sha256": sha, "dense_images": len(selected),
       "changed_images": len(changed), "changed_polygons": sum(len(base[k]) + len(out[k]) for k in changed),
       "labels_before": counts(base), "labels_after": counts(out),
       "bytes": OUT.stat().st_size})

