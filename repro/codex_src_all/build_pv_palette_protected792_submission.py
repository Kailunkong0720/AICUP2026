"""Build a conservative protected-core color-IR hotspot submission.

Only reads C:\\AICUP_太陽面板 and writes under D:\\codextaiyang.
The original top Claude-ranked candidate core is kept; the palette-DG model
reorders only the remaining pool, so the new model cannot demote the protected
high-confidence core.
"""
import os
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import copy, json
from pathlib import Path
import numpy as np

SOURCE=Path(__import__("codex_paths").AICUP)
OUT=Path(__import__("codex_paths").CODEX)
RESULTS=OUT/"results"
BASE=RESULTS/"submission_pv_palette_dg_candidate.json"
PRED=RESULTS/"preds_test_pv_palette_dg.json"
REASONS=SOURCE/"work"/"reasons_TC.json"
SUB_OUT=RESULTS/"submission_pv_palette_dg_protected792_pool1400.json"
SUMMARY=RESULTS/"pv_palette_dg_protected792_build.json"
PROTECT=792
POOL=1400
WEIGHT=0.25
EXPECTED=900

def rank01(x):
    x=np.asarray(x,dtype=np.float64)
    return np.argsort(np.argsort(x,kind="stable"),kind="stable")/max(len(x)-1,1)

def main():
    original=json.loads(BASE.read_text(encoding="utf-8"))
    sub=copy.deepcopy(original)
    rows=json.loads(PRED.read_text(encoding="utf-8"))
    reasons=json.loads(REASONS.read_text(encoding="utf-8"))
    keys=[(r["image"],int(r["base_object_index"])) for r in rows]
    if len(set(keys))!=len(keys): raise RuntimeError("duplicate scored panel IDs")
    if len(keys)!=16336: raise RuntimeError(f"unexpected scored-panel count {len(keys)}")
    claude=np.array([r["claude_mix_score"] for r in rows],dtype=np.float64)
    pdg=np.array([r["palette_dg_probability"] for r in rows],dtype=np.float64)
    combined=(1-WEIGHT)*rank01(claude)+WEIGHT*rank01(pdg)
    score={k:float(v) for k,v in zip(keys,combined)}
    color_keys={r["image"] for r in rows}
    old_hot={(k,i) for k in color_keys for i,o in enumerate(sub.get(k,[])) if o.get("label")=="hotspot"}
    target=len(old_hot)
    if target!=EXPECTED: raise RuntimeError(f"base color-hotspot quota is {target}, expected {EXPECTED}")
    fixed_unmatched={(k,i) for k in color_keys for i,o in enumerate(sub.get(k,[]))
                      if o.get("label")=="hotspot" and (k,i) not in score}
    remaining=target-len(fixed_unmatched)
    protect=min(PROTECT,remaining,len(keys))
    base_order=np.argsort(-claude,kind="stable")
    protected={keys[i] for i in base_order[:protect]}
    pool=min(POOL,len(keys))
    available=[i for i in base_order[protect:pool]]
    extra=remaining-protect
    if extra<0 or extra>len(available): raise RuntimeError("protected quota cannot be filled from pool")
    chosen=np.argsort(-combined[available],kind="stable")[:extra] if extra else np.zeros(0,dtype=int)
    selected=set(fixed_unmatched)|protected|{keys[available[int(j)]] for j in chosen}
    if len(selected)!=target: raise RuntimeError(f"selected {len(selected)} color hotspots, expected {target}")

    changes=0
    for k in color_keys:
        eo_key=k.replace("/IR/","/EO/")
        has_crack=any(o.get("label")=="crack" for o in sub.get(eo_key,[]))
        reason=reasons["hotspot_eo_crack" if has_crack else "hotspot_eo_ok"]
        for i,o in enumerate(sub.get(k,[])):
            pair=(k,i)
            if pair not in score: continue
            new_label="hotspot" if pair in selected else "solar_panel"
            if o.get("label")!=new_label: changes+=1
            o["label"]=new_label
            if new_label=="hotspot": o["reason"]=reason
            else: o.pop("reason",None)

    if list(sub)!=list(original): raise RuntimeError("image keys changed")
    for k,old_objs in original.items():
        if len(sub[k])!=len(old_objs): raise RuntimeError(f"object count changed: {k}")
        for i,old in enumerate(old_objs):
            new=sub[k][i]
            if new.get("points")!=old.get("points"): raise RuntimeError(f"geometry changed: {k}/{i}")
            if k not in color_keys and new!=old: raise RuntimeError(f"non-color prediction changed: {k}/{i}")
    got=sum(o.get("label")=="hotspot" for k in color_keys for o in sub[k])
    if got!=target: raise RuntimeError(f"hotspot quota mismatch {got}!={target}")
    SUB_OUT.write_text(json.dumps(sub,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    summary={"candidate":str(SUB_OUT),"base_candidate":str(BASE),"scored_color_panels":len(keys),
      "color_images":len(color_keys),"base_color_hotspots":target,"fixed_unmatched_hotspots":len(fixed_unmatched),
      "protected_claude_rank_core":protect,"reorder_pool_by_blend":pool,"blend_weights":{"claude_mix_rank":1-WEIGHT,"palette_dg_rank":WEIGHT},
      "candidate_color_hotspots":got,"color_label_changes_vs_base_candidate":changes,
      "non_color_predictions_and_all_polygon_geometry_preserved":True,
      "source_tree_read_only":str(SOURCE),
      "validation_note":"Protected-pool policy requires a leaderboard submission for target-label confirmation; TTA adaptation did not improve held-out folds."}
    SUMMARY.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__": main()




