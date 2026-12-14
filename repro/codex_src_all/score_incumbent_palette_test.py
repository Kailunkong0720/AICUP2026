"""Re-score the old palette-DG ensemble without overwriting incumbent artifacts."""
from pathlib import Path
import sys

ROOT = Path(__import__("codex_paths").CODEX)
sys.path.insert(0, str(ROOT / "src"))
import build_pv_palette_submission as builder

builder.BASE = ROOT / "results" / "submission_pv_palette_dg_protected790_pool1400.json"
builder.PRED_OUT = ROOT / "results" / "preds_test_pv_palette_incumbent_oldmodel.json"
builder.SUB_OUT = ROOT / "results" / "submission_pv_palette_incumbent_oldmodel_rebuild.json"
builder.BUILD_OUT = ROOT / "results" / "pv_palette_incumbent_oldmodel_rescore_build.json"

if __name__ == "__main__":
    builder.main()
