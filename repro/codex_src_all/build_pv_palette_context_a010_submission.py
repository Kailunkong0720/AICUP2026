"""Build a low-influence context-model probe, preserving the protected790 base."""
from pathlib import Path
import sys

ROOT = Path(__import__("codex_paths").CODEX)
sys.path.insert(0, str(ROOT / "src"))
import build_pv_palette_context_submission as builder

builder.BLEND_NEW_WEIGHT = 0.10
builder.SUB_OUT = builder.RESULTS / "submission_pv_palette_context_dg_a010_protected790_pool1400.json"
builder.PRED_OUT = builder.RESULTS / "preds_test_pv_palette_context_a010.json"
builder.BUILD_OUT = builder.RESULTS / "pv_palette_context_a010_submission_build.json"

if __name__ == "__main__":
    builder.main()
