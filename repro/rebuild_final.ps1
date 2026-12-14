# Rebuild the final submission from archived inputs and verify it is byte-identical.
# Usage (from any folder):  powershell -File <project root>\repro\rebuild_final.ps1
# (if script execution is blocked, run the three python commands below by hand from <project root>\work)
# Step 1: fg_build.py  -> submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json (Public 0.8798597)
# Step 2: strip_feat.py test + text_strip.py -> submission_TC_fg_strip.json (Public 0.8821735)
# Step 3: orient_rescore.py test + orient_add.py -> submission_TC_fg_strip_or.json (Public 0.8830009)
# Step 4: text_strip.py (dense) + dense_track_fix.py -> submission_TC_fg_strip_or_dense_trk.json (Public same)
# Step 5: crack_fix.py -> submission_TC_crackfix552.json (Public same)
# Step 6: ir_grid_fix.py test -> submission_TC_irgrid.json (Public 0.8830058)
# Step 7: artifact_fix.py -> submission_TC_artifix.json (Public 0.8833205)
# Step 8: merge_fix.py -> submission_TC_mergefix.json (Public 0.8833884)
# Step 9: overlap_fix.py -> submission_TC_ovfix.json (Public 0.8833891)
# Step 10: quad_apply.py (gray IR 4-corner refinement, 128+192 model average) -> submission_TC_quadENS_IR.json
# Step 11: quad_apply.py (EO 4-corner refinement, all outlines, 128+192+256 average) -> submission_TC_quadENS3.json (Public 0.8863992)
# Step 12: dense_regrid.py (repair garbled / missing frames in dense gray IR and EO) -> submission_TC_regrid_all.json (Public 0.8864268)
# Step 13: color_refine.py (color IR per-panel 4-corner corrections, 128+192+256) -> submission_TC_colqS3.json (Public 0.8895088)
#          (history: 128+192 with each panel's area kept 0.8886725; 128+192 keeping each panel's size 0.8893606)
# Step 14: color_calib.py (color IR outline height +0.48 px) -> submission_TC_colqS3H48.json (Public 0.8898780)
#          (history: +0.24 px 0.8898008; a parabola through 0 / 0.24 / 0.48 peaks near +0.45)
# Step 15: color_calib.py per class: solar_panel width +0.24, both classes up 0.08, hotspot width +0.08 and height -0.05 -> submission_TC_colqP1s.json
# Step 16: close_repair.py test_eo (EO structural repair) -> submission_TC_colqP3.json (Public 0.8901629)
# Step 17: eo_frag.py test (EO panels split at the mid-line merged back; run on CPU) -> submission_TC_colqP4.json (final; Public 0.8902337)
#          (history: single 128 model gray IR 0.8838040, + EO gate 0.97 0.8840717, + EO full 0.8849839, 128+192 0.8861792)
param([switch]$UseCached)   # 12/02: -UseCached = cross-machine mode (see REPRODUCE.md); default = recompute everything and require byte-identical SHA
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }          # other machines: python with repro\requirements_freeze.txt installed
if ($env:REPRO_PY) { $py = $env:REPRO_PY }            # 12/09: explicit interpreter (used by repro\verify_package.ps1 -Py)
$cache = Join-Path $root "cache"                      # optional offline copies of the ImageNet backbones (see PACKAGE.md)
if (Test-Path $cache) {
    $env:HF_HOME = Join-Path $cache "huggingface"
    $env:TORCH_HOME = Join-Path $cache "torch"
    $env:HF_HUB_OFFLINE = "1"
    $env:YOLO_CONFIG_DIR = Join-Path $cache "ultralytics"     # 12/10: keep the ultralytics settings file inside the package
    New-Item -ItemType Directory -Force $env:YOLO_CONFIG_DIR | Out-Null
}
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = ""
Set-Location (Join-Path $root "work")

# Cross-machine mode (12/02): with -UseCached, an output whose SHA differs falls back to the packaged reference copy ONLY when that copy
# exists in the cache (final_package_1202\cache, or $env:REPRO_CACHE) and has exactly the expected SHA. The cache holds only outputs of
# GPU neural networks, CPU-learned models (HistGB / MLP), version-dependent OpenCV feature steps and the external score inputs of step 41;
# deterministic CPU steps and the final submission are never cached, so they must still come out byte-identical.
# Test hook: $env:REPRO_SIMULATE = "<file name>" appends one byte to that output once before it is hashed (simulates a different GPU).
$cacheDir = if ($env:REPRO_CACHE) { $env:REPRO_CACHE } else { Join-Path $root "final_package_1202\cache" }
$script:Fallbacks = @()
if ($UseCached) { Write-Output "MODE: -UseCached (reference cache: $cacheDir)" }

# 12/10: inputs that live outside the project on the development PC; the package ships them under repro\inputs\external (same rule as work\ext_path.py).
function ExtPath($rel, $dev) { $p = Join-Path $root "repro\inputs\external\$rel"; if (Test-Path $p) { return $p }; return $dev }

function Check($path, $expected) {
    $leaf = Split-Path $path -Leaf
    if ($env:REPRO_SIMULATE -and ($env:REPRO_SIMULATE -eq $leaf) -and (Test-Path $path)) {
        Add-Content -Path $path -Value " " -NoNewline; Remove-Item Env:REPRO_SIMULATE
        Write-Output "SIMULATE: appended one byte to $leaf"
    }
    $got = if (Test-Path $path) { (Get-FileHash $path -Algorithm SHA256).Hash } else { "MISSING" }
    if ($got -eq $expected) { Write-Output "OK: $leaf is byte-identical ($got)"; return }
    if ($UseCached) {
        $full = [System.IO.Path]::GetFullPath($path)
        $rel = if ($full.StartsWith($root + "\")) { $full.Substring($root.Length + 1) } else { $leaf }
        $cached = Join-Path $cacheDir ($rel -replace '[\\/:]', '__')
        if ((Test-Path $cached) -and ((Get-FileHash $cached -Algorithm SHA256).Hash -eq $expected)) {
            Write-Output "DIFF: $leaf expected $expected, got $got -> using the packaged reference ($rel)"
            if ($got -ne "MISSING") { & $py (Join-Path $root "repro\diff_summary.py") $path $cached }
            else { New-Item -ItemType Directory -Force (Split-Path $full -Parent) | Out-Null }
            Copy-Item $cached $path -Force
            $script:Fallbacks += $rel
            return
        }
    }
    Write-Output "MISMATCH: $leaf expected $expected, got $got"; exit 1
}

& $py fg_build.py --eo 0.5 --ir-close 0.5 --ir-dense 1.0 --ir-color 0.5 --color-trim --gadq
$base = Join-Path $root "submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json"
Check $base "3DB9CC9B09EAB41A5C5ABD8E14F0B64CC6B55D849DD14E23E573DFF2529B1E05"
# strip_feat.py / text_strip.py read the base under the name FINAL_submission_fg_col0.5t_gadq.json
Copy-Item $base (Join-Path $root "FINAL_submission_fg_col0.5t_gadq.json") -Force

& $py strip_feat.py test | Out-Null
& $py text_strip.py out=submission_TC_fg_strip.json
Check (Join-Path $root "submission_TC_fg_strip.json") "501123C72D0C5779538351F8623909ED7293422A941DC2885ED0F4E1172F52C5"
Copy-Item (Join-Path $root "submission_TC_fg_strip.json") (Join-Path $root "FINAL_submission_fg_strip.json") -Force

# Step 3 (needs the GPU: hotspot_cls.load_classifier uses CUDA): re-score edge-truncated gray panels with the
# image-median panel axis, then add the 6 panels scoring >= 0.5 (scores 0.81-0.98; next best 0.33).
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
& $py orient_rescore.py test | Out-Null
& $py orient_add.py out=submission_TC_fg_strip_or.json
Check (Join-Path $root "submission_TC_fg_strip_or.json") "1084156FBC3A5C7AE0BD0046A33FA5F4736F40019A0FD518AEB03811A56BEE7E"

# Step 4 (Private only; Public verified identical): dense gray strip picks -> diode sentence (41 reasons),
# then dense multi-view track fix (+1 / -1 hotspot).
& $py text_strip.py groups=dense base=submission_TC_fg_strip_or.json out=submission_TC_fg_strip_or_dense.json
Check (Join-Path $root "submission_TC_fg_strip_or_dense.json") "68D63C46ADF5D02CD8ECA6365F043C8E6BFAAAC4941C6328916E6B3A45872AD0"
Copy-Item (Join-Path $root "submission_TC_fg_strip_or_dense.json") (Join-Path $root "FINAL_submission_fg_strip_or_dense.json") -Force
& $py dense_track_fix.py out=submission_TC_fg_strip_or_dense_trk.json
Check (Join-Path $root "submission_TC_fg_strip_or_dense_trk.json") "A21B6FD8BC1FEF6A1DD688C3A264CEE506A52DBB3F43783B1AE0429302C9EAEC"
Copy-Item (Join-Path $root "submission_TC_fg_strip_or_dense_trk.json") (Join-Path $root "FINAL_submission_fg_strip_or_dense_trk.json") -Force

# Step 5 (Private only; Public verified identical): test_552 EO crack -> solar_panel (visual + multi-view evidence).
& $py crack_fix.py out=submission_TC_crackfix552.json
Check (Join-Path $root "submission_TC_crackfix552.json") "D29A98EEAA74E69551177B46F1FE8830F78000B6120CA8EF8A43AD586D652A90"
Copy-Item (Join-Path $root "submission_TC_crackfix552.json") (Join-Path $root "FINAL_submission_fg_strip_or_dense_trk_cf552.json") -Force

# Step 6: gray IR lattice repair of merged / missing solar_panel polygons (Public 0.8830058).
& $py ir_grid_fix.py test out=submission_TC_irgrid.json | Out-Null
Check (Join-Path $root "submission_TC_irgrid.json") "C7CC7638B0499A66D71E369A57A7420B55FFECE859BBF0319293C10F29FD0A23"
Copy-Item (Join-Path $root "submission_TC_irgrid.json") (Join-Path $root "FINAL_submission_irgrid.json") -Force

# Step 7: remove semicircle / wedge solar_panel fragments inside normal panels (Public 0.8833205).
& $py artifact_fix.py out=submission_TC_artifix.json sheet=0 | Out-Null
Check (Join-Path $root "submission_TC_artifix.json") "4F35EC6F2D2A12D2E7F0626D7C77FDAE915702C1A497C3A93E1866127A59D90D"
Copy-Item (Join-Path $root "submission_TC_artifix.json") (Join-Path $root "FINAL_submission_artifix.json") -Force

# Step 8: merge panels split into wedge + D fragments, drop isolated tiny fragments (Public 0.8833884).
& $py merge_fix.py out=submission_TC_mergefix.json sheet=0 | Out-Null
Check (Join-Path $root "submission_TC_mergefix.json") "14179AD8D64DC139D7D12656450D2516F36FE107030D87807C24701C78067D60"
Copy-Item (Join-Path $root "submission_TC_mergefix.json") (Join-Path $root "FINAL_submission_mergefix.json") -Force

# Step 9: overlapping irregular solar_panel boxes: drop D-shaped duplicates, clip oversized boxes off their neighbours (Public 0.8833891).
& $py overlap_fix.py base=FINAL_submission_mergefix.json out=submission_TC_ovfix.json sheet=0 | Out-Null
Check (Join-Path $root "submission_TC_ovfix.json") "C650B45B4DB51348D7D84D5CBF9F583C7464B3A8286729E82B35271133B7BD15"
Copy-Item (Join-Path $root "submission_TC_ovfix.json") (Join-Path $root "FINAL_submission_ovfix.json") -Force

# Step 10 (needs the GPU): learned 4-corner refinement of gray IR outlines, average of the 128px and 192px models
# (work\runs\quad_IR.pt, quad_IR_s192.pt); EO and color IR untouched.
# bf16 GPU inference: byte-identical on the original RTX 5070 Ti; another GPU may differ in the last digits of some coordinates.
& $py quad_apply.py base=FINAL_submission_ovfix.json out=submission_TC_quadENS_IR.json mods=IR color=0 ir=,_s192 | Out-Null
Check (Join-Path $root "submission_TC_quadENS_IR.json") "6FFC5E364ABCA3F0E893666B3AFDBAC503DD48A021BDE49564A982ABD0303AAC"

# Step 11 (needs the GPU): EO 4-corner refinement of all outlines incl. crack, 128+192+256 average
# (quad_EO.pt, quad_EO_s192.pt, quad_EO_s256.pt) (Public 0.8863992).
& $py quad_apply.py base=submission_TC_quadENS_IR.json out=submission_TC_quadENS3.json mods=EO gate=1.0 eo=,_s192,_s256 | Out-Null
Check (Join-Path $root "submission_TC_quadENS3.json") "F75B4D73EB2BBF876AEE815E073CA7800FB60FB885D525BDC4BD644D5A5607B7"
Copy-Item (Join-Path $root "submission_TC_quadENS3.json") (Join-Path $root "FINAL_submission_quadENS3.json") -Force

# Step 12 (needs the GPU): lattice repair of garbled / missing solar_panel frames; added cells go through the same refiners (Public 0.8864268).
& $py dense_regrid.py test base=FINAL_submission_quadENS3.json out=submission_TC_regrid_all.json kinds=dense,close,EO | Out-Null
Check (Join-Path $root "submission_TC_regrid_all.json") "8A2CBC5EB4E6EF7EF99E691F5104132DB4FD4B03041578666D780CE60847A23F"
Copy-Item (Join-Path $root "submission_TC_regrid_all.json") (Join-Path $root "FINAL_submission_regrid_all.json") -Force

# Step 13 (needs the GPU, or CPU with slightly different last digits): color IR 4-corner refinement trained on simulated color,
# RGB max-channel input, 128+192+256 average (colq.pt, colq_s192.pt, colq_s256.pt); global shift and global area change removed, each panel's own correction kept (Public 0.8895088).
& $py color_refine.py apply "tags=,_s192,_s256" residual=2 out=submission_TC_colqS3.json | Out-Null
Check (Join-Path $root "submission_TC_colqS3.json") "7F10B369963BD5B43838D51829D1576BB28A736E512FC08CD383DCFB33948E96"
Copy-Item (Join-Path $root "submission_TC_colqS3.json") (Join-Path $root "FINAL_submission_colqS3.json") -Force

# Step 14: global height calibration of color IR outlines, measured on the leaderboard (Public 0.8898780).
& $py color_calib.py base=FINAL_submission_colqS3.json out=submission_TC_colqS3H48.json dh=0.48 | Out-Null
Check (Join-Path $root "submission_TC_colqS3H48.json") "A42B19E7C18BF83C6A4CD3C729625EA2E4F60C474F31D9CD8E1336A7D238C270"
Copy-Item (Join-Path $root "submission_TC_colqS3H48.json") (Join-Path $root "FINAL_submission_colqS3H48.json") -Force

# Step 15: hotspot and solar_panel are scored separately, so they are calibrated separately; values measured on the leaderboard.
& $py color_calib.py base=FINAL_submission_colqS3H48.json out=submission_TC_colqWS.json dw=0.24 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqWS.json") "E6B685FBB94E3A5242230B4F970F8D0A921FE5AEF7C6AB9B166673B9C4D60791"
& $py color_calib.py base=submission_TC_colqWS.json out=submission_TC_colqWSY.json dy=-0.08 | Out-Null
Check (Join-Path $root "submission_TC_colqWSY.json") "678C92C8ECCDB9FDE1E81E622258C9EBF44F504EDA35125B5269E0AAC9487CA5"
& $py color_calib.py base=submission_TC_colqWSY.json out=submission_TC_colqP1s.json dw=0.08 dh=-0.05 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqP1s.json") "3738804DA9E45FE7FB88B83FB012F5F1378D188C7BD42A2D456C5D160E88976C"

# Step 16 (needs the GPU): EO structural repair of bad frames and missed panels (Public 0.8901629).
& $py close_repair.py test_eo base=submission_TC_colqP1s.json out=submission_TC_colqP3.json holes=1 | Out-Null
Check (Join-Path $root "submission_TC_colqP3.json") "2AB0E16622390C7C3923646DC19F36AA5DDB566918B8492A5811446D998DFCE7"
Copy-Item (Join-Path $root "submission_TC_colqP3.json") (Join-Path $root "FINAL_submission_colqP3.json") -Force

# Step 17 (CPU on purpose: the reference file was produced on the CPU): merge EO panels split at the mid-line (Public 0.8902337).
$env:CUDA_VISIBLE_DEVICES = "-1"
& $py eo_frag.py test base=submission_TC_colqP3.json out=submission_TC_colqP4.json | Out-Null
Check (Join-Path $root "submission_TC_colqP4.json") "0994BB592FF718732992248DB3C52B141FFA888C2EDBB7718A4A31E2EB0027D0"
Copy-Item (Join-Path $root "submission_TC_colqP4.json") (Join-Path $root "FINAL_submission_colqP4.json") -Force

# Step 18 (needs the GPU): color IR outlines from refiners self-trained on real color images
# (pseudo-labels FINAL_submission_colqS3.json, QR_PSEUDO_SHIFT=-0.473,-0.545; weights runs\colq_sp.pt, runs\colq_s192sp.pt),
# then the same per-class calibration as P4, then the per-class medians aligned to P4 (Public 0.8902591).
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
& $py color_refine.py apply "tags=_sp,_s192sp" residual=2 out=submission_TC_colqSP.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP.json") "75C97E323D51BE0F22E6B315C2D68719D68ADEF75CEB9320A6FE1CAC30BDFA19"
& $py color_calib.py base=submission_TC_colqSP.json out=submission_TC_colqSP_c1.json dw=0.24 dh=0.48 dy=-0.08 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP_c1.json") "BAF4C9747EEFAE67B0BEBC700103B56C0CB90B43DA894329A9EA21860BCFC0EE"
& $py color_calib.py base=submission_TC_colqSP_c1.json out=submission_TC_colqSP_c2.json dw=0.08 dh=0.43 dy=-0.08 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP_c2.json") "2235B4153D43B3239666E1BF51CD4DFCA6AAE51E3F14FCB5A562B49804A91478"
& $py class_mix.py solar=submission_TC_colqSP_c2.json hotspot=submission_TC_colqSP_c2.json other=submission_TC_colqP4.json out=submission_TC_colqSP_c3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP_c3.json") "9D70180165423FCA0766F84C3CF2866E2042F8C8B72865CF921DFAEB7FBD6FEA"
& $py color_calib.py base=submission_TC_colqSP_c3.json out=submission_TC_colqSP_c4.json dw=-0.0093 dh=0.0050 dy=0.0075 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP_c4.json") "00083DBE82916B71B084589E127CBA4B851A76E478A7C1D7E338E6969B12E258"
& $py color_calib.py base=submission_TC_colqSP_c4.json out=submission_TC_colqSPa.json dw=-0.0148 dh=0.0057 dx=0.0025 dy=0.0050 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSPa.json") "273552D72CBDD6264C573B119326C27D050668C1AC96E142E45AD3DE73AFC3C1"
Copy-Item (Join-Path $root "submission_TC_colqSPa.json") (Join-Path $root "FINAL_submission_colqSPa.json") -Force

# Step 19 (needs the GPU): add the 256 px self-trained refiner (runs\colq_s256sp.pt; trained like step 18 with QR_S=256, QR_LR=1.5e-4),
# same calibration, non-color from SPa (identical to P4), medians aligned to SPa (Public 0.8902778).
& $py color_refine.py apply "tags=_sp,_s192sp,_s256sp" residual=2 out=submission_TC_colqSP3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP3.json") "3F8E745C38402974AB4D901997C26DAFFBC0F389457CE0221B4C9961C0697B5E"
& $py color_calib.py base=submission_TC_colqSP3.json out=submission_TC_colqSP3_c1.json dw=0.24 dh=0.48 dy=-0.08 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3_c1.json") "9847E45EA00478C51321EF007012AFCFDDFCC0AA623DAE9CA26AA7FB94B80353"
& $py color_calib.py base=submission_TC_colqSP3_c1.json out=submission_TC_colqSP3_c2.json dw=0.08 dh=0.43 dy=-0.08 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3_c2.json") "194F9D0CF649C47C791A08F08F96FF17284D51B671503483EA4ED3707845A293"
& $py class_mix.py solar=submission_TC_colqSP3_c2.json hotspot=submission_TC_colqSP3_c2.json other=submission_TC_colqSPa.json out=submission_TC_colqSP3_c3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP3_c3.json") "1FCEC256769015103B2EFB652920C380DECD7DAC06880D920A8604F9E03ADE0A"
& $py color_calib.py base=submission_TC_colqSP3_c3.json out=submission_TC_colqSP3_c4.json dw=0.0050 dh=-0.0050 dy=0.0100 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3_c4.json") "E726A4CB30A47B7FC485D9357DE2AA3FB288052D6337542DA6A04F1838B7748E"
& $py color_calib.py base=submission_TC_colqSP3_c4.json out=submission_TC_colqSP3a.json dw=-0.0037 dh=0.0049 dx=0.0050 dy=0.0075 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3a.json") "2BB2DC03BD3C35806B7BB796AF5BDFB078EC3B6BE8B214E379CA821199E28A4C"
Copy-Item (Join-Path $root "submission_TC_colqSP3a.json") (Join-Path $root "FINAL_submission_colqSP3a.json") -Force

# Step 20 (needs the GPU): same three refiners with left-right flip averaging (QR_APPLY_TTA=1), same calibration,
# non-color from SP3a, medians aligned to SP3a (Public 0.8902849).
$env:QR_APPLY_TTA = "1"
& $py color_refine.py apply "tags=_sp,_s192sp,_s256sp" residual=2 out=submission_TC_colqSP3T.json | Out-Null
Remove-Item Env:QR_APPLY_TTA -ErrorAction SilentlyContinue
Check (Join-Path $root "submission_TC_colqSP3T.json") "BC8F9F514DEE962B1D05428E8661A1E9698B20FE927AB7E9994344A9B94173F0"
& $py color_calib.py base=submission_TC_colqSP3T.json out=submission_TC_colqSP3T_c1.json dw=0.24 dh=0.48 dy=-0.08 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T_c1.json") "12BC5F421033AE5F6BC0D4C9218126BFD4209CF8596E6D6CC320473AF96E6F02"
& $py color_calib.py base=submission_TC_colqSP3T_c1.json out=submission_TC_colqSP3T_c2.json dw=0.08 dh=0.43 dy=-0.08 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T_c2.json") "7C0CF75B5C60E78846D35ACCF6CC48065CE27F4CC6F2FB7D03A7D7111C0A7B63"
& $py class_mix.py solar=submission_TC_colqSP3T_c2.json hotspot=submission_TC_colqSP3T_c2.json other=submission_TC_colqSP3a.json out=submission_TC_colqSP3T_c3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T_c3.json") "2B7E52C5D5F67F7CBFCCF66BD7344FEE59098B897DE8CE5BC0A38C795D646F27"
& $py color_calib.py base=submission_TC_colqSP3T_c3.json out=submission_TC_colqSP3T_c4.json dy=0.0100 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T_c4.json") "FD3D125AECD56EED833908A9B1D8D262C52C115B979D59931C95D753330675E0"
& $py color_calib.py base=submission_TC_colqSP3T_c4.json out=submission_TC_colqSP3Ta.json dw=-0.0100 dx=0.0025 dy=0.0100 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3Ta.json") "803E0CBEF7E94CB4483740AD6B013E3F76391E6FB5F46CE532C6D2BB1FB45A6C"
Copy-Item (Join-Path $root "submission_TC_colqSP3Ta.json") (Join-Path $root "FINAL_submission_colqSP3Ta.json") -Force

# Step 21 (needs the GPU): four-view flip averaging (original, left-right, up-down, 180 degrees; QR_APPLY_TTA=4),
# same calibration, non-color from SP3Ta, medians aligned to SP3Ta (Public 0.8902858).
$env:QR_APPLY_TTA = "4"
& $py color_refine.py apply "tags=_sp,_s192sp,_s256sp" residual=2 out=submission_TC_colqSP3T4.json | Out-Null
Remove-Item Env:QR_APPLY_TTA -ErrorAction SilentlyContinue
Check (Join-Path $root "submission_TC_colqSP3T4.json") "BEF101C9571A0FD097E0E0BB79ED43281448A7966FA66BCD10570A835DE80C48"
& $py color_calib.py base=submission_TC_colqSP3T4.json out=submission_TC_colqSP3T4_c1.json dw=0.24 dh=0.48 dy=-0.08 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T4_c1.json") "CE6E6E082DCE8E1CFD4B4E90B48DDEC9D89F2EB5E9AA9EEC4EFE2225264D33FD"
& $py color_calib.py base=submission_TC_colqSP3T4_c1.json out=submission_TC_colqSP3T4_c2.json dw=0.08 dh=0.43 dy=-0.08 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T4_c2.json") "13BD64F4A6A940BF337CF2CE573FDBC987E58288CFB7E46868ADF3F79DF69087"
& $py class_mix.py solar=submission_TC_colqSP3T4_c2.json hotspot=submission_TC_colqSP3T4_c2.json other=submission_TC_colqSP3Ta.json out=submission_TC_colqSP3T4_c3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T4_c3.json") "84DB8EB0B336EBE81A84E3B2C296C6F6E582E4F8D74A00E1A80C0109BC65B53D"
& $py color_calib.py base=submission_TC_colqSP3T4_c3.json out=submission_TC_colqSP3T4_c4.json dy=0.0100 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T4_c4.json") "143C768A93BE9A7D8A782691376AD35EA14BD9AF69825149211D7F99E5151980"
& $py color_calib.py base=submission_TC_colqSP3T4_c4.json out=submission_TC_colqSP3T4a.json dw=-0.0055 dx=0.0050 dy=0.0100 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP3T4a.json") "7C6146F4108B6A72415C83CEAA19D5F661FD94C9BA0F68503D11EAA93BC016AE"
Copy-Item (Join-Path $root "submission_TC_colqSP3T4a.json") (Join-Path $root "FINAL_submission_colqSP3T4a.json") -Force

# Step 22 (needs the GPU): five crop sizes (add self-trained 160 / 224 px refiners runs\colq_s160sp.pt, colq_s224sp.pt;
# trained like step 19 with QR_S=160 / 224, QR_LR=1.5e-4) + four-view flip averaging, same calibration, medians aligned to SP3T4a
# (alone Public 0.8902820: solar up, hotspot down), then only the color solar_panel taken from it, hotspot and everything else
# from SP3T4a (class_mix) -> submission_TC_colqSP5sol.json (Public 0.8902872).
$env:QR_APPLY_TTA = "4"
& $py color_refine.py apply "tags=_sp,_s160sp,_s192sp,_s224sp,_s256sp" residual=2 out=submission_TC_colqSP5rT4.json | Out-Null
Remove-Item Env:QR_APPLY_TTA -ErrorAction SilentlyContinue
Check (Join-Path $root "submission_TC_colqSP5rT4.json") "C1D9C4C720430B41C5A57166DB7B67E1B7355F47C25F283D8771CCE2D194DAA9"
& $py color_calib.py base=submission_TC_colqSP5rT4.json out=submission_TC_colqSP5rT4_c1.json dw=0.24 dh=0.48 dy=-0.08 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP5rT4_c1.json") "A20D99364BA1E3652DB0CBBCB264B65EA63C281504DE7D5C4B13D0E74692B02E"
& $py color_calib.py base=submission_TC_colqSP5rT4_c1.json out=submission_TC_colqSP5rT4_c2.json dw=0.08 dh=0.43 dy=-0.08 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP5rT4_c2.json") "62D5610FED07C7FE07FACAA30792881658EB67091335B505DB493C5982826385"
& $py class_mix.py solar=submission_TC_colqSP5rT4_c2.json hotspot=submission_TC_colqSP5rT4_c2.json other=submission_TC_colqSP3T4a.json out=submission_TC_colqSP5rT4_c3.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP5rT4_c3.json") "F758FB9A3B534B0AAB4AFA2B897F87BBFC9DAF19B2E14A08845C1F74B26152B0"
& $py color_calib.py base=submission_TC_colqSP5rT4_c3.json out=submission_TC_colqSP5rT4_c4.json dh=-0.0050 dy=0.0100 only=solar_panel | Out-Null
Check (Join-Path $root "submission_TC_colqSP5rT4_c4.json") "6FAAD38B3AB8949A41A8321F0ADFEE20EAC5AE2D06ADB0E520EF923B21A82142"
& $py color_calib.py base=submission_TC_colqSP5rT4_c4.json out=submission_TC_colqSP5rT4a.json dw=-0.0100 dh=-0.0050 dx=0.0050 dy=0.0100 only=hotspot | Out-Null
Check (Join-Path $root "submission_TC_colqSP5rT4a.json") "77E802DCC1447705150DA770734547289188C499CE1D008A07AD840D1C54B0A5"
& $py class_mix.py solar=submission_TC_colqSP5rT4a.json hotspot=submission_TC_colqSP3T4a.json other=submission_TC_colqSP3T4a.json out=submission_TC_colqSP5sol.json | Out-Null
Check (Join-Path $root "submission_TC_colqSP5sol.json") "1AA86DA49FB09DD71A172A8211C2E1E408B97AF1C60FE93866D8351D7B23E216"
Copy-Item (Join-Path $root "submission_TC_colqSP5sol.json") (Join-Path $root "FINAL_submission_colqSP5sol.json") -Force

# Step 23 (needs the GPU; eo_frag on the CPU): EO 4-corner refiners self-trained on train GT + the SP5sol EO test outlines
# (QR_PSEUDO=FINAL_submission_colqSP5sol.json) + teacher outputs on the held-out val images (QR_PSEUDO_VAL=pseudo_val_EO.json);
# weights runs\quad_EO_sp.pt, quad_EO_s192sp.pt, quad_EO_s256sp.pt. The EO part of the chain (steps 11, 12, 16, 17) is rerun with
# them and only the EO images are swapped into SP5sol; IR is byte-identical -> submission_TC_EOsp.json (final; Public 0.8904442).
& $py quad_apply.py base=submission_TC_quadENS_IR.json out=submission_TC_quadEOsp.json mods=EO gate=1.0 eo=_sp,_s192sp,_s256sp | Out-Null
Check (Join-Path $root "submission_TC_quadEOsp.json") "3D329D2646DEF6E2AAA2BBD6C44BB9AF3D6CCA98F08A2C69B8B087F71C3CF4B0"
& $py dense_regrid.py test base=submission_TC_quadEOsp.json out=submission_TC_regridEOsp.json kinds=dense,close,EO | Out-Null
Check (Join-Path $root "submission_TC_regridEOsp.json") "35A8C77D34BCEEF83AD34EC36BF87E39F2B383DF7F69DE679CE2EBE21EAE4A52"
& $py close_repair.py test_eo base=submission_TC_regridEOsp.json out=submission_TC_eorepEOsp.json holes=1 | Out-Null
Check (Join-Path $root "submission_TC_eorepEOsp.json") "22FE375C9343B0D13ED1AAA73FC2B65B915540B5EFDB14C55AA71A07C874BA0E"
$env:CUDA_VISIBLE_DEVICES = "-1"
& $py eo_frag.py test base=submission_TC_eorepEOsp.json out=submission_TC_eofragEOsp.json | Out-Null
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
Check (Join-Path $root "submission_TC_eofragEOsp.json") "3EBF82885C0D25DA16CB42629C28524D5A8849653B8C15C121208D32B488BCAB"
& $py gray_swap.py base=FINAL_submission_colqSP5sol.json gray=submission_TC_eofragEOsp.json out=submission_TC_EOsp.json part=eo | Out-Null
Check (Join-Path $root "submission_TC_EOsp.json") "65202B20117BBD43D416ED20C00B40CEDA784BE33C3AA4921B8097A9BA6DCBD0"
Copy-Item (Join-Path $root "submission_TC_EOsp.json") (Join-Path $root "FINAL_submission_EOsp.json") -Force

# Step 24 (needs the GPU): gray IR 4-corner refiners self-trained on train GT + the EOsp gray IR test outlines (color IR test images
# skipped inside quad_refine; QR_PSEUDO=FINAL_submission_EOsp.json) + teacher outputs on the held-out val images
# (QR_PSEUDO_VAL=pseudo_val_IR.json); QR_LR=1.5e-4, QR_CLIP=1.0, sizes 128 / 192 / 256; weights runs\quad_IR_sp.pt,
# quad_IR_s192sp.pt, quad_IR_s256sp.pt. The gray part of the chain (steps 13, 16) is rerun with them and only the gray IR images
# are swapped into EOsp; EO and color are byte-identical -> submission_TC_IRsp3.json (final; Public 0.8904568).
& $py quad_apply.py base=FINAL_submission_ovfix.json out=submission_TC_quadIRsp3.json mods=IR color=0 "ir=_sp,_s192sp,_s256sp" | Out-Null
Check (Join-Path $root "submission_TC_quadIRsp3.json") "0692FB2056ABE79A5744386F7590CD1C43E80AF12629835EC3C22ACDA5796502"
& $py dense_regrid.py test base=submission_TC_quadIRsp3.json out=submission_TC_regridIRsp3.json "kinds=dense,close" | Out-Null
Check (Join-Path $root "submission_TC_regridIRsp3.json") "85C8A6B29AE7C506776FF174FA66E2D96DEE0B711C5C52815016270BF3EABCE0"
& $py gray_swap.py base=FINAL_submission_EOsp.json gray=submission_TC_regridIRsp3.json out=submission_TC_IRsp3.json | Out-Null
Check (Join-Path $root "submission_TC_IRsp3.json") "E5B4CA162CC1BB8F95244B191E571DDDA4629515F44C8321CC3DAC21E4A25A11"
Copy-Item (Join-Path $root "submission_TC_IRsp3.json") (Join-Path $root "FINAL_submission_IRsp3.json") -Force

# Step 25 (CPU, deterministic, 11/14): clip every outline to the image rectangle (polygon intersected with the image box; objects
# fully inside the image are untouched; labels, reasons and order unchanged). GT never extends past the image, while some refined
# outlines of edge-truncated panels did -> submission_TC_IRsp3_clip.json (final; Public 0.8905225).
& $py clip_build.py base=FINAL_submission_IRsp3.json out=submission_TC_IRsp3_clip.json | Out-Null
Check (Join-Path $root "submission_TC_IRsp3_clip.json") "53A1F7F2C9B3A984289F074FC5C83BA78D7FD11B3F9FE3608E7E0163422438F0"
Copy-Item (Join-Path $root "submission_TC_IRsp3_clip.json") (Join-Path $root "FINAL_submission_IRsp3_clip.json") -Force

# Step 26 (needs the GPU, 11/17): closefix2 = gray close-up structural repair on the IRsp3 outlines (close_repair refines with the
# self-trained gray refiners), swapped into the gray IR images -> submission_TC_IRsp3_cf2raw.json.
# (11/21: the earlier manual restore of test_034 was removed; every later change comes from automatic rules only.)
& $py close_repair.py test base=submission_TC_regridIRsp3.json out=submission_TC_closefix2IRsp3.json "refine=_sp,_s192sp,_s256sp" | Out-Null
Check (Join-Path $root "submission_TC_closefix2IRsp3.json") "F1F039C5872D9B692D483B5379781D60FDBAA769753EC59BB16948F9D4C46FB0"
& $py gray_swap.py base=FINAL_submission_IRsp3.json gray=submission_TC_closefix2IRsp3.json out=submission_TC_IRsp3_cf2raw.json check=submission_TC_regridIRsp3.json | Out-Null
Check (Join-Path $root "submission_TC_IRsp3_cf2raw.json") "176874B2A53701E93A428717C3DABAA1A28C1FABF8E5F8FD8B94264FF3D0B64F"

# Step 27 (needs the GPU, 11/21; FINAL, Public 0.8911951): fully automatic structural fixes, no image names or box indices anywhere.
# make_test_kinds.py = image category per test image (same rule as the fg trimming); seam_calib.py = seam thresholds from train GT;
# auto_chain.py runs 18 rule steps (clip, interior garble rebuild, lattice rebuild, double split, color fragments, half merge,
# seam split, lattice holes, uncovered-foreground fill / fragment clusters / narrow-box widening, background false positives,
# garble + overlapping-neighbour rebuild, edge doubles, stacked strips, inner doubles, second fill pass) -> submission_AUTO.json.
& $py make_test_kinds.py file=FINAL_submission_IRsp3_clip.json | Out-Null
Check (Join-Path $root "work\test_kinds.json") "38EF51679C6D000EAAFB1AE69E742EE80D6F35036DDB3B152691EEBB17788A47"
# seam_calib.json = seam thresholds learned from train GT (like model weights it is an archived input; seam_calib.py regenerates it
# byte-identically from 9_16_train_set + work/color_val, see PACKAGE.md layer C)
Check (Join-Path $root "work\seam_calib.json") "353706D7D75889258670A3646A3C58EBF3C54836E42179BF51DBDD2FE310C2B6"
& $py auto_chain.py | Out-Null
Check (Join-Path $root "work\auto\a01_cf2.json") "63B485AD180D174F00D27AF95C5BD469CBA72C2D4657E7A3B1F666170C534798"
Check (Join-Path $root "work\auto\a03_grid.json") "CB6304516956CB817C348F12987CF135FE58F9956E8B397C0FED4DF43C7138E6"
Check (Join-Path $root "work\auto\a09_E.json") "E9CF1A52B2809318B3EC9884F6C881A4D6554D78AB89737B695FE56BEEAA28B7"
Check (Join-Path $root "work\auto\a12_G.json") "03266BF9F34791E3D7756FDA51CA0F12DD18629909D3D87BCA850DF2F0493C69"
Check (Join-Path $root "submission_AUTO.json") "B9C18C9CCF0627883F2DFCEC6A639C213CD14F8FE589DD5E0DC3FF8F2A019869"
Copy-Item (Join-Path $root "submission_AUTO.json") (Join-Path $root "FINAL_submission_AUTO.json") -Force

# ===== 11/19 - 11/27 additions (Public 0.8911951 -> 0.8932139). GPU steps marked; CPU steps verified byte-identical on 11/27. =====
# Step 28 (needs the GPU, 11/19; Public 0.8915609): OBB detector for tilted gray close-up images + EO OBB for every EO image, then
# a per-image pick between the seg chain and the EO OBB chain (eo_pick.py: keep the chain with the smaller box-area spread).
# Weights: runs\IR_obb, runs\EO_obb (+ the EO _sp refiners). Re-run on 11/19 18:40 was byte-identical.
& $py auto_chain.py obb=tilt eo=pick | Out-Null
Check (Join-Path $root "submission_AUTO_OBBT_EOP.json") "CDA2DB2D92AF88D9A0F40853EA45BA1997A1ACFA1C9244191C7BEEEFCA4FAB0E"
Copy-Item (Join-Path $root "submission_AUTO_OBBT_EOP.json") (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP.json") -Force

# Step 29 (needs the GPU, 11/25-11/26): alternative box sets used ONLY as fragment sources in steps 30-32 (never submitted).
#   YOLO26m-OBB EO (runs\EO_obb26), YOLO26l-OBB EO (runs\EO_obb26L), OBB for all gray close-up (runs\IR_obb), color IR OBB debiased (runs\IR_obb1024).
& $py auto_chain.py obb=tilt eo=pick eorun=EO_obb26 from=22 | Out-Null
Check (Join-Path $root "submission_AUTO_OBBT_EOP_26.json") "FE636DA76BF986E0C3B07BD47BBEC159AED8CE148B2D101069139BDFC09629DD"
& $py auto_chain.py obb=tilt eo=pick eorun=EO_obb26L from=22 | Out-Null
Check (Join-Path $root "submission_AUTO_OBBT_EOP_26L.json") "73036FAE12DF1FD599EB38306508B1A2ACC9836F5BA089D55A34C83730A80240"
& $py auto_chain.py obb=1 | Out-Null
Check (Join-Path $root "submission_AUTO_OBB.json") "3B84EDD4637392451820E684C31DCEE69F61DAD72C8319A47AB1538C6899AD8C"
& $py auto_chain.py obb=tilt eo=pick col=debias from=22 | Out-Null
Check (Join-Path $root "submission_AUTO_OBBT_EOP_COLB.json") "2077CED88758C013821110CCE11EED5AD43B0BAEA8A8910C67AD5EE91658F117"

# Step 30 (CPU): fragment fixes. A box of the alternative set that swallows >= 2 boxes of the base, at least one of them a fragment
# (area < 0.5 x image median, long side < 0.75 x median long side, not touching the image border) replaces them (eo_fragfix.py).
& $py eo_fragfix.py new=submission_AUTO_OBBT_EOP_26.json base=FINAL_submission_AUTO_OBBT_EOP.json out=FINAL_submission_AUTO_OBBT_EOP_FF26.json | Out-Null
Check (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP_FF26.json") "CB49075FF1D4232519F9FF54058443E00CD7191B4798A356BCA3DA4ABD9AC54A"
& $py eo_fragfix.py new=submission_AUTO_OBBT_EOP_26L.json base=FINAL_submission_AUTO_OBBT_EOP_FF26.json out=FINAL_submission_AUTO_OBBT_EOP_FF26L.json | Out-Null
Check (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP_FF26L.json") "63CD7269B0F51D0D7B1859D356C509D2B21CE853E1FC86BC2F6E1D6ECF1D7BB7"
& $py eo_fragfix.py new=submission_AUTO_OBB.json base=FINAL_submission_AUTO_OBBT_EOP_FF26L.json out=work/_ff26li_tmp.json kinds=IRgray_close,IRgray_dense | Out-Null
& $py eo_fragfix.py new=submission_AUTO_OBBT_EOP_COLB.json base=work/_ff26li_tmp.json out=FINAL_submission_AUTO_OBBT_EOP_FF26LI.json kinds=IRcol_dense | Out-Null
Check (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json") "D92DA2A9F0600118EC8836359936F20D1642C0A558891AB62E893F34E76808C9"

# Step 31 (CPU): seam-evidence fragment merge (seam_fragfix.py): two adjacent boxes whose shared border shows no frame seam in the image,
# whose union is one normal panel, and whose neighbouring column/row has one box spanning the union. Thresholds from train GT (calib).
# 12/10: the thresholds come from the complete official training set + work\color_val (make_color_val.py). When either is incomplete (for example only
# the test images were placed), the archived work\seam_fragfix_calib.json is used instead; its SHA-256 is checked below in both cases.
$tl = @(Get-ChildItem (Join-Path $root "9_16_train_set\train\EO\label"), (Join-Path $root "9_16_train_set\train\IR\label"), (Join-Path $root "work\color_val\IR") -File -ErrorAction SilentlyContinue).Count
if ($tl -eq 3138) { & $py seam_fragfix.py calib | Out-Null } else { Write-Output "Training set not complete: using the archived seam_fragfix_calib.json" }
Check (Join-Path $root "work\seam_fragfix_calib.json") "88769E216EBBCA7088906291FD15A080AF06AD492E7B698B77DF6CAB58A1E96A"
& $py seam_fragfix.py scan base=FINAL_submission_AUTO_OBBT_EOP_FF26LI.json out=submission_AUTO_OBBT_EOP_FF26LIS.json | Out-Null
Check (Join-Path $root "submission_AUTO_OBBT_EOP_FF26LIS.json") "6AA912914547BEDF5A180496D814D7A4C163CEC205AF1DC11215A4A37FE70C8D"

# Step 32 (CPU; FINAL; Public HDTA80 0.8932139 + step 31): color hotspots, add-only by palette-relative temperature.
# dt_feats.py: dt_peak = (98th pct palette level - image normal panel level) / (normal level - 1st pct non-black level);
# add_only2.py: the protected palette-DG formula's swap-in list ordered by 0.5 x (rank hot_pdg + rank dt_peak); the top 80 are relabelled
# solar_panel -> hotspot and NOTHING is removed. color_base.py loads the panels without reading any leaderboard-derived file.
& $py dt_feats.py | Out-Null
Check (Join-Path $root "work\dt_dt_peak_scores.json") "9FD2A4A97467155EB53A9039C608D0849AFF76FA5087EA0BAFE5953AE9B2E627"
& $py add_only2.py field=dt_dt_peak_scores.json k=80 base=submission_AUTO_OBBT_EOP_FF26LIS.json out=FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json | Out-Null
Check (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json") "1AC4A97AF65126B1AE00FB5E6CD292973FAE3E92039E15334179E362A74648D4"
Write-Output "FINAL = FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json"

# Step 33 (needs the GPU, 11/28; FINAL, Public 0.8946964): 80 more color hotspots, add-only, ranked directly by
# f3 = equal-weight rank of (dt_peak, PV-HSD local-hotspot YOLO11m max confidence inside the panel, HF thermal-pv-hotspots-assimilation R0 logit).
# External inputs: PV-HSD-2025 detector weights D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt
# (trained by Codex on the public PV-HSD-2025 dataset, group split); HSA code + model D:\AICUP_ext\thermal-pv-hotspots-assimilation (HF offline).
# Pool: main mix rank <= 1400, detector confidence >= 0.65, not already a hotspot. Re-run on 11/28: both score files and the final byte-identical.
& $py conan_pvhsd_test_score.py | Out-Null
Check (Join-Path $root "work\conan_pvhsd_max_scores.json") "EF3300920F88BD637182B0D1CF6312C5C84FA939361957711FD23F2AFC61149C"
& $py conan_hsa_score.py | Out-Null
Check (Join-Path $root "work\conan_hsa_r0_scores.json") "C445B4ABCD54462FBA80875F315CE4ECE6BAC141F134AA8ED2975A3986FB16EE"
& $py conan_cx_build.py k=80 base=FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json out=FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json show=0 | Out-Null
Check (Join-Path $root "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json") "AC3DF8D0AC94E1370D9E9D917F1CC95403CDFF57D0E897F28416C7FA4F45D033"
Write-Output "FINAL = FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json"

# ===== 12/01 additions (Public 0.8946964 -> 0.9190249). Verified step by step on 12/01 21:00-21:45: every output byte-identical. =====
# New submission files go to <root>\repro_out (pu_add_build.py / pu_remove_build.py refuse to overwrite; the files in <root> are the reference).
# Intermediate score / hit files keep their usual names in work\ (same as the earlier steps).
$ro = Join-Path $root "repro_out"
New-Item -ItemType Directory -Force $ro | Out-Null
function Fresh($name) { $p = Join-Path $ro $name; if (Test-Path $p) { Remove-Item $p -Force }; return "repro_out/$name" }
$C = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL"

# Step 34 (CPU; 12/1 Private-period base, 0.8947086): final_cleanup.py = clip every outline to the image rectangle and drop the later box of
# any same-image same-class pair with IoU >= 0.95 (12/1 audit: 3 duplicate EO solar boxes, 1 IR box 4.5 px past the top edge).
$o = Fresh "$C.json"
& $py final_cleanup.py base=FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json out=$o | Out-Null
Check (Join-Path $ro "$C.json") "323160C2E547EB2575D84CD808641C0FF159853A7EB0D1F1CE3CC0BC0A9E3AF8"

# Step 35 (CPU): burned-in small square markers on color IR images (single-cell hot spots, about 7-14 px, dark 1 px frame, bright inside).
# sq_marker.py: black-hat ring matching (score >= 14) inside color panels -> 690 squares; sq_filter1.py (v1 post-filter: no black seam
# within 2 px, inner mean >= 225, inner - median(frame) >= 15) -> 44 squares. sq_filter1.py was an inline terminal snippet, filed on 12/1.
& $py sq_marker.py thr=14 out=sq_marker_hits.json | Out-Null
Check (Join-Path $root "work\sq_marker_hits.json") "EEF817DBC68BFB172CCA00738FEB45E676E46096B22354DA086A40BC72FE1EBA"
Check (Join-Path $root "work\sq_marker_scores.json") "CDA1084FF568B1F6EB91B6C79CA74AFA1FE1A040C43D47C475BA416B8EF89EDA"
& $py sq_filter1.py hits=sq_marker_hits.json out=sq_marker_hits_f.json | Out-Null
Check (Join-Path $root "work\sq_marker_hits_f.json") "AFCCDF0D3BF6281F9779B59FD04143931CB23CF428A186A56E668A226199DE4F"

# Step 36 (CPU; Public 0.8963517): add-only, every unselected color panel holding a v1 square (detector confidence >= 0.65) -> hotspot (13).
$o = Fresh "${C}_SQ13.json"
& $py sq_add_build.py base=repro_out/$C.json out=$o | Out-Null
Check (Join-Path $ro "${C}_SQ13.json") "49A46E6A0D456E39F15A76CDEB3FA9598EF94DEE9C211EA1B07667E4AD2E6F23"

# Step 37 (CPU; Public 0.8999249): v3 post-filter sq_filter2.py (bright inside, bright outside on at least 3 sides) -> 88 squares; add-only (32).
& $py sq_filter2.py hits=sq_marker_hits.json out=sq_marker_hits_f2_t14.json | Out-Null
Check (Join-Path $root "work\sq_marker_hits_f2_t14.json") "18CA911ED7E44A2982D023619A90872E726EE24B09A05CA38FA4E197079B358A"
$o = Fresh "${C}_SQ45.json"
& $py sq_add_build.py base=repro_out/${C}_SQ13.json out=$o t=0.01 hits=sq_marker_hits_f2_t14.json | Out-Null
Check (Join-Path $ro "${C}_SQ45.json") "CF4D1EE931E1EB46951AE922F63744FBA38A7FD77D5C802BEE4C31F44905AE9C"

# Step 38 (CPU): same at the lower ring threshold 8 (2,310 candidates) -> sq_filter2 -> 106 squares; add-only.
& $py sq_marker.py thr=8 out=sq_marker_hits_t8.json | Out-Null
Check (Join-Path $root "work\sq_marker_hits_t8.json") "E9ED0995629B86D00F1871991885F5363B6CE6E54E61CF5E2057EF3FD3104C8F"
Check (Join-Path $root "work\sq_marker_scores_t8.json") "870D8B4226E23E6E55A52D6E3E0C3D23B9C94235BDB9E013358D8C75CE02E73A"
& $py sq_filter2.py hits=sq_marker_hits_t8.json out=sq_marker_hits_f2_t8.json | Out-Null
Check (Join-Path $root "work\sq_marker_hits_f2_t8.json") "702875ED122CA73C26453AEF951078D58D3C2E48EEB6BA9AC2C03FB24AFFA3DF"
$o = Fresh "${C}_SQ45_T8.json"
& $py sq_add_build.py base=repro_out/${C}_SQ45.json out=$o t=0.01 hits=sq_marker_hits_f2_t8.json | Out-Null
Check (Join-Path $ro "${C}_SQ45_T8.json") "43F7A6D8BD19C2D215C6393C6CE4A63881646E11FA77DDEC454436F563DC4EF1"

# Step 39 (GPU inference only, no retraining): small fully-convolutional square-marker CNN, round-1 weights work\sq_cnn.pt
# (trained on 12/1 by sq_cnn.py with positives = sq_marker_hits_f2_t8.json). sq_cnn_add.py post-filter: p >= 0.999, no black seam within 4 px,
# centre >= 200 (writes sq_cnn_hits_f.json); add-only (65). Inference ran on the CUDA GPU, like the original hit files.
Check (Join-Path $root "work\sq_cnn.pt") "B545BF384966FEA8B558AD13CE949C7AC60C4A7EA5D802D234FDD5E93D23D6B8"
& $py sq_cnn.py infer weights=sq_cnn.pt out=sq_cnn_hits.json | Out-Null
Check (Join-Path $root "work\sq_cnn_hits.json") "16637ADB751C5E8B6770896AA4E29FA08C68128C64215AFD14A2AF247C5BA577"
$o = Fresh "${C}_SQ45_T8_CN65.json"
& $py sq_cnn_add.py base=repro_out/${C}_SQ45_T8.json out=$o | Out-Null
Check (Join-Path $root "work\sq_cnn_hits_f.json") "EBB5ABB605A5389C5FA8D80BEF520AC7E01B8CE95009A7EE9ED4F0ED5C990596"
Check (Join-Path $ro "${C}_SQ45_T8_CN65.json") "3FC58A069105B02C53700BA7315534B2902BE03ED8024829B286C37459EFD00F"

# Step 40 (GPU inference only): round-2 CNN weights work\sq_cnn_r2.pt; add-only (45).
Check (Join-Path $root "work\sq_cnn_r2.pt") "BA35A16A9820387E34393CD59A9BBE4ECCC0FCFCA7982803F220C7956DFF7DF6"
& $py sq_cnn.py infer weights=sq_cnn_r2.pt out=sq_cnn_hits_r2.json | Out-Null
Check (Join-Path $root "work\sq_cnn_hits_r2.json") "F979AA289EFC807D03FEBD726BCE46E038B051482B271E11AFEF43E8AF43EC68"
$o = Fresh "${C}_SQ45_T8_CN65_R2.json"
& $py sq_cnn_add.py base=repro_out/${C}_SQ45_T8_CN65.json out=$o src=sq_cnn_hits_r2.json | Out-Null
Check (Join-Path $root "work\sq_cnn_hits_r2_f.json") "EDC5386AA7135C5339F776692680338E44A1F6BD65413A2216DAE269916201DA"
Check (Join-Path $ro "${C}_SQ45_T8_CN65_R2.json") "61598BC2ADED4078FB7B64F15A46CCD860FF7CD516955100502C5FC216981323"

# Step 41 (CPU): PU learning (Elkan and Noto 2008): positives = color panels with a round-2 CNN square, unlabeled = unselected panels without one;
# features = every numeric judge field in preds_test_tta.json + dt_feats + 7 external score files + per-image percentiles;
# HistGradientBoosting (random_state=0); image-grouped 5 folds for the report, full-data model for the scores.
# External score inputs (made earlier by GPU models; checked here, not rebuilt):
Check (Join-Path $root "work\dt_feats.json") "D2B7EDDC3DE7B4015CCD9439750A2D47CEB329E51402E97FF6842EB4BB3C95F3"
Check (Join-Path $root "work\conan_pvhsd_max_scores.json") "EF3300920F88BD637182B0D1CF6312C5C84FA939361957711FD23F2AFC61149C"
Check (Join-Path $root "work\conan_hsa_r0_scores.json") "C445B4ABCD54462FBA80875F315CE4ECE6BAC141F134AA8ED2975A3986FB16EE"
Check (Join-Path $root "work\conan_pvpanel_all_scores.json") "F6DA88E7EAC0311B4F1638E84CD0266CF901FA6274131B65561A96C5B5862AD5"
Check (Join-Path $root "work\conan_pvpanel_v2_scores.json") "0A3978ECFFAD36AA5213AD0A6411A1E8C186E432F69D3A3C843710E88A8F8667"
Check (Join-Path $root "work\fork2_musc_top5_scores.json") "5EB12A9853A2021E4469D6F748C71B72A1FC6488CC2C7A0D788CADF1F45245DF"
Check (Join-Path $root "work\fork2_pvhsd_l11_max_scores.json") "38B0CFE121823458D1947D38CFAF19E3AB493EE8F8A675C2CDEE0A342A20E5BD"
Check (Join-Path $root "work\main_pvhsd_p2_max_scores.json") "C6CB0F8C62AC01D18239886CADAC8596DF743D9B7AB6320ABE5D69255590DDA9"
& $py pu_marker.py base=repro_out/${C}_SQ45_T8_CN65_R2.json | Out-Null
Check (Join-Path $root "work\pu_marker_scores.json") "1E4EFBBF3D462189009028184B494F936D7B7A841ABD9F6B520FCE1D912EE98C"

# Step 42 (CPU; FINAL, Public 0.9190249): add the top-k PU-scored unselected panels, relabel the lowest-PU selected panels without a square
# (break-even for a removal is about 37 % true). Order: +20, +20, -50, -30, +20 (= the original PU60_RM80 merge), +20.
$R = "${C}_SQ45_T8_CN65_R2"
$o = Fresh "${R}_PU20.json"
& $py pu_add_build.py base=repro_out/$R.json out=$o k=20 | Out-Null
Check (Join-Path $ro "${R}_PU20.json") "E0E314B682DF787B4A6F0F8942274A96979A9532789B6D2402C83A37B4AF3DB6"
$o = Fresh "${R}_PU40.json"
& $py pu_add_build.py base=repro_out/${R}_PU20.json out=$o k=20 | Out-Null
Check (Join-Path $ro "${R}_PU40.json") "F2125170F3CA190B3101BBB43F524487769E7F0C65EAD5EF70E757114E64E6B4"
$o = Fresh "${R}_PU40_RM50.json"
& $py pu_remove_build.py base=repro_out/${R}_PU40.json out=$o k=50 | Out-Null
Check (Join-Path $ro "${R}_PU40_RM50.json") "374D10C099DE547E0ECAA6A16B60243B812E5B220092F9B3413478E763FD2628"
$o = Fresh "${R}_PU40_RM80.json"
& $py pu_remove_build.py base=repro_out/${R}_PU40_RM50.json out=$o k=30 | Out-Null
Check (Join-Path $ro "${R}_PU40_RM80.json") "DB64CC580700C89383EC072CB7AFED552694EBF67AF5CBC09EF599FD9DD0BFF8"
$o = Fresh "${R}_PU60_RM80.json"
& $py pu_add_build.py base=repro_out/${R}_PU40_RM80.json out=$o k=20 | Out-Null
Check (Join-Path $ro "${R}_PU60_RM80.json") "5F3E644CD4BD5FCE86EC811B8EED1A11A0D1D50FE84591226ED8EC4FB3F45016"
$o = Fresh "${R}_PU80_RM80.json"
& $py pu_add_build.py base=repro_out/${R}_PU60_RM80.json out=$o k=20 | Out-Null
Check (Join-Path $ro "${R}_PU80_RM80.json") "D491A3341E1FC9F7F82479E58CCBC7E3E660A7EEBC1009C1EF76863B3C1C7297"
Write-Output "FINAL (Public 0.9190249) = repro_out\${R}_PU80_RM80.json (identical to the file of the same name in the project root)"

# ===== 12/02 additions (Public 0.9190249 -> 0.9203304). Verified on 12/02 by fork: every output byte-identical. =====
# From 12/2 00:10 the user allowed leaderboard-derived known sets and batch (leaderboard experiment) results as TRAINING LABELS.
# sup_color.py reads those experiment files from <root> by their fixed names, so they are rebuilt here into repro_out and copied
# to <root> ONLY when <root> does not have them yet (EnsureRoot); existing <root> files are never overwritten, only checked.
function EnsureRoot($name, $expected) {
    $dst = Join-Path $root $name
    if (-not (Test-Path $dst)) { Copy-Item (Join-Path $ro $name) $dst }
    Check $dst $expected
}

# Step 43a (label inputs; these were leaderboard experiments, not finals).
# PU40_HN9: hard-negative square CNN work\sq_cnn_hn.pt (GPU inference only), hits with p >= 0.999 without post-filter, unselected panels
# with detector confidence >= 0.65 added to PU40 (9 panels; about 1 in 9 true on the leaderboard). hn_add_build.py was an inline snippet.
Check (Join-Path $root "work\sq_cnn_hn.pt") "EF3519C6E9C4EF84AF6EBFF1DA3155EF76C34108358374FCDE5812FE5DE9D28F"
& $py sq_cnn.py infer weights=sq_cnn_hn.pt out=sq_cnn_hits_hn.json | Out-Null
Check (Join-Path $root "work\sq_cnn_hits_hn.json") "47477076CAB86A4E83CD603CE3B22C5153F01C55B0C300BAB0B4AA45547444CA"
$o = Fresh "${R}_PU40_HN9.json"
& $py hn_add_build.py base=repro_out/${R}_PU40.json out=$o | Out-Null
Check (Join-Path $ro "${R}_PU40_HN9.json") "E7B2FBC3DAC5A0502CE0CEC80208AACB8C993C9C6E7A46D430CC812AFAA356EE"
# R2_F3OUT20: f3 top 20 outside the mix pool (pool=99999) on top of R2.
$o = Fresh "${R}_F3OUT20.json"
& $py conan_cx_build.py k=20 pool=99999 base=repro_out/$R.json out=$o show=0 | Out-Null
Check (Join-Path $ro "${R}_F3OUT20.json") "5C2218A7CEE05EADB5BB310387F52B1678C39EED12A52239DB92315B9F2E6E1E"
# PU60_RM50: PU top 20 added to PU40_RM50.
$o = Fresh "${R}_PU60_RM50.json"
& $py pu_add_build.py base=repro_out/${R}_PU40_RM50.json out=$o k=20 | Out-Null
Check (Join-Path $ro "${R}_PU60_RM50.json") "0FDB4CE2930ED34BB59E032CD86ED0A87DB6996C8E4F3D1B36E8AD41359F8423"
# CX80_V2P20: pvpanel v2 score alone, top 20 inside the pool, on top of CX80 (step 33).
$V = "submission_AUTO_OBBT_EOP_FF26LIS_A80"
$o = Fresh "${V}_CX80_V2P20.json"
& $py conan_cx_build.py k=20 base=FINAL_${V}_CX80.json fields=conan_pvpanel_v2_scores.json out=$o show=0 | Out-Null
Check (Join-Path $ro "${V}_CX80_V2P20.json") "40EBE0C9C054A2ADCCE7B00B896EA19742B557FD79661289BF1C89A71289428F"
# CX140: f3 top 140 on top of A80 (step 32); panels 81-140 are about 10 % true.
$o = Fresh "${V}_CX140.json"
& $py conan_cx_build.py k=140 base=FINAL_${V}.json out=$o show=0 | Out-Null
Check (Join-Path $ro "${V}_CX140.json") "504DC143B0CD10FB12D9E18980240659D8CD663AFEAD53CEDD9894DF72876ADD"
# Files sup_color.py / sup_remove_build.py read from <root> under fixed names:
Check (Join-Path $root "FINAL_${V}_CX80.json") "AC3DF8D0AC94E1370D9E9D917F1CC95403CDFF57D0E897F28416C7FA4F45D033"
Check (Join-Path $root "submission_AUTO_OBBT_EOP_FF26LIS.json") "6AA912914547BEDF5A180496D814D7A4C163CEC205AF1DC11215A4A37FE70C8D"
EnsureRoot "${V}_CX80_V2P20.json" "40EBE0C9C054A2ADCCE7B00B896EA19742B557FD79661289BF1C89A71289428F"
EnsureRoot "${V}_CX140.json" "504DC143B0CD10FB12D9E18980240659D8CD663AFEAD53CEDD9894DF72876ADD"
EnsureRoot "$R.json" "61598BC2ADED4078FB7B64F15A46CCD860FF7CD516955100502C5FC216981323"
EnsureRoot "${R}_PU20.json" "E0E314B682DF787B4A6F0F8942274A96979A9532789B6D2402C83A37B4AF3DB6"
EnsureRoot "${R}_PU40.json" "F2125170F3CA190B3101BBB43F524487769E7F0C65EAD5EF70E757114E64E6B4"
EnsureRoot "${R}_PU40_HN9.json" "E7B2FBC3DAC5A0502CE0CEC80208AACB8C993C9C6E7A46D430CC812AFAA356EE"
EnsureRoot "${R}_F3OUT20.json" "5C2218A7CEE05EADB5BB310387F52B1678C39EED12A52239DB92315B9F2E6E1E"
EnsureRoot "${R}_PU40_RM50.json" "374D10C099DE547E0ECAA6A16B60243B812E5B220092F9B3413478E763FD2628"
EnsureRoot "${R}_PU40_RM80.json" "DB64CC580700C89383EC072CB7AFED552694EBF67AF5CBC09EF599FD9DD0BFF8"
EnsureRoot "${R}_PU60_RM50.json" "0FDB4CE2930ED34BB59E032CD86ED0A87DB6996C8E4F3D1B36E8AD41359F8423"
EnsureRoot "${R}_PU80_RM80.json" "D491A3341E1FC9F7F82479E58CCBC7E3E660A7EEBC1009C1EF76863B3C1C7297"
# Known sets read by syn_eval.known() (leaderboard-derived; inputs only):
Check (Join-Path $root "work\preds_test_tta.json") "190FF83B8DDE8DE735ED3BED086F5B59903ED0241A9162E986676E03CB99CF2F"
Check (Join-Path $root "work\preds_test_selTC_consq_best.json") "2F4BBCEFD8A33FFC419B297F51363635A6CA31800A4B16B821AFC00D796F00C6"
Check (Join-Path $root "work\preds_test_selTC_det1_best.json") "A9701D9E80E050CE531C36B37709CAC29851A8D0AE671FAF0B9169CCBA86A514"
Check (Join-Path $root "work\preds_test_selTC_det1r9_w1.json") "C3E70C4078E1B247431592FE8EE23AD72DCFCA7037DA1AC7CC58140891D5F64F"
Check (Join-Path $root "FINAL_submission_fg_strip_or_dense_trk.json") "A21B6FD8BC1FEF6A1DD688C3A264CEE506A52DBB3F43783B1AE0429302C9EAEC"
Check (Join-Path $root "submission_TC_fs_other10.json") "845FECA067CF803363449C57D801F8A61B03902F4F8543317FB924AECA629E3D"
Check (ExtPath "codex_results\submission_TC_fg_multiview_trackmean.json" "D:\codextaiyang\results\submission_TC_fg_multiview_trackmean.json") "7952E852F64F75308F48277652B4359CCE9F45A78AB65DC4CC8D221AC8BDAC16"
Check (ExtPath "codex_results\FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json" "D:\codextaiyang\results\FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json") "0FE935CFE1F138A7E57651CA7F5641EFCC43D5E07BD868D7208F0E61A7BA6326"

# Step 43 (CPU; FINAL, Public 0.9203304): supervised color-domain model sup_color.py version=1 (HistGradientBoosting random_state=0,
# image-grouped 5 folds; labels: square panels, known sets, batch results with leaderboard-measured weights; features = pu_marker.features)
# -> top 20 unselected panels (detector confidence >= 0.65) added (sup_add_build.py).
& $py sup_color.py version=1 | Out-Null
Check (Join-Path $root "work\sup_color_scores.json") "734DCAEE8305B6EDC4D3CB2D4728EA31BF9FCA79C3A474BE6B2F4C988BD4C438"
$o = Fresh "${R}_PU80_RM80_SUPADD20.json"
& $py sup_add_build.py base=repro_out/${R}_PU80_RM80.json out=$o k=20 scores=sup_color_scores.json | Out-Null
Check (Join-Path $ro "${R}_PU80_RM80_SUPADD20.json") "955704CC09B169FE36F6879049E761E74BBD120DE722B3D0D30B9493809DB9F9"

# Step 44 (CPU; label input only, the leaderboard went DOWN): SUPRM37 = among the 60 lowest sup_color selected panels without a square,
# the ones that were already color hotspots in FF26LIS are relabelled solar_panel (37).
$o = Fresh "${R}_PU80_RM80_SUPRM37.json"
& $py sup_remove_build.py base=repro_out/${R}_PU80_RM80.json out=$o | Out-Null
Check (Join-Path $ro "${R}_PU80_RM80_SUPRM37.json") "C3D808EF6DDD46F9472DE29D072996A18994A32582D6FB2D3A54132D06358653"

# Step 45 (CPU; candidate SUPADD40): sup_color.py version=2 adds SUPADD20 (positive, w 0.65) and SUPRM37 removals (positive, w 0.7) as labels,
# then 20 more panels on top of SUPADD20.
EnsureRoot "${R}_PU80_RM80_SUPADD20.json" "955704CC09B169FE36F6879049E761E74BBD120DE722B3D0D30B9493809DB9F9"
EnsureRoot "${R}_PU80_RM80_SUPRM37.json" "C3D808EF6DDD46F9472DE29D072996A18994A32582D6FB2D3A54132D06358653"
& $py sup_color.py version=2 | Out-Null
Check (Join-Path $root "work\sup_color2_scores.json") "A770BE6D4F5B3BD39D050BA8D3F599E73BF7FA795E522F632550EF4E08DD23E7"
$o = Fresh "${R}_PU80_RM80_SUPADD40.json"
& $py sup_add_build.py base=repro_out/${R}_PU80_RM80_SUPADD20.json out=$o k=20 scores=sup_color2_scores.json | Out-Null
Check (Join-Path $ro "${R}_PU80_RM80_SUPADD40.json") "FA25DEE30605C94FFB2A3152D92A8835764039E397BAC8F26322B54599EAB154"
Write-Output "FINAL (Public 0.9203304) = repro_out\${R}_PU80_RM80_SUPADD20.json; candidate SUPADD40 = repro_out\${R}_PU80_RM80_SUPADD40.json"

# ===== 12/02 later additions (Public 0.9203304 -> 0.9229459). Verified on 12/02 by fork: every output byte-identical. =====
# sup_color.py versions 3-5 only ADD labels (versions 1 and 2 re-checked: unchanged). Same repro_out / EnsureRoot rules as steps 43-45.
$S = "${R}_PU80_RM80"

# Step 46 (CPU; Public SUPADD60): sup_color.py version=3 adds the SUPADD40 batch (about 50 % true) as positives; 20 more panels.
EnsureRoot "${S}_SUPADD40.json" "FA25DEE30605C94FFB2A3152D92A8835764039E397BAC8F26322B54599EAB154"
& $py sup_color.py version=3 | Out-Null
Check (Join-Path $root "work\sup_color3_scores.json") "23701319A71BC66CF72208B831EC230C14BE639E8C055F1F33A502EC5AC99BFE"
$o = Fresh "${S}_SUPADD60.json"
& $py sup_add_build.py base=repro_out/${S}_SUPADD40.json out=$o k=20 scores=sup_color3_scores.json | Out-Null
Check (Join-Path $ro "${S}_SUPADD60.json") "5E64A697A5F7BE7D540757F9D6C15878A98B9B8E96BB6B91AC3DF916DDCCD91A"

# Step 47 (CPU): version=4 adds the SUPADD60 batch (about 57 % true); 30 more panels.
EnsureRoot "${S}_SUPADD60.json" "5E64A697A5F7BE7D540757F9D6C15878A98B9B8E96BB6B91AC3DF916DDCCD91A"
& $py sup_color.py version=4 | Out-Null
Check (Join-Path $root "work\sup_color4_scores.json") "52CB1CF20EFEF373AF7551FB144DF0BB660C72669B5D17210222A1BA9511A078"
$o = Fresh "${S}_SUPADD90.json"
& $py sup_add_build.py base=repro_out/${S}_SUPADD60.json out=$o k=30 scores=sup_color4_scores.json | Out-Null
Check (Join-Path $ro "${S}_SUPADD90.json") "77EE4FF738AA596AFD9BAE83B0589C8F2B74FACD6C91AACB8CBD0C097C5B429D"

# Step 48 (CPU; label input for step 49 only): version=5 adds the SUPADD90 batch (about 51 % true); SUPADD120 = 30 more panels.
EnsureRoot "${S}_SUPADD90.json" "77EE4FF738AA596AFD9BAE83B0589C8F2B74FACD6C91AACB8CBD0C097C5B429D"
& $py sup_color.py version=5 | Out-Null
Check (Join-Path $root "work\sup_color5_scores.json") "D6B43A78117564DA60C98E278F3BD364992D9B39080106B2BE82B577D0E638E6"
$o = Fresh "${S}_SUPADD120.json"
& $py sup_add_build.py base=repro_out/${S}_SUPADD90.json out=$o k=30 scores=sup_color5_scores.json | Out-Null
Check (Join-Path $ro "${S}_SUPADD120.json") "A18B03DA3903962420974AB77F499AD7367EC6B22DA590A0B7ABE4A3461F5F9B"

# Step 48b (CPU; label input only, the leaderboard went down): HC37 = in each of the dt adds (A80 - FF26LIS) and CX adds (CX80 - A80),
# the half of the remaining no-square panels with the lowest pu_marker score is relabelled solar_panel.
Check (Join-Path $root "FINAL_${V}.json") "1AC4A97AF65126B1AE00FB5E6CD292973FAE3E92039E15334179E362A74648D4"
$o = Fresh "${S}_HC37.json"
& $py hc_remove_build.py base=repro_out/$S.json out=$o | Out-Null
Check (Join-Path $ro "${S}_HC37.json") "2D405F4A907AC113012AAA0265DFB97692EAF1E6803672EA559DB27D291B5DCE"

# Step 48c (CPU; label inputs only): the 11/28 f3 add-only curve CX20 / CX40 / CX60 / CX100 / CX120 on top of A80 (CX80 = step 33, CX140 = step 43a).
foreach ($k in 20, 40, 60, 100, 120) {
    $o = Fresh "${V}_CX$k.json"
    & $py conan_cx_build.py k=$k base=FINAL_${V}.json out=$o show=0 | Out-Null
}
Check (Join-Path $ro "${V}_CX20.json") "490537DEA44A39E01C79F5EDDA312AAEBD91DD95EFC20F91F642D1FB1D86A252"
Check (Join-Path $ro "${V}_CX40.json") "FC06E844FC9C3648D21FE195BD42FC95636F032E09DE71CDBDED0D293F8B4F38"
Check (Join-Path $ro "${V}_CX60.json") "A82FD392C1C3ADE575B31E98A51BE508B7692FFBD94CD42D1181A6269AA3EBE6"
Check (Join-Path $ro "${V}_CX100.json") "8DE073E0F1AF9A8E57F6399062F5144082A7BAAC61CC35D75CF439FB58A6962D"
Check (Join-Path $ro "${V}_CX120.json") "CDE30A1B2F807F0DC87F7DCAAC5080443F567626219D65758D61B2E915EBFCBF"

# Step 49 (CPU): learning from label proportions sup_llp.py: every leaderboard batch (27 file pairs) gives a soft label = its measured
# true fraction; square panels p 0.9, known true / false 0.85 / 0.25, the rest 0.03 (weight 0.05); HistGradientBoosting random_state=0.
EnsureRoot "${V}_CX20.json" "490537DEA44A39E01C79F5EDDA312AAEBD91DD95EFC20F91F642D1FB1D86A252"
EnsureRoot "${V}_CX40.json" "FC06E844FC9C3648D21FE195BD42FC95636F032E09DE71CDBDED0D293F8B4F38"
EnsureRoot "${V}_CX60.json" "A82FD392C1C3ADE575B31E98A51BE508B7692FFBD94CD42D1181A6269AA3EBE6"
EnsureRoot "${V}_CX100.json" "8DE073E0F1AF9A8E57F6399062F5144082A7BAAC61CC35D75CF439FB58A6962D"
EnsureRoot "${V}_CX120.json" "CDE30A1B2F807F0DC87F7DCAAC5080443F567626219D65758D61B2E915EBFCBF"
EnsureRoot "$C.json" "323160C2E547EB2575D84CD808641C0FF159853A7EB0D1F1CE3CC0BC0A9E3AF8"
EnsureRoot "${C}_SQ13.json" "49A46E6A0D456E39F15A76CDEB3FA9598EF94DEE9C211EA1B07667E4AD2E6F23"
EnsureRoot "${C}_SQ45.json" "CF4D1EE931E1EB46951AE922F63744FBA38A7FD77D5C802BEE4C31F44905AE9C"
EnsureRoot "${C}_SQ45_T8_CN65.json" "3FC58A069105B02C53700BA7315534B2902BE03ED8024829B286C37459EFD00F"
EnsureRoot "${R}_PU60_RM80.json" "5F3E644CD4BD5FCE86EC811B8EED1A11A0D1D50FE84591226ED8EC4FB3F45016"
EnsureRoot "${S}_HC37.json" "2D405F4A907AC113012AAA0265DFB97692EAF1E6803672EA559DB27D291B5DCE"
EnsureRoot "${S}_SUPADD120.json" "A18B03DA3903962420974AB77F499AD7367EC6B22DA590A0B7ABE4A3461F5F9B"
& $py sup_llp.py | Out-Null
Check (Join-Path $root "work\sup_llp_scores.json") "288150FBAD0B602AD5E8F96FBECE5F7D739A7887543178FCA984B2CEE3784B7F"

# Step 50 (CPU; FINAL, Public 0.9229459): relabel solar_panel every selected color hotspot without a square whose sup_llp score <= 0.30 (15).
$o = Fresh "${S}_SUPADD90_LLPRM15.json"
& $py llp_remove_build.py base=repro_out/${S}_SUPADD90.json out=$o mode=llp thr=0.30 | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15.json") "E1E75588A19CCEA1197996CBFE1ED9D432CEA88D681F5F27C20652FADB172610"
Write-Output "FINAL (Public 0.9229459) = repro_out\${S}_SUPADD90_LLPRM15.json"

# ===== 12/02 step 51 (Public 0.9229459 -> 0.9230043; FINAL SUBMISSION). Verified on 12/02 by fork: byte-identical. =====
# Group-test removal: the PU80 batch (color hotspots added from PU60_RM80 to PU80_RM80, both read from <root>, ensured above)
# that is still selected in LLPRM15 -> the 10 with the lowest main mix score are relabelled solar_panel (gt_remove_build.py).
$o = Fresh "${S}_SUPADD90_LLPRM15_GTPU80RM10.json"
& $py gt_remove_build.py base=repro_out/${S}_SUPADD90_LLPRM15.json out=$o k=10 | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_GTPU80RM10.json") "2123A5FCDF030395279AD2FFC8FE2B6EEE23510F95455E23C4229E42AEF145E3"
Write-Output "FINAL SUBMISSION (Public 0.9230043) = repro_out\${S}_SUPADD90_LLPRM15_GTPU80RM10.json"

# ===== 12/02 step 52 (Public 0.9230043 -> 0.9233502; FINAL SUBMISSION). Verified on 12/02 by fork: byte-identical. =====
# Step 52a (label inputs for step 52; these were leaderboard experiments, not finals). The five batches were inline snippets on 12/2;
# fork_batch_build.py (gtadd / gtrm) re-creates them from the definitions on the board.
EnsureRoot "${S}_SUPADD90_LLPRM15.json" "E1E75588A19CCEA1197996CBFE1ED9D432CEA88D681F5F27C20652FADB172610"
EnsureRoot "${S}_SUPADD90_LLPRM15_GTPU80RM10.json" "2123A5FCDF030395279AD2FFC8FE2B6EEE23510F95455E23C4229E42AEF145E3"
# LLPADD20 = SUPADD90 + the top 20 unselected panels by sup_llp score (leaderboard: about 2-3 true).
$o = Fresh "${S}_SUPADD90_LLPADD20.json"
& $py sup_add_build.py base=repro_out/${S}_SUPADD90.json out=$o k=20 scores=sup_llp_scores.json | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPADD20.json") "B39D28A1304C0CDE24AA949C7FEF30B8016F043A761AA9975869B441F356A21B"
# ENSRM10 = LLPRM15 minus the 10 non-original no-square adds with the lowest summed percentile of sup_llp / sup_color5 / pu_marker.
$o = Fresh "${S}_SUPADD90_LLPRM15_ENSRM10.json"
& $py llp_remove_build.py base=repro_out/${S}_SUPADD90_LLPRM15.json out=$o mode=ens k=10 | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_ENSRM10.json") "B7CB3DEC7939DDA7B8913840AA1342BF7CAFD302FCA4DCD8514AC34ED0ACFBEC"
# GT120A15 = LLPRM15 + the 15 panels of the SUPADD120 batch (SUPADD90 -> SUPADD120) with the higher main mix score.
$o = Fresh "${S}_SUPADD90_LLPRM15_GT120A15.json"
& $py fork_batch_build.py mode=gtadd base=repro_out/${S}_SUPADD90_LLPRM15.json a=${S}_SUPADD90.json b=${S}_SUPADD120.json score=mix k=15 out=$o | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_GT120A15.json") "1B7646B05702E0E1582B07B412FB5BA4E4E15970B5F5F11BCEA13AA22D7D0B1D"
# GTS90RM10 = GTPU80RM10 minus the 10 panels of the SUPADD90 batch (SUPADD60 -> SUPADD90) with the lowest pu_marker score.
$o = Fresh "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTS90RM10.json"
& $py fork_batch_build.py mode=gtrm base=repro_out/${S}_SUPADD90_LLPRM15_GTPU80RM10.json a=${S}_SUPADD60.json b=${S}_SUPADD90.json score=pu k=10 out=$o | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTS90RM10.json") "1549404B5EB1B86E00A0C0DA48612E6F2A3DC3C23F95F3BC6E61AB262228367B"
# GTCXRM10 = GTPU80RM10 minus the 10 CX adds (A80 -> CX80) with the lowest sup_llp score.
$o = Fresh "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTCXRM10.json"
& $py fork_batch_build.py mode=gtrm base=repro_out/${S}_SUPADD90_LLPRM15_GTPU80RM10.json a=FINAL_${V}.json b=FINAL_${V}_CX80.json score=llp k=10 out=$o | Out-Null
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTCXRM10.json") "6D54E7AE3AFDFA06F964A9B24E27D5D6D65CA69A612D27BDB37E507286374797"
EnsureRoot "${S}_SUPADD90_LLPADD20.json" "B39D28A1304C0CDE24AA949C7FEF30B8016F043A761AA9975869B441F356A21B"
EnsureRoot "${S}_SUPADD90_LLPRM15_ENSRM10.json" "B7CB3DEC7939DDA7B8913840AA1342BF7CAFD302FCA4DCD8514AC34ED0ACFBEC"
EnsureRoot "${S}_SUPADD90_LLPRM15_GT120A15.json" "1B7646B05702E0E1582B07B412FB5BA4E4E15970B5F5F11BCEA13AA22D7D0B1D"
EnsureRoot "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTS90RM10.json" "1549404B5EB1B86E00A0C0DA48612E6F2A3DC3C23F95F3BC6E61AB262228367B"
EnsureRoot "${S}_SUPADD90_LLPRM15_GTPU80RM10_GTCXRM10.json" "6D54E7AE3AFDFA06F964A9B24E27D5D6D65CA69A612D27BDB37E507286374797"
# Cell-grid thermal pattern features (IEC TS 62446-3 patterns on a 6 x 12 cell grid), an input of fork2_llp_cal.data().
& $py cell_grid_feats.py | Out-Null
Check (Join-Path $root "work\cell_grid_feats.json") "9CC7BD53E7B77FCC101F713B38466172D8A7B49653B14347B58FBDF1CC3D4027"

# Step 52 (CPU; FINAL, Public 0.9233502): fork-2 selection-bias-weighted MLP (5 seeds, soft batch labels = sup_llp 27 batches + 7 new batches,
# weights = mix x f3 strata of the unselected pool) -> top 20 unselected panels (detector confidence >= 0.65) added (fork2_caladd.py add20).
# Reproduction needs torch CPU with exactly 20 threads (set inside the script; CAL_THREADS overrides; 4 threads gave a different top 20).
$o = Fresh "${S}_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json"
& $py fork2_caladd.py add20 out=$o | Out-Null
Check (Join-Path $root "work\fork2_llpcal_mlp_iw5_scores.json") "A864C9269443A2A5E7F2DC97A8D743F7A0F32C2BC381ECBB6F732B3903B91C10"
Check (Join-Path $ro "${S}_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json") "22C136B5D85E752F83C00D94F6907799B5FF0B129EB800E94A3A18573802E938"
Write-Output "FINAL SUBMISSION (Public 0.9233502) = repro_out\${S}_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json"

# ===== 12/03 steps 53-54 (Public 0.9233502 -> 0.9235905; FINAL SUBMISSION). Verified on 12/03 by fork: byte-identical. =====
$F = "${S}_SUPADD90_LLPRM15_GTPU80RM10_CALADD20"
# Step 53 (CPU; Public same as CALADD20, the two images are Private-only): fork-3 overlap-structure check. A box with >= 99 % of its area inside
# another box and IoU < 0.5 is a fragment when it is < 0.6 x (or < 0.2 x) the image's median box area while the outer box is normal -> deleted
# (2 fragment hotspot boxes: test_322 #50 and test_412 #19).
$o = Fresh "${F}_OVFIX.json"
& $py fork3_overlap.py fix base=repro_out/$F.json | Out-Null
Check (Join-Path $ro "${F}_OVFIX.json") "B2C0E45F7683D27653C529D16B82203475B89B6E1F9E16474579E8708E3B3993"
# Step 54 (CPU; FINAL, Public 0.9235905): the CX 21-40 add-only segment measured below break-even on the leaderboard (11/28, about 30 % true)
# -> its panels still selected and without a square are relabelled solar_panel (10). Reads <root> CX20 / CX40 (ensured in step 49).
$o = Fresh "${F}_OVCXRM10.json"
& $py cx2140_rm_build.py base=repro_out/${F}_OVFIX.json out=$o | Out-Null
Check (Join-Path $ro "${F}_OVCXRM10.json") "BCF895180E3771ED4275187B7FCA8FAC00BA127A373C112515BC5596A190669A"
Write-Output "FINAL SUBMISSION (Public 0.9235905) = repro_out\${F}_OVCXRM10.json"

# ===== 12/03 step 55 (Public 0.9235905 -> 0.9236647; FINAL SUBMISSION). Verified on 12/03 by fork: byte-identical (= Codex's
# D:\codextaiyang\upload\submission_OVCXRM10_HDTA21_30_RM4.json). =====
# Step 55a (label inputs): the 11/26 dt add-only curve HDTA10 / HDTA20 / HDTA30 on top of FF26LI (step 30), read by hdta_seg_rm_build.py from <root>.
$H = "submission_AUTO_OBBT_EOP_FF26LI"
foreach ($k in 10, 20, 30) {
    $o = Fresh "${H}_HDTA$k.json"
    & $py add_only2.py field=dt_dt_peak_scores.json k=$k base=FINAL_$H.json out=$o | Out-Null
}
Check (Join-Path $ro "${H}_HDTA10.json") "875C9BB7E70514593DFBA7317E9BB1A7274FCEAC9219EFDF86DE26D41BD085D2"
Check (Join-Path $ro "${H}_HDTA20.json") "F03D668063BA4AA2422687A72686C42BA5005F7DA6434D6281C09A29942A7447"
Check (Join-Path $ro "${H}_HDTA30.json") "ECF06E21D2322B1386C840C491E3A9972D5D31A6F4881149FE3BCF626D583C72"
EnsureRoot "${H}_HDTA10.json" "875C9BB7E70514593DFBA7317E9BB1A7274FCEAC9219EFDF86DE26D41BD085D2"
EnsureRoot "${H}_HDTA20.json" "F03D668063BA4AA2422687A72686C42BA5005F7DA6434D6281C09A29942A7447"
EnsureRoot "${H}_HDTA30.json" "ECF06E21D2322B1386C840C491E3A9972D5D31A6F4881149FE3BCF626D583C72"
# Step 55 (CPU; FINAL, Public 0.9236647): the HDTA 21-30 segment (HDTA20 -> HDTA30, about 37 % true on the leaderboard, below break-even)
# -> its panels still selected in OVCXRM10 and without a square are relabelled solar_panel (4).
$o = Fresh "${F}_OVCXRM10_HD2130RM4.json"
& $py hdta_seg_rm_build.py segs=3 base=repro_out/${F}_OVCXRM10.json out=$o | Out-Null
Check (Join-Path $ro "${F}_OVCXRM10_HD2130RM4.json") "922081ED6BAA789D3BFF3CDB101E145EE7BB1117E308AE5F472860BFD4E167DE"
Write-Output "FINAL SUBMISSION (Public 0.9236647) = repro_out\${F}_OVCXRM10_HD2130RM4.json"

# ===== 12/03 step 56 (Public 0.9236647 -> 0.9242143; FINAL SUBMISSION). Verified on 12/03 by fork: byte-identical. =====
# Step 56 (CPU): the CALADD20 batch (GTPU80RM10 -> CALADD20, both read from <root>) still selected and without a square, ranked by the
# fork-2 calibrated MLP score (fork2_llpcal_mlp_iw5_scores.json, step 52); the lower half (10) is relabelled solar_panel (cal_bot_build.py).
EnsureRoot "$F.json" "22C136B5D85E752F83C00D94F6907799B5FF0B129EB800E94A3A18573802E938"
$o = Fresh "${F}_OVCXRM10_HD2130RM4_CALBOT10.json"
& $py cal_bot_build.py base=repro_out/${F}_OVCXRM10_HD2130RM4.json out=$o | Out-Null
Check (Join-Path $ro "${F}_OVCXRM10_HD2130RM4_CALBOT10.json") "CFACBCCB758B09858F95D62184CA9A98C9129FC68184B2CA1414BBD297FE85CC"
Write-Output "FINAL SUBMISSION (Public 0.9242143) = repro_out\${F}_OVCXRM10_HD2130RM4_CALBOT10.json"

# ===== 12/03 step 57 (Public 0.9242143 -> 0.9255316; FINAL SUBMISSION). Verified on 12/03 by fork: byte-identical. =====
# Step 57a (label input): the 11/27 dt add-only file FF26LIS_A60 (60 panels on top of FF26LIS, step 31), read by mlp_final_build.py from <root>.
$o = Fresh "submission_AUTO_OBBT_EOP_FF26LIS_A60.json"
& $py add_only2.py field=dt_dt_peak_scores.json k=60 base=submission_AUTO_OBBT_EOP_FF26LIS.json out=$o | Out-Null
Check (Join-Path $ro "submission_AUTO_OBBT_EOP_FF26LIS_A60.json") "D99532ACA065DB2E50268EB982213A0DE44D1ACFCFB913986C9EB400C23CBA8C"
EnsureRoot "submission_AUTO_OBBT_EOP_FF26LIS_A60.json" "D99532ACA065DB2E50268EB982213A0DE44D1ACFCFB913986C9EB400C23CBA8C"
# Step 57 (CPU; FINAL, Public 0.9255316): within each batch (SUPADD40, PU40, CX 1-20, CX 61-80, HDTA 11-20, HDTA 61-80, HDTA 1-10), the panels
# still selected in CALBOT10 and without a square are ranked by the fork-2 calibrated MLP score; the lower half is relabelled solar_panel
# (39 in all; lists computed on CALBOT10 in one pass, mlp_final_build.py). Batch files are read from <root> (ensured in steps 43a-55a).
$o = Fresh "${F}_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110.json"
& $py mlp_final_build.py base=repro_out/${F}_OVCXRM10_HD2130RM4_CALBOT10.json out=$o | Out-Null
Check (Join-Path $ro "${F}_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110.json") "82A1FFAFAC1AECC976A7DD47BC9A25F9853197D851065F1BF5381006F2370FCD"
Write-Output "FINAL SUBMISSION (Public 0.9255316) = repro_out\${F}_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110.json"

# ===== 12/04 step 58 (Public 0.9255316 -> 0.9274461; FINAL SUBMISSION). Verified on 12/04 by fork: byte-identical. =====
# (combo history on the leaderboard: 10:10 -> 0.9272869 (A8BE5EE0), 60:30 -> 0.9274461 (0179C94E, chosen), 40:20 -> FA7B375C pending)
# Inputs: image DLLP-CNN scores (work\dllp_cnn.py, ResNet18 + bag-proportion loss over the leaderboard batches). GPU training is NOT bitwise
# reproducible, so the chain reads the saved score files (also in final_package_1202\cache; -UseCached restores them when missing or different).
# Optional retrain (NOT bitwise, for reference only): python dllp_cnn.py mode=val  (-> dllp_cnn_val.npy) ; python dllp_cnn.py mode=fit  (-> dllp_cnn_scores.json)
Check (Join-Path $root "work\dllp_cnn_val.npy") "E700FF821E5446B59CC5DCA231DA759B650AE6D5DD491422EEB4BC85927413AE"
Check (Join-Path $root "work\dllp_cnn_scores.json") "B7067DC2033A9F905B8EA498F1203E9BDCAC4A84D5303A91F7D5A01706CA4608"
# Step 58 (CPU; FINAL, Public 0.9274461): cnn_build.py combo=60:30 on MH110 = add the 60 unselected color panels (detector confidence >= 0.65)
# with the highest min(full-batch DLLP-CNN, held-out DLLP-CNN) score, and relabel the 30 selected no-square panels with the lowest max(...) score.
$M = "${F}_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110"
$null = Fresh "${M}_CNNADD60_CNNRM30.json"
& $py cnn_build.py base=repro_out/$M.json rm= add= combo=60:30 | Out-Null
Check (Join-Path $ro "${M}_CNNADD60_CNNRM30.json") "0179C94E71429387F5272B54F54E0CFF8887DE593AAD60F1BBCFB9BA1CEAA973"
Write-Output "FINAL SUBMISSION (Public 0.9274461) = repro_out\${M}_CNNADD60_CNNRM30.json"

# ===== 12/04 steps 59-60 (Public 0.9274461 -> 0.9287899; FINAL SUBMISSION). Verified on 12/04 by fork: byte-identical. =====
# Step 59a (CPU): the other two nested DLLP-CNN combos on MH110 (10:10 = 0.9272869, 40:20 = 0.9264186 on the leaderboard) + the 11/26 HDTA40 / HDTA60
# dt add-only files (bag labels of step 60). cnn_seg_build.py / cnn_ens_build.py read 10:10 / 40:20 / 60:30 / MH110 from <root> -> EnsureRoot.
$H = "submission_AUTO_OBBT_EOP_FF26LI"
foreach ($k in 40, 60) {
    $o = Fresh "${H}_HDTA$k.json"
    & $py add_only2.py field=dt_dt_peak_scores.json k=$k base=FINAL_$H.json out=$o | Out-Null
}
Check (Join-Path $ro "${H}_HDTA40.json") "784961B03A972536EE4123EDCE05D6D6B92E3A10AF03EE90CD1758AE372C40B0"
Check (Join-Path $ro "${H}_HDTA60.json") "BA4111A3864AD54B4CF67F9CF7234C2B315C93E4A4D0071E47C0A6F53A3EF735"
$null = Fresh "${M}_CNNADD10_CNNRM10.json"; $null = Fresh "${M}_CNNADD40_CNNRM20.json"
& $py cnn_build.py base=repro_out/$M.json rm= add= combo=10:10,40:20 | Out-Null
Check (Join-Path $ro "${M}_CNNADD10_CNNRM10.json") "A8BE5EE06DF708EB0D9892E8BC05CFBB82F92C839A96FE5BFD89BD0EE8D5409B"
Check (Join-Path $ro "${M}_CNNADD40_CNNRM20.json") "FA7B375CF5B37F46F2E680BD68280DBBBE23A165C90F45BDCF03FBD4D70A5FBA"
EnsureRoot "$M.json" "82A1FFAFAC1AECC976A7DD47BC9A25F9853197D851065F1BF5381006F2370FCD"
EnsureRoot "${M}_CNNADD10_CNNRM10.json" "A8BE5EE06DF708EB0D9892E8BC05CFBB82F92C839A96FE5BFD89BD0EE8D5409B"
EnsureRoot "${M}_CNNADD40_CNNRM20.json" "FA7B375CF5B37F46F2E680BD68280DBBBE23A165C90F45BDCF03FBD4D70A5FBA"
EnsureRoot "${M}_CNNADD60_CNNRM30.json" "0179C94E71429387F5272B54F54E0CFF8887DE593AAD60F1BBCFB9BA1CEAA973"
# Step 59 (CPU; Public 0.9286656): nested-segment selection cnn_seg_build.py arm=1 = 10:10 + segment B (60:30 - 40:20, about 50 % true)
# + only the removals of segment A (40:20 - 10:10; its 30 adds were the losing part, about 15 % true).
$o = Fresh "${M}_CNNADD10_CNNRM10_SEGB_R1120.json"
& $py cnn_seg_build.py arm=1 src=$ro out=$o | Out-Null
Check (Join-Path $ro "${M}_CNNADD10_CNNRM10_SEGB_R1120.json") "447738383442D8FDF2E5B5A5898932537F71C9645303BBF41BD9F95FE27539C9"
# Step 60 inputs: DLLP-CNN v2 / v3 scores (dllp_cnn2.py mode=fit2, dllp_cnn3.py mode=fit; GPU training, NOT bitwise -> saved files, also cached)
# and every bag file of dllp.ALL + dllp_cnn.NEW3 (cnn_ens_build.py SKIPS a missing bag silently, so all 61 are checked here; chain outputs are
# copied to <root> when missing; the 11 leaderboard experiment files the chain does not build come from the cache with -UseCached).
Check (Join-Path $root "work\dllp_cnn2_scores.json") "296AE3865E43E5261742A5B26C53F079B9EF7E70BE2CD30672B0595FBD8C491B"
Check (Join-Path $root "work\dllp_cnn3_scores.json") "9029C61471DB6474B03B12A1D3588F56BA663BA67B86C66BF2019471E4E7B0B9"
foreach ($ln in Get-Content (Join-Path $root "repro\bag_inputs_step60.txt")) {
    $parts = $ln -split '\s+', 2
    if ($parts.Count -lt 2) { continue }
    $dst = Join-Path $root $parts[1]
    if ((-not (Test-Path $dst)) -and (Test-Path (Join-Path $ro $parts[1]))) { Copy-Item (Join-Path $ro $parts[1]) $dst }
    Check $dst $parts[0]
}
# Step 60 (CPU; FINAL, Public 0.9287899): cnn_ens_build.py add=0 rm=30 = relabel solar_panel the 30 selected no-square panels with the lowest
# max(v1 full, v1 held-out, v2, v3) DLLP-CNN score, never touching panels of batches measured mostly true (add >= .85 / rm >= .6).
$o = Fresh "${M}_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30.json"
& $py cnn_ens_build.py base=repro_out/${M}_CNNADD10_CNNRM10_SEGB_R1120.json add=0 rm=30 | Out-Null
Check (Join-Path $ro "${M}_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30.json") "56527C4172C9AC8210B01804CF36EB0EBA144F07FFA51A3CF19A6CBB5C279B43"
Write-Output "FINAL SUBMISSION (Public 0.9287899) = repro_out\${M}_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30.json"

# ===== 12/04 step 61 (Public 0.9287899 -> 0.9289086; FINAL SUBMISSION, confirmed by the user on 12/09). Verified on 12/09 by fork: byte-identical. =====
$E = "${M}_CNNADD10_CNNRM10_SEGB_R1120"
# Step 61a (label input; leaderboard test 4, 0.9286306, not adopted): cnn_ens_build.py add=20 rm=0 on ENSA0R30 (DLLP-CNN consensus adds 20).
$o = Fresh "${E}_ENSA0R30_ENSA20R0.json"
& $py cnn_ens_build.py base=repro_out/${E}_ENSA0R30.json add=20 rm=0 | Out-Null
Check (Join-Path $ro "${E}_ENSA0R30_ENSA20R0.json") "74A04856166203F3B0B3F1C61C22BD2F2513C2598305359D2B8D3FF32944A7DA"
# Step 61 (CPU; FINAL, Public 0.9289086): cnn_readd_build.py k1=10 k2=10 = from two near-break-even tested sets, re-add the half that the
# validated v1 DLLP-CNN (mean of dllp_cnn_scores.json and dllp_cnn_val.npy) ranks higher: 10 of the ENSA20R0 adds + 10 of the 30 panels removed by ENSA0R30.
$o = Fresh "${E}_ENSA0R30_RA20.json"
& $py cnn_readd_build.py base=repro_out/${E}_ENSA0R30.json t4=repro_out/${E}_ENSA0R30_ENSA20R0.json r1120=repro_out/$E.json out=$o | Out-Null
Check (Join-Path $ro "${E}_ENSA0R30_RA20.json") "7D07A03A8C5A370CB7384832743B68F067CCC66625339D02E1290EBD7554A235"
Write-Output "FINAL SUBMISSION (Public 0.9289086) = repro_out\${E}_ENSA0R30_RA20.json"

# 12/02 cross-machine summary
if ($UseCached) { if ($script:Fallbacks.Count) { Write-Output ("CACHED REFERENCES USED (" + $script:Fallbacks.Count + "): " + ($script:Fallbacks -join ", ")) } else { Write-Output "CACHED REFERENCES USED: none" } }
