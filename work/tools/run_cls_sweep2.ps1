# Round 2: combine winners from round 1 (lr 3e-4, 20 epochs, crop 80x120, swin_t) and check seed variance.
# Waits for round 1 eval to finish. ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "eval_cls|hotspot_cls" }) { Start-Sleep 20 }
$runs = @(
    "arch=convnext_tiny lr=3e-4 seed=1 name=of0_cnx_lr3_s1",
    "arch=convnext_tiny lr=3e-4 seed=2 name=of0_cnx_lr3_s2",
    "arch=convnext_tiny lr=3e-4 epochs=20 crop=80x120 name=of0_cnxB",
    "arch=convnext_tiny lr=3e-4 epochs=20 crop=80x120 seed=1 name=of0_cnxB_s1",
    "arch=convnext_tiny lr=1e-4 epochs=20 crop=80x120 name=of0_cnxB_lr1",
    "arch=swin_t lr=3e-4 name=of0_swin_lr3",
    "arch=swin_t lr=3e-4 epochs=20 crop=80x120 name=of0_swinB"
)
foreach ($r in $runs) {
    $args_ = @("hotspot_cls.py", "train", "fold=0") + $r.Split(" ")
    & $py @args_ *>> cls_sweep2_train.log
}
& $py eval_cls.py of0_cnx_lr3 of0_cnx_lr3_s1 of0_cnx_lr3_s2 of0_cnxB of0_cnxB_s1 of0_cnxB_lr1 of0_swin of0_swin_lr3 of0_swinB "ens=of0_cnx_lr3,of0_cnx_lr3_s1,of0_cnx_lr3_s2;of0_cnxB,of0_cnxB_s1;of0_cnxB,of0_swinB;of0_cnx_lr3,of0_cnxB,of0_swin_lr3,of0_swinB;of0_cnx_lr3,of0_cnx_lr3_s1,of0_cnx_lr3_s2,of0_cnxB,of0_cnxB_s1,of0_swin_lr3,of0_swinB" *> cls_sweep2_eval.log
