# Re-run the classifier backbone comparison at the stable lr 3e-4 (earlier sweep used unstable lr 1e-3)
# fold 0 (G02) models only; then eval_cls.py compares hotspot TIoU on G02
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_after_y26" }) { Start-Sleep 60 }
$archs = @(
    @("cnx22k", "timm:convnext_tiny.fb_in22k_ft_in1k"),
    @("cnxv2", "timm:convnextv2_tiny.fcmae_ft_in22k_in1k"),
    @("effv2", "timm:tf_efficientnetv2_s.in21k_ft_in1k"),
    @("caf", "timm:caformer_s18.sail_in22k_ft_in1k"),
    @("cnxs", "convnext_small"),
    @("swin", "swin_t"),
    @("r50", "resnet50")
)
foreach ($a in $archs) {
    & $py hotspot_cls.py train fold=0 "arch=$($a[1])" lr=3e-4 "name=of0_$($a[0])_lr3" *> "train_cls_of0_$($a[0])_lr3.log"
}
& $py eval_cls.py of0_cnx_lr3 of0_cnx_lr3_s1 of0_cnx22k_lr3 of0_cnxv2_lr3 of0_effv2_lr3 of0_caf_lr3 of0_cnxs_lr3 of0_swin_lr3 of0_r50_lr3 *> arch_lr3_eval.log
