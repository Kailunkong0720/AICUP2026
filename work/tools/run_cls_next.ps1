# Next classifier round (fold 0 / G02 first): bigger / stronger ConvNeXt variants at lr 3e-4, plus a second seed of the winners
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$runs = @(
    @("cnx22k_lr3_s1", "timm:convnext_tiny.fb_in22k_ft_in1k", "1"),
    @("cnxs_lr3_s1", "convnext_small", "1"),
    @("cnxs22k_lr3", "timm:convnext_small.fb_in22k_ft_in1k", "0"),
    @("cnxb22k_lr3", "timm:convnext_base.fb_in22k_ft_in1k", "0"),
    @("cnx22k384_lr3", "timm:convnext_tiny.fb_in22k_ft_in1k_384", "0")
)
foreach ($r in $runs) {
    & $py hotspot_cls.py train fold=0 "arch=$($r[1])" lr=3e-4 "seed=$($r[2])" "name=of0_$($r[0])" *> "train_cls_of0_$($r[0]).log"
}
& $py eval_cls.py of0_cnx22k_lr3 of0_cnx22k_lr3_s1 of0_cnxs_lr3 of0_cnxs_lr3_s1 of0_cnxs22k_lr3 of0_cnxb22k_lr3 of0_cnx22k384_lr3 "ens=of0_cnx22k_lr3,of0_cnx22k_lr3_s1,of0_cnxs_lr3,of0_cnxs_lr3_s1;of0_cnx22k_lr3,of0_cnxs_lr3,of0_cnxs22k_lr3" *> cls_next_eval.log
