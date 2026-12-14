# Augmentation / resampling sweep for the ConvNeXt classifier (default lr 1e-3, crop 64x96, 12 epochs = all_cnx recipe).
# Each variant: fold-0 model -> G02 eval + color agreement. ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$variants = @(
    @("of0_cnx_blur", "blur", "8"),
    @("of0_cnx_shift", "shift", "8"),
    @("of0_cnx_bs", "blur shift", "8"),
    @("of0_cnx_os4", "", "4"),
    @("of0_cnx_os16", "", "16")
)
foreach ($v in $variants) {
    $env:HOTSPOT_AUG = $v[1]; $env:HOTSPOT_OVERSAMPLE = $v[2]
    & $py hotspot_cls.py train fold=0 arch=convnext_tiny "name=$($v[0])" *>> aug_sweep_train.log
}
$env:HOTSPOT_AUG = ""; $env:HOTSPOT_OVERSAMPLE = "8"
& $py eval_cls.py of0_cnx of0_cnx_blur of0_cnx_shift of0_cnx_bs of0_cnx_os4 of0_cnx_os16 *> aug_sweep_eval.log
& $py color_agree.py all_cnx of0_cnx of0_cnx_blur of0_cnx_shift of0_cnx_bs of0_cnx_os4 of0_cnx_os16 *>> aug_sweep_eval.log
