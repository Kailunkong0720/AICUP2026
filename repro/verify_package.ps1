# Verify that a copied final package rebuilds the final submission on its own (12/09: steps 1-61 through repro\rebuild_final.ps1).
# Usage (Windows PowerShell 5.1):
#   powershell -ExecutionPolicy Bypass -File <package>\repro\verify_package.ps1 [-Pkg <package folder>] [-Py <python.exe>] [-Audit] [-UseCached] [-OtherMachine]
#   -Pkg           package folder (default: the folder above this script)
#   -Py            python.exe to use (default: <package>\.venv\Scripts\python.exe, else python on PATH)
#   -Audit         every Python process, including subprocesses, logs the files it opens (repro\audit_site\sitecustomize.py);
#                  afterwards every existing file opened outside the package, the Python install / venv, Windows and %TEMP% is listed
#                  (= hidden dependencies on this computer). Log: work\audit_open.tsv, summary: work\audit_summary.txt
#   -UseCached     cross-machine mode of rebuild_final.ps1 (an output that differs falls back to the packaged reference copy only when
#                  that copy has exactly the expected SHA; deterministic CPU steps and the final file must still match bit for bit)
#   -OtherMachine  simulate a different computer: torch on the CPU, OpenCV / NumPy without AVX2 / AVX-512, 4 BLAS threads (use with -UseCached)
# The final file must come out byte-identical in every mode. The steps 1-27 version of this script (11/18) is repro\verify_package.ps1.bak_1209.
param([string]$Pkg = "", [string]$Py = "", [switch]$Audit, [switch]$UseCached, [switch]$OtherMachine)
$ErrorActionPreference = "Stop"
if (-not $Pkg) { $Pkg = Split-Path $PSScriptRoot -Parent }
$Pkg = (Resolve-Path $Pkg).Path.TrimEnd("\")
if ($Py) { $env:REPRO_PY = $Py }
$final = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30_RA20.json"
$expected = "7D07A03A8C5A370CB7384832743B68F067CCC66625339D02E1290EBD7554A235"   # Public 0.9289086 (final submission)
$log = Join-Path $Pkg "work\audit_open.tsv"
$summary = Join-Path $Pkg "work\audit_summary.txt"
if ($Audit -or $OtherMachine) { $env:PYTHONPATH = Join-Path $Pkg "repro\audit_site" }
if ($Audit) { $env:REPRO_OPENLOG = $log; foreach ($f in @($log, $summary)) { if (Test-Path $f) { Remove-Item $f -Force } } }
if ($OtherMachine) {
    $env:REPRO_FORCE_CPU = "1"                                        # sitecustomize.py sets CUDA_VISIBLE_DEVICES=-1 in every Python process
    $env:OPENCV_CPU_DISABLE = "AVX512_SKX,AVX512_ICL,AVX2,FMA3"
    $env:NPY_DISABLE_CPU_FEATURES = "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX2 FMA3"
    $env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"
    Write-Output "Simulating another computer: torch on the CPU, OpenCV / NumPy without AVX2 / AVX-512, 4 BLAS threads"
}
$out = Join-Path $Pkg "repro_out\$final"
if (Test-Path $out) { Remove-Item $out -Force }
$t0 = Get-Date
& (Join-Path $Pkg "repro\rebuild_final.ps1") -UseCached:$UseCached
$code = $LASTEXITCODE
Write-Output ("Elapsed: {0:N1} min, rebuild exit code {1}" -f ((Get-Date) - $t0).TotalMinutes, $code)

$ok = $true
if ($Audit) {
    $tempDir = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd("\").ToLowerInvariant() + "\"
    $pkgDir = $Pkg.ToLowerInvariant() + "\"
    $outside = @{}
    $nlines = 0
    if (Test-Path $log) {
        foreach ($line in [System.IO.File]::ReadAllLines($log, [System.Text.Encoding]::UTF8)) {
            $nlines++
            $parts = $line.Split("`t")
            if ($parts.Count -lt 4) { continue }
            $p = $parts[3].ToLowerInvariant()
            if ($p.StartsWith($pkgDir) -or $p.StartsWith($tempDir)) { continue }
            if (-not (Test-Path -LiteralPath $parts[3] -PathType Leaf)) { continue }   # e.g. torch.ops' virtual "_ops.py"
            $k = $parts[0] + "  " + $parts[3]
            if (-not $outside.ContainsKey($k)) { $outside[$k] = $parts[2] }
        }
    }
    $rep = @("Audit of $Pkg ($nlines log lines; skipped: the package, the Python install / venv, Windows, %TEMP%)")
    if ($outside.Count -eq 0) { $rep += "AUDIT OK: no file outside the package was opened" }
    else {
        $ok = $false
        $rep += "FILES OPENED OUTSIDE THE PACKAGE ($($outside.Count)):"
        foreach ($k in ($outside.Keys | Sort-Object)) { $rep += ("  " + $k + "   (by " + $outside[$k] + ")") }
    }
    [System.IO.File]::WriteAllLines($summary, [string[]]$rep, (New-Object System.Text.UTF8Encoding($true)))
    $rep | ForEach-Object { Write-Output $_ }
}
$got = if (Test-Path $out) { (Get-FileHash $out -Algorithm SHA256).Hash } else { "MISSING" }
if ($got -eq $expected) { Write-Output "FINAL OK: repro_out\$final is byte-identical ($got)" }
else { $ok = $false; Write-Output "FINAL MISMATCH: expected $expected, got $got" }
if ($ok) { Write-Output "ALL OK: the package rebuilds the final submission (Public 0.9289086) byte-identically"; exit 0 }
Write-Output "VERIFY FAILED"; exit 1
