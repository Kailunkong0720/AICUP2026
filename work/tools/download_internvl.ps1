# Download InternVL3_5-8B-HF weight shards with curl. ASCII-only: the target folder is derived from
# this script's location (a literal non-ASCII path is misread by Windows PowerShell 5.1).
$repo = "OpenGVLab/InternVL3_5-8B-HF"
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$d = Join-Path $root "models\InternVL3_5-8B-HF"
New-Item -ItemType Directory -Force $d | Out-Null
Set-Location $d
$procs = @()
foreach ($i in 1..4) {
    $f = "model-0000$i-of-00004.safetensors"
    $procs += Start-Process curl.exe -ArgumentList "-sS -L -C - --retry 20 --retry-delay 5 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -PassThru -WorkingDirectory $d
}
$procs | ForEach-Object { $_.WaitForExit() }
Get-ChildItem *.safetensors | Select-Object Name, Length
