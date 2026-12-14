# Download OpenGVLab/InternVL3_5-14B-HF with curl. ASCII-only; target folder derived from this script's location.
$repo = "OpenGVLab/InternVL3_5-14B-HF"
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$d = Join-Path $root "models\InternVL3_5-14B-HF"
New-Item -ItemType Directory -Force $d | Out-Null
Set-Location $d
$info = curl.exe -s "https://huggingface.co/api/models/$repo" | ConvertFrom-Json
$files = $info.siblings | ForEach-Object { $_.rfilename } | Where-Object { $_ -notlike "examples/*" -and $_ -ne ".gitattributes" }
foreach ($f in ($files | Where-Object { $_ -notlike "*.safetensors" })) {
    Start-Process curl.exe -ArgumentList "-sS -L --retry 10 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -Wait -WorkingDirectory $d
}
$procs = @()
foreach ($f in ($files | Where-Object { $_ -like "*.safetensors" })) {
    $procs += Start-Process curl.exe -ArgumentList "-sS -L -C - --retry 20 --retry-delay 5 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -PassThru -WorkingDirectory $d
}
$procs | ForEach-Object { $_.WaitForExit() }
Get-ChildItem | Select-Object Name, Length
