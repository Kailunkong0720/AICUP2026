# Download a HF repo with curl (parallel shards). ASCII-only.
# usage: powershell -File download_vlm.ps1 <repo> <folder-name>
param([string]$repo, [string]$name)
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$d = Join-Path $root ("models\" + $name)
New-Item -ItemType Directory -Force $d | Out-Null
Set-Location $d
$info = curl.exe -s "https://huggingface.co/api/models/$repo" | ConvertFrom-Json
$files = $info.siblings | ForEach-Object { $_.rfilename } | Where-Object {
    $_ -ne ".gitattributes" -and $_ -notmatch "\.(gif|png|jpeg|jpg|ipynb)$" -and $_ -ne "consolidated.safetensors" }
foreach ($f in ($files | Where-Object { $_ -notlike "*.safetensors" })) {
    Start-Process curl.exe -ArgumentList "-sS -L --retry 10 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -Wait -WorkingDirectory $d
}
$procs = @()
foreach ($f in ($files | Where-Object { $_ -like "*.safetensors" })) {
    $procs += Start-Process curl.exe -ArgumentList "-sS -L -C - --retry 20 --retry-delay 5 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -PassThru -WorkingDirectory $d
}
$procs | ForEach-Object { $_.WaitForExit() }
Get-ChildItem | Select-Object Name, Length
"DONE"
