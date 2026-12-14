# Download a HF repo with curl (parallel shards) into a given folder (11/17: C: is too small for 38B models). ASCII-only.
# usage: powershell -File download_vlm_to.ps1 <repo> <dest-folder>
# 11/18: curl can exit early after its retries (3 of 16 InternVL-38B shards were incomplete but "DONE" was printed)
#        -> resume (-C -) until every shard's safetensors header covers the whole file, at most 10 rounds.
param([string]$repo, [string]$dest)
New-Item -ItemType Directory -Force $dest | Out-Null
Set-Location $dest
$info = curl.exe -s "https://huggingface.co/api/models/$repo" | ConvertFrom-Json
$files = $info.siblings | ForEach-Object { $_.rfilename } | Where-Object {
    $_ -ne ".gitattributes" -and $_ -notmatch "\.(gif|png|jpeg|jpg|ipynb)$" -and $_ -ne "consolidated.safetensors" }
foreach ($f in ($files | Where-Object { $_ -notlike "*.safetensors" })) {
    $sub = Split-Path $f -Parent
    if ($sub) { New-Item -ItemType Directory -Force (Join-Path $dest $sub) | Out-Null }
    Start-Process curl.exe -ArgumentList "-sS -L --retry 10 -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -Wait -WorkingDirectory $dest
}
function Complete($f) {
    # safetensors: 8-byte header length + JSON header + data; complete when the largest data offset reaches the file end
    if (-not (Test-Path $f)) { return $false }
    $fs = [IO.File]::OpenRead((Join-Path $dest $f))
    try {
        $b = New-Object byte[] 8; [void]$fs.Read($b, 0, 8); $n = [BitConverter]::ToUInt64($b, 0)
        if ($n -gt 100MB -or $fs.Length -lt 8 + $n) { return $false }
        $h = New-Object byte[] $n; [void]$fs.Read($h, 0, $n)
        $j = [Text.Encoding]::UTF8.GetString($h) | ConvertFrom-Json
        $end = 0
        foreach ($p in $j.PSObject.Properties) { if ($p.Name -ne "__metadata__") { $e = [int64]$p.Value.data_offsets[1]; if ($e -gt $end) { $end = $e } } }
        return ($fs.Length -eq 8 + $n + $end)
    } catch { return $false } finally { $fs.Close() }
}
$shards = @($files | Where-Object { $_ -like "*.safetensors" })
for ($round = 1; $round -le 10; $round++) {
    $todo = @($shards | Where-Object { -not (Complete $_) })
    "round $round : $($todo.Count) shard(s) to (re)download"
    if ($todo.Count -eq 0) { break }
    $procs = @()
    foreach ($f in $todo) {
        $procs += Start-Process curl.exe -ArgumentList "-sS -L -C - --retry 50 --retry-delay 5 --retry-all-errors -o $f https://huggingface.co/$repo/resolve/main/$f" -NoNewWindow -PassThru -WorkingDirectory $dest
    }
    $procs | ForEach-Object { $_.WaitForExit() }
}
Get-ChildItem | Select-Object Name, Length
$bad = @($shards | Where-Object { -not (Complete $_) })
if ($bad.Count -eq 0) { "DONE" } else { "INCOMPLETE: " + ($bad -join ", ") }
