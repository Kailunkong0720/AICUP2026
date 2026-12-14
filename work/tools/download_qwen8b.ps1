# Download Qwen3-VL-8B-Instruct with curl (huggingface_hub stalls on this machine). ASCII-only.
$d = "C:\AICUP_太陽面板\models\Qwen3-VL-8B-Instruct"
Set-Location $d
$env:HF_HUB_DISABLE_XET = "1"
& "C:\AICUP_太陽面板\.venv\Scripts\python" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-8B-Instruct', local_dir='.', ignore_patterns=['*.safetensors'])"
$u = "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main"
$procs = @()
foreach ($i in 1..4) {
    $f = "model-0000$i-of-00004.safetensors"
    $procs += Start-Process curl.exe -ArgumentList "-sS -L -C - --retry 20 --retry-delay 5 -o $f $u/$f" -NoNewWindow -PassThru
}
$procs | ForEach-Object { $_.WaitForExit() }
Get-ChildItem *.safetensors | Select-Object Name, Length
