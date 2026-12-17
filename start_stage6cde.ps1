$ErrorActionPreference='Stop'
$dir=Join-Path (Split-Path $PSScriptRoot) '实验数据存放（标记时间内容）\20261216_阶段6CDE夜间进化'
if(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -match 'stage6(credential_bootstrap|night|watch)\.py'}){throw 'Stage 6 already running'}
if((Test-Path "$dir/STOP") -or (Test-Path "$dir/summary.json") -or (Get-ChildItem "$dir/api/*.pending")){throw 'Check paused, completed or pending state'}
$secure=Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA 'RoCo\DeepSeek.dpapi')|ConvertTo-SecureString
$stamp=Get-Date -Format yyyyMMdd_HHmmss
try {
    $env:DEEPSEEK_API_KEY=[System.Net.NetworkCredential]::new('',$secure).Password
    $proc=Start-Process -FilePath (Resolve-Path "$PSScriptRoot/../.runtimes/python310/python.exe").Path -ArgumentList '-u','stage6credential_bootstrap.py' -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$dir/resume_$stamp.log" -RedirectStandardError "$dir/resume_error_$stamp.log" -WindowStyle Hidden -PassThru
    $proc.Id
} finally {
    Remove-Item Env:DEEPSEEK_API_KEY
    $secure.Dispose()
}
