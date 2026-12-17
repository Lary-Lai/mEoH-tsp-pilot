$ErrorActionPreference='Stop'
$dir=Join-Path (Split-Path $PSScriptRoot) '实验数据存放（标记时间内容）\20261217_阶段7夜间角色路由EoH/正式重跑'
if(Test-Path "$dir/STOP"){throw 'Paused'}
if(Test-Path "$dir/summary.json"){throw 'Already completed'}
$running=Get-CimInstance Win32_Process -Filter "Name='python.exe'"
if($running | Where-Object {$_.CommandLine -match 'stage7night_verified.py'}){throw 'already running'}
$stamp=Get-Date -Format yyyyMMdd_HHmmss
function Start-StageSevenJob($job) {
 $p=Start-Process -FilePath (Resolve-Path "$PSScriptRoot/../.runtimes/python310/python.exe").Path -ArgumentList '-u',"$job.py" -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$dir/${job}_$stamp.log" -RedirectStandardError "$dir/${job}_err_$stamp.log" -WindowStyle Hidden -PassThru
 $p.Id
}
if(!(Test-Path "$dir/B_summary.json") -and !($running|Where-Object {$_.CommandLine -match 'stage7b.py'})){ throw "Missing B"; Start-Sleep -Seconds 12 }
$secure=Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA 'RoCo\DeepSeek.dpapi')|ConvertTo-SecureString
try{
 $env:DEEPSEEK_API_KEY=[System.Net.NetworkCredential]::new('',$secure).Password
 Start-StageSevenJob stage7night_verified
}finally{Remove-Item Env:DEEPSEEK_API_KEY; $secure.Dispose()}
