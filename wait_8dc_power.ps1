$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$o='D:/Roco/实验数据存放（标记时间内容）/20261218_阶段8D-C1至D'
Add-Type -AssemblyName System.Windows.Forms
$n=0
while($n -lt 3){
 if((Test-Path "$o/STOP") -or (Get-Content "$o/state.json" -Raw|ConvertFrom-Json).stage -ne 'paused'){exit}
 if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){$n++}else{$n=0}
 if($n -lt 3){Start-Sleep -Seconds 10}
}
$secure=Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA 'RoCo\DeepSeek.dpapi')|ConvertTo-SecureString
try{
 $env:DEEPSEEK_API_KEY=[System.Net.NetworkCredential]::new('',$secure).Password
 Start-Process -FilePath (Resolve-Path ../.runtimes/python310/python.exe).Path -ArgumentList '-u','stage8dc_run.py' -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$o/resume.log" -RedirectStandardError "$o/resume_error.log" -WindowStyle Hidden -Wait
}finally{Remove-Item Env:DEEPSEEK_API_KEY;$secure.Dispose()}
