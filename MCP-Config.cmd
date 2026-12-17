@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $root=(Get-Location).Path; $config=@{mcpServers=@{'mechcore-rs'=@{command=(Get-Item -LiteralPath '.\mechcore.exe').FullName;args=@('mcp');env=@{MECHCORE_WORKSPACE_DIR=$root}}}}; $path=Join-Path $root 'mcp_config.local.json'; [IO.File]::WriteAllText($path,($config | ConvertTo-Json -Depth 6),[Text.UTF8Encoding]::new($false)); Write-Host $path"
if errorlevel 1 goto failed
echo MCP configuration saved as mcp_config.local.json.
if /i not "%~1"=="--check" pause
popd
exit /b 0
:failed
echo Configuration failed. Check the folder and write permissions.
if /i not "%~1"=="--check" pause
popd
exit /b 1
