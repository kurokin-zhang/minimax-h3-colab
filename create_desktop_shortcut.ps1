Param(
    [string]$ShortcutName = "MiniMax H3 工作台.lnk",
    [string]$DesktopDir = [Environment]::GetFolderPath("Desktop")
)

$ErrorActionPreference = "Stop"

$repoDir = $PSScriptRoot
$targetBat = Join-Path $repoDir "启动H3工作台.bat"
if (-not (Test-Path -LiteralPath $targetBat)) {
    throw "未找到启动脚本：$targetBat"
}

if (-not (Test-Path -LiteralPath $DesktopDir)) {
    throw "未找到桌面目录：$DesktopDir"
}

$shortcutPath = Join-Path $DesktopDir $ShortcutName
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $targetBat
$shortcut.WorkingDirectory = $repoDir
$shortcut.WindowStyle = 7
$shortcut.Description = "启动 MiniMax H3 本机视频工作台（http://127.0.0.1:8765）"
$shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,115"
$shortcut.Save()

Write-Output "已创建桌面快捷方式：$shortcutPath"
Write-Output "  目标脚本：$targetBat"
Write-Output "  工作目录：$repoDir"
