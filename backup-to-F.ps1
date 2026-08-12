<#
.SYNOPSIS
    Mirrors the CSI thesis workspace, the Claude Code state and the user-level config
    to the external drive, so the machine can be rebuilt from F: alone.

.DESCRIPTION
    Five sections:
      A  workspace  C:\Users\javid\Documents\Javier\CSI  ->  <Dest>\workspace\CSI
      B  claude     C:\Users\javid\.claude               ->  <Dest>\home\.claude
      C  dotfiles   .claude.json, .gitconfig, .condarc, .wslconfig, VS Code user files
      D  env spec   conda env export / explicit list / pip freeze  (the env dir is NOT copied)
      E  bookkeeping  RESTORE.md, git state snapshot, LAST-BACKUP.txt

    Sections A and B use `robocopy /MIR`, so the destination is made to match the source
    exactly, including deletions. Each section writes into its own dedicated subfolder of
    <Dest>; nothing else on F: is touched.

.PARAMETER Dest
    Backup root. Default F:\Javier.

.PARAMETER DryRun
    Adds robocopy /L: lists what would be copied or deleted, writes nothing.

.PARAMETER SkipBulk
    Skips csi_isac\src\data and csi_isac\src\deepmimo_scenarios (~31 GB of regenerable
    datasets) for a fast source-and-docs-only sync. NOTE: with /MIR this does not delete
    an already-backed-up copy of those folders, it just leaves them untouched.

.PARAMETER NoStats
    Skips the post-run size/count walk of the destination (which takes ~30 s on a full tree).

.EXAMPLE
    .\backup-to-F.ps1 -DryRun
    .\backup-to-F.ps1 -SkipBulk
    .\backup-to-F.ps1
#>
[CmdletBinding()]
param(
    [string] $Dest = 'F:\Javier',
    [switch] $DryRun,
    [switch] $SkipBulk,
    [switch] $NoStats
)

$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------- paths ----
$Home_        = $env:USERPROFILE
$Workspace    = Join-Path $Home_ 'Documents\Javier\CSI'
$Repo         = Join-Path $Workspace 'csi_isac'
$ClaudeDir    = Join-Path $Home_ '.claude'
$VsCodeUser   = Join-Path $env:APPDATA 'Code\User'
$CondaRoot    = Join-Path $Home_ 'miniforge3'
$EnvName      = 'venv'

$DestWorkspace = Join-Path $Dest 'workspace\CSI'
$DestClaude    = Join-Path $Dest 'home\.claude'
$DestHome      = Join-Path $Dest 'home'
$DestVsCode    = Join-Path $Dest 'home\vscode'
$DestEnv       = Join-Path $Dest 'env'
$DestLogs      = Join-Path $Dest '_logs'

$Stamp   = Get-Date -Format 'yyyyMMdd-HHmmss'
$LogFile = Join-Path $DestLogs "backup-$Stamp.log"

# ------------------------------------------------------------- guardrails ----
# /MIR deletes on the destination. Never let it point at a drive root.
if ($Dest -match '^[A-Za-z]:\\?$') {
    throw "Refusing to run: -Dest '$Dest' is a drive root. /MIR would mirror-delete the whole drive."
}
$DestQualifier = (Split-Path $Dest -Qualifier) + '\'
if (-not (Test-Path $DestQualifier)) {
    throw "Drive $DestQualifier is not available. Connect the external drive and run again."
}
if (-not (Test-Path $Workspace)) { throw "Workspace not found: $Workspace" }

# ------------------------------------------------------------- utilities ----
$script:Failures = @()
$script:Sections = @()

function Write-Head {
    param([string] $Text)
    Write-Host ''
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
    Write-Host "  $Text" -ForegroundColor Cyan
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
}

function Invoke-Mirror {
    <# Robocopy /MIR wrapper with correct exit-code handling. #>
    param(
        [Parameter(Mandatory)] [string]   $Label,
        [Parameter(Mandatory)] [string]   $Source,
        [Parameter(Mandatory)] [string]   $Target,
        [string[]] $ExcludeDirs  = @(),
        [string[]] $ExcludeFiles = @()
    )

    Write-Head "$Label`n  $Source`n  -> $Target"

    $args = @($Source, $Target, '/MIR', '/XJ', '/R:2', '/W:2', '/NP', '/TEE', "/LOG+:$LogFile")
    if ($DryRun)              { $args += '/L' }
    if ($ExcludeDirs.Count)   { $args += '/XD'; $args += $ExcludeDirs }
    if ($ExcludeFiles.Count)  { $args += '/XF'; $args += $ExcludeFiles }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & robocopy.exe @args
    $code = $LASTEXITCODE
    $sw.Stop()

    # Robocopy: 0-7 = success (bit 0 copied, 1 extra, 2 mismatch, 3 = 1+2).
    #           >= 8 = at least one file or dir could not be copied.
    if ($code -ge 8) {
        $script:Failures += "$Label -> robocopy exit code $code (see $LogFile)"
        Write-Host "  FAILED (exit $code)" -ForegroundColor Red
    } else {
        Write-Host ("  ok (exit {0}, {1:n1}s)" -f $code, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    }
    $script:Sections += [pscustomobject]@{
        Section = $Label; Exit = $code; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1); Target = $Target
    }
}

function Copy-One {
    <# Best-effort copy of a single loose file; missing source is reported, not fatal. #>
    param([string] $Source, [string] $TargetDir, [string] $Label)
    if (-not (Test-Path -LiteralPath $Source)) {
        Write-Host "  - $Label : not present, skipped" -ForegroundColor DarkGray
        return
    }
    if ($DryRun) {
        Write-Host "  - $Label : would copy -> $TargetDir" -ForegroundColor DarkGray
        return
    }
    Copy-Item -LiteralPath $Source -Destination $TargetDir -Force
    Write-Host "  - $Label : copied" -ForegroundColor Green
}

function Get-TreeStats {
    param([string] $Path)
    if (-not (Test-Path -LiteralPath $Path)) { return 'not present' }
    try {
        $m = Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue |
             Measure-Object -Property Length -Sum
        return ('{0:n0} files, {1:n2} GB' -f $m.Count, ($m.Sum / 1GB))
    } catch {
        return 'unavailable'
    }
}

# --------------------------------------------------------------- prepare ----
$runStopwatch = [System.Diagnostics.Stopwatch]::StartNew()

foreach ($d in @($Dest, $DestLogs, $DestHome, $DestVsCode, $DestEnv)) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

Write-Host ''
Write-Host "CSI workspace backup" -ForegroundColor White
Write-Host "  destination : $Dest"
Write-Host "  log         : $LogFile"
if ($DryRun)   { Write-Host "  MODE        : DRY RUN - nothing will be written" -ForegroundColor Yellow }
if ($SkipBulk) { Write-Host "  MODE        : SKIP BULK - datasets and DeepMIMO scenarios excluded" -ForegroundColor Yellow }

$free = (Get-PSDrive -Name (Split-Path $Dest -Qualifier).TrimEnd(':')).Free
Write-Host ("  free on {0} : {1:n1} GB" -f (Split-Path $Dest -Qualifier), ($free / 1GB))

# ------------------------------------------------- A. workspace mirror ----
# CSI\memory is a JUNCTION into .claude\projects\...\memory. /XJ skips it; the notes
# themselves are backed up by section B. RESTORE.md documents recreating the link.
$wsExcludeDirs = @(
    (Join-Path $Workspace 'memory')
    '__pycache__'
    '.ipynb_checkpoints'
)
if ($SkipBulk) {
    $wsExcludeDirs += (Join-Path $Repo 'src\data')
    $wsExcludeDirs += (Join-Path $Repo 'src\deepmimo_scenarios')
}

Invoke-Mirror -Label 'A. workspace' -Source $Workspace -Target $DestWorkspace -ExcludeDirs $wsExcludeDirs

# ------------------------------------------------ B. Claude Code state ----
# Kept: projects\ (transcripts + the memory notes), plans\, file-history\, plugins\,
# history.jsonl, settings.json, .credentials.json.
$claudeExcludeDirs = @('cache', 'shell-snapshots', 'session-env', 'ide', 'downloads', 'tasks')

Invoke-Mirror -Label 'B. claude state' -Source $ClaudeDir -Target $DestClaude -ExcludeDirs $claudeExcludeDirs

# ----------------------------------------------------- C. loose config ----
Write-Head 'C. user-level config'
Copy-One (Join-Path $Home_ '.claude.json') $DestHome '.claude.json'
Copy-One (Join-Path $Home_ '.gitconfig')   $DestHome '.gitconfig'
Copy-One (Join-Path $Home_ '.condarc')     $DestHome '.condarc'
Copy-One (Join-Path $Home_ '.wslconfig')   $DestHome '.wslconfig'
Copy-One (Join-Path $Home_ '.npmrc')       $DestHome '.npmrc'

# The PowerShell profile carries the `mamba shell init` block. Without it `mamba activate`
# does not exist in a fresh shell, so the whole env workflow is dead on a restored machine.
Copy-One (Join-Path $Home_ 'Documents\WindowsPowerShell\profile.ps1') $DestHome 'powershell profile.ps1'

Copy-One (Join-Path $VsCodeUser 'settings.json')    $DestVsCode 'vscode settings.json'
Copy-One (Join-Path $VsCodeUser 'keybindings.json') $DestVsCode 'vscode keybindings.json'
if ((Test-Path (Join-Path $VsCodeUser 'snippets')) -and -not $DryRun) {
    Copy-Item -LiteralPath (Join-Path $VsCodeUser 'snippets') -Destination $DestVsCode -Recurse -Force
    Write-Host '  - vscode snippets : copied' -ForegroundColor Green
}
$codeCmd = Get-Command code -ErrorAction SilentlyContinue
if ($codeCmd -and -not $DryRun) {
    try {
        & code --list-extensions | Out-File -FilePath (Join-Path $DestVsCode 'extensions.txt') -Encoding utf8
        Write-Host '  - vscode extensions.txt : written' -ForegroundColor Green
    } catch {
        Write-Host '  - vscode extensions.txt : failed, skipped' -ForegroundColor DarkYellow
    }
} elseif (-not $codeCmd) {
    Write-Host '  - vscode extensions.txt : `code` not on PATH, skipped' -ForegroundColor DarkGray
}

# ------------------------------------------------------ D. env snapshot ----
# The 5 GB miniforge env itself is deliberately NOT copied: conda envs hardcode absolute
# paths and do not relocate reliably. These specs are what actually rebuild it.
Write-Head 'D. conda env spec'
Copy-One (Join-Path $Repo 'venv.txt') $DestEnv 'venv.txt'

if (-not $DryRun) {
    $condaBat = Join-Path $CondaRoot 'condabin\conda.bat'
    if (-not (Test-Path $condaBat)) {
        $cc = Get-Command conda -ErrorAction SilentlyContinue
        if ($cc) { $condaBat = $cc.Source } else { $condaBat = $null }
    }
    if ($condaBat) {
        try {
            & $condaBat env export -n $EnvName |
                Out-File -FilePath (Join-Path $DestEnv 'venv-environment.yml') -Encoding utf8
            Write-Host '  - venv-environment.yml : written' -ForegroundColor Green
        } catch { Write-Host '  - venv-environment.yml : failed' -ForegroundColor DarkYellow }
        try {
            & $condaBat list -n $EnvName --explicit |
                Out-File -FilePath (Join-Path $DestEnv 'venv-explicit.txt') -Encoding utf8
            Write-Host '  - venv-explicit.txt : written' -ForegroundColor Green
        } catch { Write-Host '  - venv-explicit.txt : failed' -ForegroundColor DarkYellow }
    } else {
        Write-Host '  - conda not found, env export skipped' -ForegroundColor DarkYellow
    }

    $envPython = Join-Path $CondaRoot "envs\$EnvName\python.exe"
    if (Test-Path $envPython) {
        try {
            & $envPython -m pip freeze |
                Out-File -FilePath (Join-Path $DestEnv 'venv-pip-freeze.txt') -Encoding utf8
            Write-Host '  - venv-pip-freeze.txt : written' -ForegroundColor Green
        } catch { Write-Host '  - venv-pip-freeze.txt : failed' -ForegroundColor DarkYellow }
    } else {
        Write-Host "  - $envPython not found, pip freeze skipped" -ForegroundColor DarkYellow
    }
}

# ------------------------------------------------------ E. bookkeeping ----
Write-Head 'E. bookkeeping'
Copy-One (Join-Path $Workspace 'RESTORE.md') $Dest 'RESTORE.md'

$gitLog = 'git not available'
$gitStatus = ''
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git -and (Test-Path (Join-Path $Repo '.git'))) {
    $gitLog    = (& git -C $Repo log -1 --format='%h %ad %s' --date=short) -join "`n"
    $gitStatus = (& git -C $Repo status --short) -join "`n"
}

if (-not $DryRun) {
    $statWorkspace = 'skipped (-NoStats)'
    $statClaude    = 'skipped (-NoStats)'
    if (-not $NoStats) {
        Write-Host '  measuring destination (this walks the whole tree)...' -ForegroundColor DarkGray
        $statWorkspace = Get-TreeStats $DestWorkspace
        $statClaude    = Get-TreeStats $DestClaude
    }

    $sectionLines = ($script:Sections | ForEach-Object {
        "  {0,-18} exit {1,-3} {2,8:n1}s   {3}" -f $_.Section, $_.Exit, $_.Seconds, $_.Target
    }) -join "`n"

    $report = @"
CSI backup - last run
=====================
when         : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
machine      : $env:COMPUTERNAME
user         : $env:USERNAME
mode         : $(if ($SkipBulk) { 'SkipBulk (datasets + deepmimo_scenarios not synced)' } else { 'full mirror' })
destination  : $Dest
log          : $LogFile
elapsed      : $([math]::Round($runStopwatch.Elapsed.TotalMinutes, 1)) min

sections
$sectionLines

sizes on destination
  workspace\CSI   : $statWorkspace
  home\.claude    : $statClaude

source paths mirrored
  $Workspace
  $ClaudeDir

git state of csi_isac at backup time
  HEAD: $gitLog
  git status --short ($((($gitStatus -split "`n") | Where-Object { $_ -ne '' }).Count) entries):
$(($gitStatus -split "`n" | ForEach-Object { "    $_" }) -join "`n")

failures
$(if ($script:Failures.Count) { ($script:Failures | ForEach-Object { "  $_" }) -join "`n" } else { '  none' })
"@
    $report | Out-File -FilePath (Join-Path $Dest 'LAST-BACKUP.txt') -Encoding utf8
    Write-Host '  - LAST-BACKUP.txt : written' -ForegroundColor Green
}

# ------------------------------------------------------------- summary ----
$runStopwatch.Stop()
Write-Head 'summary'
$script:Sections | Format-Table Section, Exit, Seconds -AutoSize | Out-String | Write-Host
Write-Host ("elapsed: {0:n1} min" -f $runStopwatch.Elapsed.TotalMinutes)

if ($script:Failures.Count) {
    Write-Host ''
    Write-Host 'FAILURES:' -ForegroundColor Red
    $script:Failures | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    exit 1
}

if ($DryRun) {
    Write-Host 'Dry run complete - nothing was written.' -ForegroundColor Yellow
} else {
    Write-Host 'Backup complete.' -ForegroundColor Green
}
exit 0
