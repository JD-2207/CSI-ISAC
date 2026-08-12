# Rebuilding this machine from `F:\Javier`

This drive holds a complete, current copy of the CSI-ISAC thesis workspace, the Claude Code
state (settings, conversation history, memory notes) and the user-level config needed to get
back to a working setup on a fresh Windows install.

Refresh it by running `F:\Javier\run-backup.cmd` (or
`powershell -File C:\Users\javid\Documents\Javier\CSI\backup-to-F.ps1`).
`LAST-BACKUP.txt` at the root says when it last ran and what state the git repo was in.

## What is on the drive

```
F:\Javier\
  RESTORE.md            this file
  run-backup.cmd        launcher for the backup script
  LAST-BACKUP.txt       timestamp, sizes, git state of the last run
  _logs\                one robocopy log per run
  workspace\CSI\        the whole workspace, incl. csi_isac\.git, checkpoints, datasets
  home\
    .claude\            Claude Code state: settings, transcripts, plans, memory notes
    .claude.json        project registry / MCP config
    .gitconfig  .condarc  .wslconfig
    profile.ps1         PowerShell profile (contains the mamba shell-init block)
    vscode\             settings.json, keybindings.json, snippets\, extensions.txt
  env\
    venv.txt                 the human-readable requirement list
    venv-environment.yml     conda env export
    venv-explicit.txt        conda list --explicit (exact builds)
    venv-pip-freeze.txt      pip freeze inside the env
F:\Javier_old\          the previous, hand-made backup from the "Fernando" machine (superseded)
```

The 5 GB conda env directory itself is **not** copied — conda environments hardcode absolute
paths and do not survive relocation. `env\` holds the specs that rebuild it.

## Restore, in order

### 1. Install the base tools

- **Git** + **Git LFS** (`git lfs install`)
- **Miniforge** to `%USERPROFILE%\miniforge3`
- **VS Code**
- **Claude Code**
- **NVIDIA driver — pin version 560.94.** This matters: Sionna RT's OptiX backend needs a
  CUDA-12.6-era driver. Newer drivers (610.x / CUDA 13.3) break the OptiX PTX compile. The
  harmless `jitc_llvm_init failed` warning about the unused CPU backend can be ignored.

### 2. Restore the workspace

```powershell
robocopy F:\Javier\workspace\CSI "$env:USERPROFILE\Documents\Javier\CSI" /E /R:2 /W:2
```

### 3. Restore the Claude Code state

```powershell
robocopy F:\Javier\home\.claude "$env:USERPROFILE\.claude" /E /R:2 /W:2
Copy-Item F:\Javier\home\.claude.json "$env:USERPROFILE\.claude.json"
Copy-Item F:\Javier\home\.gitconfig,F:\Javier\home\.condarc,F:\Javier\home\.wslconfig $env:USERPROFILE
New-Item -ItemType Directory "$env:USERPROFILE\Documents\WindowsPowerShell" -Force | Out-Null
Copy-Item F:\Javier\home\profile.ps1 "$env:USERPROFILE\Documents\WindowsPowerShell\profile.ps1"
```

`profile.ps1` is the `mamba shell init` block. Restore it **before** step 6, otherwise
`mamba activate` does not exist in a new shell. It hardcodes `C:\Users\javid\miniforge3` — edit
those two paths if the username changed.

`.claude\.credentials.json` is included, so Claude Code should already be logged in. If it is
not, run `claude` and log in again — nothing else depends on it.

**If the username or workspace path changed**, the per-project folder under `.claude\projects\`
must be renamed to match. The folder name is the workspace path with `:` and `\` replaced by
`-`. The current one is:

```
.claude\projects\c--Users-javid-Documents-Javier-CSI\
```

For a user `alice` with the workspace at the same relative place it becomes
`c--Users-alice-Documents-Javier-CSI`. Rename the folder; otherwise Claude Code starts with an
empty history and cannot see the memory notes.

### 4. Recreate the `memory` junction

`CSI\memory` is a directory junction into the Claude memory folder, not a real directory. The
backup skips it (the notes live in `.claude\projects\...\memory\` and are restored by step 3),
so recreate the link:

```powershell
$ws  = "$env:USERPROFILE\Documents\Javier\CSI"
$key = "c--Users-$env:USERNAME-Documents-Javier-CSI"
$tgt = "$env:USERPROFILE\.claude\projects\$key\memory"
if (Test-Path "$ws\memory") { Remove-Item "$ws\memory" -Force }
New-Item -ItemType Junction -Path "$ws\memory" -Target $tgt
```

Check it: `Get-ChildItem "$ws\memory\MEMORY.md"` should resolve.

### 5. Restore VS Code config

```powershell
Copy-Item F:\Javier\home\vscode\settings.json,F:\Javier\home\vscode\keybindings.json `
          "$env:APPDATA\Code\User\"
Copy-Item F:\Javier\home\vscode\snippets "$env:APPDATA\Code\User\" -Recurse
Get-Content F:\Javier\home\vscode\extensions.txt | ForEach-Object { code --install-extension $_ }
```

### 6. Rebuild the Python environment

One **single combined env named `venv`** — not the two-env split the inherited README
describes. It holds Sionna 2.0.1 RT (Mitsuba / Dr.Jit backend, no TensorFlow) together with
PyTorch + CUDA 12.6.

```powershell
mamba.exe shell hook -s powershell | Out-String | Invoke-Expression
mamba env create -n venv -f F:\Javier\env\venv-environment.yml
```

If that fails on pinned builds (common across machines or over time), fall back to creating an
empty env and installing from the relaxed list:

```powershell
mamba create -n venv python=3.11
mamba activate venv
pip install -r "$env:USERPROFILE\Documents\Javier\CSI\csi_isac\venv.txt"
```

`env\venv-explicit.txt` has the exact conda build strings if an identical rebuild is needed;
`env\venv-pip-freeze.txt` has the exact pip versions.

### 7. Verify

```powershell
mamba activate venv
python -c "import torch, sionna; print(torch.__version__, torch.cuda.is_available(), sionna.__version__)"
cd "$env:USERPROFILE\Documents\Javier\CSI\csi_isac\src"
python exp\rt_smoke_test.py
```

Expect CUDA `True` and the Sionna RT smoke test to trace without an OptiX PTX error. An OptiX
failure almost always means the graphics driver is newer than 560.94.

## What is deliberately NOT on this drive

Everything here is either re-downloadable or recreated automatically — but know the list, so a
restore is not a surprise:

- **Installers**: Git, Git LFS, miniforge, VS Code, Claude Code, the NVIDIA 560.94 driver.
- **The conda env directory** (`miniforge3\envs\venv`, 5 GB) — rebuilt from `env\` in step 6.
- **VS Code extension binaries** — only the id list, `home\vscode\extensions.txt`, is stored.
- **Claude Code's own binary and install state** (`~\.local\bin\claude.exe`,
  `~\.local\share\claude`, `~\.local\state\claude`) — recreated by the installer.
- **Git / GitHub credentials.** None are cached on this machine today (no credential helper is
  configured), so the first `git push` will prompt for auth regardless.
- **Anything outside `Documents\Javier\CSI`** — the backup covers that one workspace, the
  Claude state, and the config files listed above. Other personal data is not included.
- **Windows itself**: OS settings, drivers, installed programs, PATH entries.

## Notes on the git repo

`csi_isac\.git` is included in the backup, so history and config come back intact. Be aware of
its state: `origin` points at the upstream `jmoraispk/StochasticRTcomparison`, HEAD is an old
upstream commit, and the current thesis work is **uncommitted** — most source files are
untracked. The user's own repo is `JD-2207/CSI-ISAC` and has a different layout from this
workspace.

That means **the file mirror on F:, not git, is the authoritative backup of the source.**
`LAST-BACKUP.txt` records the `git status --short` at backup time so a restored tree can be
compared against it.
