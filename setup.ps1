# Set up the Data Science Playbook on Windows.
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1         standard setup, under 1 GB
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Full   adds TensorFlow and PyTorch, about 2 GB more
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Gpu    the full setup, plus how to get GPU builds
#
# --full and --gpu work too, as on macOS and Linux.
# It checks for uv, installs the project with uv, then checks the result.
# It always asks you before it installs a tool.
param([switch]$Full, [switch]$Gpu, [Parameter(ValueFromRemainingArguments = $true)]$Rest)
Set-Location $PSScriptRoot
$script:Installed = $false

foreach ($arg in $Rest) {
    if ($arg -eq "--full") { $Full = $true }
    elseif ($arg -eq "--gpu") { $Gpu = $true }
    else { Write-Host "Unknown option $arg. Use -Full, -Gpu, or nothing."; exit 1 }
}
if ($Gpu) { $Full = $true }

function Test-Tool($Name, $Purpose, $Install) {
    if (Get-Command $Name -ErrorAction SilentlyContinue) { Write-Host "OK       $Name"; return }
    Write-Host "MISSING  $Name. $Purpose"
    Write-Host "         The official install command is: $Install"
    $answer = Read-Host "Install it now? (y/n)"
    if ($answer -notin "y", "yes") { Write-Host "Install $Name, then run this script again."; exit 1 }
    Invoke-Expression $Install
    # The installer updates PATH only for new windows. Add its folder so this one finds the tool.
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        Write-Host "$Name is still not found. If the install printed an error above, fix that first."
        Write-Host "Then open a new terminal and run this script again."
        exit 1
    }
    $script:Installed = $true
}

Write-Host "Checking tools..."
Test-Tool "uv" "uv installs Python and every library this project uses." `
    'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'

$extras = @("--extra", "app", "--extra", "boosting", "--extra", "nlp")
if ($Full) {
    Write-Host "`nFull setup: this also downloads TensorFlow and PyTorch (about 2 GB more on disk)."
    $extras += @("--extra", "deep", "--extra", "transformers", "--extra", "finetune")
}
Write-Host "`nInstalling Python and the libraries. The first run takes 5 to 10 minutes..."
uv sync --inexact --locked @extras
if ($LASTEXITCODE -ne 0) { Write-Host "`nThe install failed. Read the message above, fix it, and run this script again."; exit 1 }

if ($Gpu) {
    # Each library's own install page says which GPU build fits your GPU and driver.
    $venv = if ($env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT } else { ".venv" }
    $torchVersion = uv run --no-sync python -c "from importlib.metadata import version; print(version('torch').split('+')[0])"
    Write-Host @"

Using a GPU on Windows. Everything already works on the CPU.
* PyTorch: the installed build uses the CPU. Open https://pytorch.org/get-started/locally/,
  pick Pip, Windows, and your GPU. Copy the --index-url it shows, then run:
    uv pip install --python $venv --reinstall-package torch torch==$torchVersion --index-url <that URL>
  Running this setup script again puts the CPU build back.
* XGBoost: the installed build already uses an NVIDIA GPU when it finds one.
* Keras: TensorFlow has no GPU build for native Windows, so Keras uses the CPU here.
  For a GPU, run the project inside WSL2, the Linux built into Windows: bash setup.sh --gpu
"@
}

Write-Host ""
uv run poe doctor
if ($LASTEXITCODE -ne 0) {
    Write-Host "Setup needs attention. Follow the fixes above, then run this script again."
    exit 1
}

$where = "type these here, in this folder"
if ($script:Installed) { $where = "open a new terminal in this folder first, so it finds uv" }
Write-Host @"

Setup finished.

Next steps ($where):
  1. uv run dskit new 01-data-wrangling/explore_table attendance
  2. uv run dskit run projects/attendance/explore_table.py
     See README.md for the practice question and how to use your own data.
  3. uv run poe doctor    check the setup again at any time
"@
