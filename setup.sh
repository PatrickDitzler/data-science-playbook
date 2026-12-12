#!/usr/bin/env bash
# Set up the Data Science Playbook on macOS or Linux.
#
#   bash setup.sh          standard setup, under 1 GB
#   bash setup.sh --full   adds TensorFlow and PyTorch, about 2 GB more
#   bash setup.sh --gpu    the full setup, plus GPU builds where your system has them
#
# It checks for uv, installs the project with uv, then checks the result.
# It always asks you before it installs a tool.
cd "$(dirname "$0")" || exit 1

full=0; gpu=0
for arg in "$@"; do
    case "$arg" in
        --full) full=1 ;;
        --gpu) full=1; gpu=1 ;;
        *) echo "Unknown option $arg. Use --full, --gpu, or nothing."; exit 1 ;;
    esac
done

check_tool() {
    local name="$1" purpose="$2" install="$3"
    if command -v "$name" >/dev/null 2>&1; then echo "OK       $name"; return; fi
    echo "MISSING  $name. $purpose"
    echo "         The official install command is: $install"
    read -r -p "Install it now? (y/n) " answer
    case "$answer" in
        y|Y|yes) ;;
        *) echo "Install $name, then run this script again."; exit 1 ;;
    esac
    sh -c "$install"
    # The uv installer updates PATH only for new terminals. Add its folder here so this one finds uv.
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v "$name" >/dev/null 2>&1; then
        # The install command can fail without an error code, for example when curl is missing.
        echo "$name is still not found. If the install printed an error above, fix that first"
        echo "(the command needs curl). Then open a new terminal and run this script again."; exit 1
    fi
    installed=1
}

installed=0
echo "Checking tools..."
check_tool uv "uv installs Python and every library this project uses." \
    "curl -LsSf https://astral.sh/uv/install.sh | sh"

extras=(--extra app --extra boosting --extra nlp)
if [ "$full" = 1 ] && [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]; then
    # TensorFlow and PyTorch publish no builds for Intel Macs (see dskit/extras.py, no_build).
    echo; echo "TensorFlow and PyTorch publish no builds for Intel Macs."
    echo "So this installs the standard setup. Every notebook without them still runs."
    full=0; gpu=0
fi
if [ "$full" = 1 ]; then
    echo; echo "Full setup: this also downloads TensorFlow and PyTorch (about 2 GB more on disk)."
    extras+=(--extra deep --extra transformers --extra finetune)
fi
echo; echo "Installing Python and the libraries. The first run takes 5 to 10 minutes..."
if ! uv sync --inexact --locked "${extras[@]}"; then
    echo; echo "The install failed. Read the message above, fix it, and run this script again."; exit 1
fi

if [ "$gpu" = 1 ]; then
    venv="${UV_PROJECT_ENVIRONMENT:-.venv}"
    echo
    if [ "$(uname)" = "Darwin" ]; then
        echo "GPU on a Mac: PyTorch already uses the Mac's GPU (MPS)."
        echo "TensorFlow and XGBoost have no official Mac GPU builds, so they use the CPU."
    elif ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "No NVIDIA GPU found, so everything runs on the CPU. That always works."
        echo "Another GPU (AMD, Intel)? Open https://pytorch.org/get-started/locally/, pick Pip,"
        echo "Linux, and your GPU, and run its command as: uv pip install --python $venv ..."
        echo "Running this setup script again puts the standard build back."
    else
        # On Linux the locked PyTorch and XGBoost already include NVIDIA GPU support.
        # TensorFlow adds its GPU libraries with the [and-cuda] extra (tensorflow.org/install/pip).
        tf_version=$(uv run --no-sync python -c "from importlib.metadata import version; print(version('tensorflow'))")
        echo "Adding the GPU libraries for TensorFlow $tf_version..."
        if uv pip install --python "$venv" "tensorflow[and-cuda]==$tf_version"; then
            echo "GPU builds installed. uv.lock does not list these extra GPU libraries."
            echo "To go back to the CPU setup, delete the $venv folder and run this script again."
        else
            echo "The GPU install failed. The CPU setup still works. Read the message above."
        fi
    fi
fi

echo
if ! uv run poe doctor; then
    echo "Setup needs attention. Follow the fixes above, then run this script again."
    exit 1
fi

where="type these here, in this folder"
if [ "$installed" = 1 ]; then where="open a new terminal in this folder first, so it finds uv"; fi
cat <<EOF

Setup finished.

Next steps ($where):
  1. uv run dskit new 01-data-wrangling/explore_table attendance
  2. uv run dskit run projects/attendance/explore_table.py
     See README.md for the practice question and how to use your own data.
  3. uv run poe doctor    check the setup again at any time
EOF
exit 0
