# Setup details

The [README](../README.md) has the steps to set it up.
This page has the details behind them.

## What the setup script does

It checks for [uv](glossary.md#tools-and-set-up), the tool that installs Python and the project's libraries, and offers to install it if it is missing.
The script then sets up Python, installs the standard libraries into a folder inside the project, and runs `uv run poe doctor` to check that everything works.
If the script installed uv, open a new terminal before you type the next steps, so the terminal finds uv.

You never need to create or switch on a Python environment yourself.
`uv run` uses the one the setup made.

## Size, and the deep learning extras

Last checked: December 2026.
Library sizes and builds change with each release.

The standard setup is under 1 GB.
The neural network and fine-tuning notebooks need TensorFlow and PyTorch.
They add about 2 GB on Windows and macOS.
On Linux, PyTorch comes with its NVIDIA GPU libraries, a download of about 2.3 GB more and several GB on disk.
Add them with `setup.ps1 -Full` on Windows or `bash setup.sh --full` on macOS and Linux.

## CPU or GPU

Every notebook runs on a CPU, the computer's main processor.
A GPU, a graphics chip that speeds up neural-network training, only makes the neural network and fine-tuning notebooks faster.
`uv run poe doctor` says whether it found a GPU, which libraries can use it, and what `auto` picks.
A notebook's `DEVICE` setting, or the `DSKIT_DEVICE` environment variable, picks `auto`, `cpu`, or `gpu`.
An environment variable is a named setting you give a program from the terminal.
`auto` uses a GPU when the installed library reports one, and the CPU otherwise.

Add `--gpu` (`-Gpu` on Windows) to the setup command.
It installs the full setup.
On Linux with an NVIDIA GPU it also adds TensorFlow's GPU libraries.
Elsewhere it prints what each library needs for a GPU on your system.
Each library's own page gives the exact install command for your GPU: [PyTorch](https://pytorch.org/get-started/locally/), [TensorFlow](https://www.tensorflow.org/install/pip), and [XGBoost](https://xgboost.readthedocs.io/en/stable/install.html).

Results can differ a little between a CPU and a GPU.
The saved notebooks give you a reference for comparison.
Different inputs, hardware, or library versions can change the numbers.
See [local or cloud](local-vs-cloud.md) for running on rented machines.

## Details for developers

* **Python 3.13.**
  Every library in the project installs and imports on it, including Keras and TensorFlow.
  Newer versions are not tested.
* **Keras 3 on the TensorFlow backend.**
  Keras builds the neural networks, and TensorFlow is the engine that runs them.
  TensorFlow offers Windows builds for Python 3.13, so it is the default.
  `dskit.deep` sets `KERAS_BACKEND` before Keras loads.
  You can switch to `torch`, also installed for the transformer example, without changing any model code.
* **Fine-tuning works on a CPU.**
  On Windows the lock file picks the CPU build of PyTorch.
  On macOS it uses the Mac's GPU when there is one, and on Linux an NVIDIA GPU.
  The fine-tuning examples take from minutes on a GPU to under an hour on a CPU.
  Each one times a training step first and prints its estimate.
  `DSKIT_THREADS` limits how many CPU threads PyTorch uses, so the computer stays usable while it trains.
* **Intel Macs.**
  TensorFlow and PyTorch have no builds for Intel Macs.
  There the setup installs the standard parts only.
* **Pretrained models.**
  Base models download from Hugging Face on first use and are cached.
  Fine-tuned weights and adapters go to the output folder (`DSKIT_OUTPUT_DIR`), which git ignores.
  They are never committed.
* **Versions.**
  `pyproject.toml` lists libraries without fixed versions.
  `uv.lock` pins the exact ones, so every machine gets the same environment.

## If something looks wrong

A ZIP download supports the app and project commands.
Use a Git clone for development so the writing and privacy checks can inspect tracked files and history.

Run `uv run poe doctor`.
It lists what is installed and gives the exact command that fixes anything missing.
