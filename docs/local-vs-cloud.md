# Local or cloud: where should this run?

Most work in this repo runs fine on a laptop.
This page explains when you need more, and shows that the same project runs in every place without being rewritten.
The worked examples are in the [cloud folder](../cloud/README.md).

## Three places a run can happen

* **Local.**
  Your own laptop or desktop.
  The data sits on your disk.
  You start a run by typing a command, and the results appear in the project folder.
* **One cloud machine.**
  A computer you rent by the hour from a cloud company.
  It can have far more memory or a GPU.
  You connect to it over the internet, copy your data up, run the same command, and copy the results back.
* **A cluster.**
  Many machines shared by a team or a university.
  You log in to a shared front machine, but you do not run the work there.
  You hand a job script to a scheduler.
  It waits in a queue, then runs on whichever machine is free.

## What changes

| | Local | One cloud machine | Cluster |
|---|---|---|---|
| Where the data lives | your disk | a disk attached to the machine, or cloud storage | a shared disk all machines can read |
| How much compute | your CPU, maybe a small GPU | as much as you pay for, one machine | many machines, shared with others |
| Cost | nothing extra | you pay for every hour it is switched on | often free to you, but you wait in a queue |
| How you start a run | type a command | connect with ssh (a terminal on the remote machine), then type the same command | submit a job script |
| How you get results back | they are already there | copy them down, or save to cloud storage | read them from the shared disk |

## What stays the same

* **The code.**
  Run a copied project with `uv run dskit run <file>` or [build a published notebook](commands.md#run-an-example).
* **The CONFIG cell.**
  You can change any CONFIG value without editing the file.
  Use `--set KEY=VALUE` on the command line, or an environment variable named `DSKIT_SET_<KEY>`.
  A job can change the data path, the size, or the device this way.
  Every template has a CONFIG cell.
* **The folders.**
  `DSKIT_DATA_DIR` says where the data is (default: the data folder).
  `DSKIT_OUTPUT_DIR` says where results and trained models go (default: data/outputs).
  Pointing a run at a mounted cloud disk is one setting.
  If you set only `DSKIT_DATA_DIR`, outputs go to `outputs/` inside it.
* **The device.**
  `DSKIT_DEVICE` can be `auto`, `cpu`, or `gpu`.
  It overrides `DEVICE` in the CONFIG cell.
  `auto` uses a GPU if one is usable, otherwise the CPU.
* **The environment.**
  `uv.lock` pins every library version.
  The setup command builds the same environment on every machine.
  `--gpu` adds GPU libraries on Linux with NVIDIA, and prints the steps for other systems.

Results can differ a little between a CPU and a GPU, in the last few decimal places.
That is normal.
The saved outputs give a reference for comparison.
Hardware, software, and inputs can change the numbers.

## Do I need Docker?

No. The setup command alone is enough on your own computer and on one cloud machine.
Docker packs work into a container: a sealed box holding the code and every library it needs.
The box runs the same way on any computer that has Docker.
A container image is that box saved, ready to start.
Some clusters and cloud services accept work only as an image.
If yours does, start from [cloud/Dockerfile](../cloud/Dockerfile).
Get Docker from its own [install page](https://docs.docker.com/get-started/get-docker/).

## Which one do I need?

| Your situation | Use |
|---|---|
| Learning, small data, any template except fine-tuning | local |
| Data fits in memory but a run takes hours | one cloud machine with more CPUs |
| Fine-tuning a model, or a neural network on images or text | one cloud machine with a GPU, or a hosted notebook service |
| You want to try a GPU for free or cheaply, for a short time | a hosted notebook service |
| Many runs at once (different settings or datasets), or a team shares machines | a cluster |
| Data too big for one machine's memory | a cluster, with the tools below |

## Common traps

* **Idle machines cost money.**
  A cloud machine charges by the hour while it is on, even when it does nothing.
  Switch it off, or delete it, as soon as your results are copied.
  Set a budget alert with your cloud provider.
* **Moving data costs time and money.**
  Copying large files up and down is slow.
  Some providers charge for data leaving their cloud.
  Copy the data once, keep it next to the machine, and bring back only the results.
* **Runs that only work on your laptop.**
  A path like a folder on your own disk breaks on any other machine.
  Keep data under the data folder or set `DSKIT_DATA_DIR`.
  Commit the `uv.lock` file and run the setup command on the new machine instead of installing libraries by hand.
* **Secrets in files.**
  Never put passwords or access keys in a notebook or a job script.
  Use the provider's own way of passing secrets.
* **Lost results.**
  Many hosted notebooks and cloud machines wipe their disk when they stop.
  Copy results somewhere safe before you stop them.

## When you outgrow one machine

Everything in this repo runs on one machine at a time.
That covers most real projects.
When data no longer fits in one machine's memory, tools exist that spread the work over many machines.
Spark is the long-standing choice for large tables and SQL-style work.
Dask feels like pandas and NumPy, split into pieces across machines.
Ray suits running many training jobs or model searches in parallel.
Each needs its own setup and changes how you write code, so reach for them only when one large machine is truly not enough.
