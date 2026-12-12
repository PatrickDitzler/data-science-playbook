# Running a template on bigger computers

Three short, copyable examples of running the same template away from your laptop.
Read [docs/local-vs-cloud.md](../docs/local-vs-cloud.md) first to choose one.
They are vendor-neutral: change the parts marked "change this" for your provider.

| File | What it shows |
|---|---|
| [hosted-notebook.md](hosted-notebook.md) | a hosted notebook service: clone, set up, run a template |
| [gpu-machine.md](gpu-machine.md) | one rented cloud machine with a GPU, reached over ssh |
| [cluster-job.sh](cluster-job.sh) | a batch job on a cluster (Slurm style) |
| [Dockerfile](Dockerfile) | optional: a container image, for a cluster or service that asks for one |

Docker is optional.
A container is a sealed box holding the code and every library, so it runs the same on any computer that has Docker.
You need one only when a cluster or service asks for an image.
On your own computer or one cloud machine, the setup command is enough.
Get Docker from its [install page](https://docs.docker.com/get-started/get-docker/) if you need it.

Every example runs the same thing you run at home:

```bash
uv run dskit new 03-regression/tabular_regression my-project
uv run dskit run projects/my-project/tabular_regression.py --set TEST_SIZE=0.2
```

These settings work the same everywhere: `DSKIT_DATA_DIR`, `DSKIT_OUTPUT_DIR`, `DSKIT_DEVICE` (`auto`, `cpu`, or `gpu`), and `DSKIT_SET_<KEY>` for any CONFIG value.

## What is tested

None of these examples needs an account, a key, or paid resources to pass the repo tests.
They have not been run on a real cloud service, a GPU machine, or a cluster.
Treat them as starting points you check on your own provider.

* `cluster-job.sh`: checked for shell syntax only (`bash -n`), and not submitted to a scheduler.
* The Docker image built locally and ran the regression template offline in [FAST mode](../docs/commands.md#fast-mode).
  This checks that the code runs.
  The build includes shared samples and leaves out local projects, downloaded data, and saved models.
* `hosted-notebook.md` and `gpu-machine.md`: not run.
