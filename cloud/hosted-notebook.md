# Example: a hosted notebook service

**What it does.**
Many websites give you a notebook in the browser on a rented machine, some with a free or cheap GPU for a few hours.
This runs one template there.

**What to change.**
`<repository-url>`: copy it from the GitHub page (the **Code** button).
Also the template, and the CONFIG values after `--set`.

Paste each line into a notebook cell.
The `!` sends the line to the machine's terminal.
The `%cd` changes folder for the cells that follow.
Installing uv with pip first means the setup asks no questions, and every later cell finds uv.

```bash
!git clone <repository-url> data-science-playbook
%cd data-science-playbook
!pip install -q uv
!bash setup.sh
!uv run dskit new 03-regression/tabular_regression my-project
!uv run dskit run projects/my-project/tabular_regression.py
```

This template uses scikit-learn, which runs on the CPU, so the standard setup is enough.
For a template that trains a neural network on the machine's GPU, run `bash setup.sh --gpu` instead.

**Getting results back.**
The executed notebook is saved next to the `.py` file.
Results and trained models go to `DSKIT_OUTPUT_DIR`.
Most hosted services wipe the disk when the session ends, so download what you need, or set `DSKIT_OUTPUT_DIR` to a folder the service keeps (often a mounted drive).

**Upload your own data.**
Put it in the repo's data folder, or set `DSKIT_DATA_DIR` to where the service mounted it.

Last checked: December 2026.
