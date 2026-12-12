# EXAMPLE, optional: a container image for a cluster or cloud service that asks for one.
# A container is a sealed box with the code and every library, so it runs the same anywhere
# Docker runs. On your own computer the setup command is enough; you do not need this.
# What it does: installs the exact libraries from uv.lock, then runs one notebook file.
# What to change: the extras in "uv sync", and the notebook file in CMD.
#
# Build from the repo folder:  docker build -f cloud/Dockerfile -t dskit .
# Run, with the data folder on your own disk:
#   docker run --rm -v "$PWD/data:/data" -e DSKIT_DATA_DIR=/data \
#       -e DSKIT_OUTPUT_DIR=/data/outputs dskit
# Files the notebook saves to its output folder land in data/outputs on your disk.
# The executed notebook itself stays inside the container, and --rm deletes it.
FROM python:3.13-slim

# uv, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

# LightGBM (in the boosting extra) needs this system library, and the slim image leaves it out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY .python-version pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
COPY templates/ templates/
COPY examples/ examples/
COPY app/ app/
COPY docs/ docs/
COPY data/sample/ data/sample/

# The same environment as everyone else, pinned by uv.lock. CPU builds by default.
RUN uv sync --locked --extra app --extra boosting --extra nlp

ENV DSKIT_DEVICE=cpu
CMD ["uv", "run", "dskit", "run", "templates/03-regression/tabular_regression.py"]
