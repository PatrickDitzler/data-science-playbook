"""About this app and its author."""

import streamlit as st
from content import ABOUT_PURPOSE, REPO_URL
from guide import header, panel

header("About", ABOUT_PURPOSE, ":material/info:", "primary")

with panel("Who made it", ":material/person:"):
    st.markdown(
        "Built by **Patrick Ditzler** as the companion app to the *Data Science Playbook* "
        "repository. The repository has worked examples and reusable templates. They cover "
        "data wrangling, statistics, regression, classification, clustering, dimensionality "
        "reduction, time series, text analysis, deep learning, fine-tuning an open model, "
        "experiments, and anomaly detection."
    )

with panel("What SHAP and LIME can and cannot tell you", ":material/help:"):
    st.markdown(
        "Two pages show why a model decided. The Survival page uses SHAP. It splits one "
        "prediction into a push from each input, and the pushes add up to the prediction. "
        "The Sentiment page uses LIME. It removes words at random and watches the score "
        "move. Both tell you what the model reacts "
        "to. Neither tells you what causes the outcome in the real world. Inputs that move "
        "together can share or swap credit. LIME is random, so small weights can change "
        "between runs."
    )

with panel("How it works", ":material/build:"):
    st.markdown(
        """
* Each model trains when its page first loads. Most use scikit-learn.
  The forecast trend uses statsmodels, and the physics-informed network uses PyTorch.
* It uses the same datasets as the examples, or small stand-ins when those are missing.
* Run it locally with `uv run poe app`.
* Source, notebooks, and tests: see the repository README.
"""
    )

with panel("Running this on bigger computers", ":material/cloud:"):
    st.markdown(
        "Everything here runs on a laptop. For bigger data or a GPU, the same templates run "
        "on a rented cloud machine or a shared cluster without changes. You set the data "
        "folder, output folder, and device from outside the notebook. The guide "
        f"[Local or cloud]({REPO_URL}/blob/HEAD/docs/local-vs-cloud.md) explains when you "
        "need more and what it costs. Copyable examples are in the repository's cloud folder."
    )
