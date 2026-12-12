"""All the guide text in the app, in one place.

Pages look their text up here by key, so the wording stays the same everywhere
and you edit it in one file.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Every page imports this file, so each one can import dskit without an installed package.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

REPO_URL = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["urls"][
    "Repository"
]

INTRO = (
    "This app shows what data science can do, one everyday question at a time. "
    "You do not need any training to use it. Pick a goal below or open any section. "
    "Each page tells you what it shows, why it matters, and what to try."
)


def example_url(path: str) -> str:
    """Link to an example notebook on GitHub, where it shows with all its charts."""
    return f"{REPO_URL}/blob/HEAD/examples/{path}/notebook.ipynb"


# One entry per section of the repo. A family groups related sections under one color.
# The colors are Streamlit's own named colors, so each has a light and a dark version.
# Every section also has its own icon. Its card, page header, and sidebar entry use both.
# Sections without an app "page" link to a worked example instead. "more" lists extra
# pages or examples shown under the main link.
SECTIONS = [
    {
        "key": "01-data-wrangling",
        "family": "Prepare and test",
        "color": "orange",
        "icon": ":material/cleaning_services:",
        "title": "Data wrangling",
        "question": "How do I turn messy files into one clean table?",
        "situation": "A survey export has typos, repeated answers, and ages like 999.",
        "after": "Fix names, remove duplicates, fill gaps, and join tables, with counts at every step.",
        "url": example_url("01-data-wrangling/candy-survey-cleaning"),
    },
    {
        "key": "02-statistics",
        "family": "Prepare and test",
        "color": "orange",
        "icon": ":material/functions:",
        "title": "Statistics",
        "question": "Is this difference between groups real, or only chance?",
        "situation": "One group of patients has lower blood pressure. Is the gap big enough to matter?",
        "after": "Pick the right test, read its result, and say how big the difference is.",
        "url": example_url("02-statistics/hypothesis-testing-cookbook"),
    },
    {
        "key": "03-regression",
        "family": "Predict",
        "color": "blue",
        "icon": ":material/trending_up:",
        "title": "Regression",
        "question": "Can I predict a number, and how far off will I be?",
        "situation": "A school wants to know each student's final grade early enough to help.",
        "after": "Make a prediction, check it beats a simple guess, and say how far off it usually is.",
        "url": example_url("03-regression/early-warning-grades"),
    },
    {
        "key": "04-classification",
        "family": "Predict",
        "color": "blue",
        "icon": ":material/rule:",
        "title": "Classification",
        "question": "Can I sort cases into yes or no, and where should I draw the line?",
        "situation": "A survey team wants to flag likely high earners without too many false alarms.",
        "after": (
            "Train a yes or no model, pick the cut-off that fits the cost of each mistake, and "
            "see why the model decided."
        ),
        "page": "pages/2_Threshold_explorer.py",
        "page_label": "Open the Threshold explorer",
        "more": [
            {
                "label": "Open the Survival predictor and see why the model decided",
                "page": "pages/1_Survival_predictor.py",
            },
            {
                "label": "Example: explain groups and route messages with XGBoost",
                "url": example_url("04-classification/explain-groups-and-route-feedback"),
            },
        ],
    },
    {
        "key": "05-clustering",
        "family": "Find patterns",
        "color": "green",
        "icon": ":material/bubble_chart:",
        "title": "Clustering",
        "question": "Are there natural groups in my data?",
        "situation": "HR wants to know which kinds of employees need different support.",
        "after": (
            "Find groups nobody labeled and describe each one. The common method, k-means, "
            "always finds groups, even in data that has none."
        ),
        "page": "pages/3_Segmentation_explorer.py",
        "page_label": "Open the Segmentation explorer",
        "more": [
            {
                "label": "Example: four ways to find groups, and how to pick one",
                "url": example_url("05-clustering/choosing-a-method"),
            }
        ],
    },
    {
        "key": "06-dimensionality-reduction",
        "family": "Find patterns",
        "color": "green",
        "icon": ":material/scatter_plot:",
        "title": "Dimensionality reduction",
        "question": "How can I see data with many columns in one picture?",
        "situation": "You measured six things about each animal and want to see if the species separate.",
        "after": "Squeeze many columns into two, then read what the picture shows and what it hides.",
        "url": example_url("06-dimensionality-reduction/pca-tsne-visualisation"),
    },
    {
        "key": "07-time-series",
        "family": "Predict",
        "color": "blue",
        "icon": ":material/timeline:",
        "title": "Time series",
        "question": "What comes next, based on what happened before?",
        "situation": "An airline plans staff for next year from past monthly passenger counts.",
        "after": "Compare simple forecasts fairly and say how far off they usually are.",
        "page": "pages/4_Forecast_playground.py",
        "page_label": "Open the Forecast playground",
    },
    {
        "key": "08-nlp",
        "family": "Text",
        "color": "violet",
        "icon": ":material/chat:",
        "title": "Text (natural language processing)",
        "question": "What are people saying in all this text?",
        "situation": "A shop has thousands of reviews and wants to know which ones are unhappy.",
        "after": "Sort text into categories and see which words pushed the model's choice.",
        "page": "pages/5_Sentiment.py",
        "page_label": "Open the Sentiment page and see why the model decided",
        "more": [
            {"label": "Open Feedback themes", "page": "pages/6_Feedback_themes.py"},
            {
                "label": "Example: themes and trends in feedback",
                "url": example_url("08-nlp/feedback-themes"),
            },
        ],
    },
    {
        "key": "09-deep-learning",
        "family": "Neural networks",
        "color": "yellow",
        "icon": ":material/hub:",
        "title": "Deep learning",
        "question": "How does a neural network learn, and when is it worth using?",
        "situation": "You want to recognize objects in photos, where simpler models struggle.",
        "after": (
            "Watch one network learn step by step, reuse a trained network for new categories, "
            "and use a known equation to predict past a few measurements."
        ),
        "page": "pages/8_Physics_informed_network.py",
        "page_label": "Open the Physics-informed network",
        "more": [
            {
                "label": "Example: backpropagation by hand",
                "url": example_url("09-deep-learning/backprop-by-hand"),
            },
            {
                "label": "Example: transfer learning to new classes",
                "url": example_url("09-deep-learning/transfer-learning"),
            },
        ],
    },
    {
        "key": "10-model-finetuning",
        "family": "Neural networks",
        "color": "yellow",
        "icon": ":material/tune:",
        "title": "Fine-tuning an open model",
        "question": "Can I teach a free, open AI model my own labels?",
        "situation": "A support team wants tickets sorted into its own categories.",
        "after": "Train a small open model on your examples, then check honestly if it beats simpler options.",
        "url": example_url("10-model-finetuning/sentiment-finetune"),
    },
    {
        "key": "11-experiments",
        "family": "Prepare and test",
        "color": "orange",
        "icon": ":material/science:",
        "title": "Experiments",
        "question": "I tried ten versions of a model. Which one wins, and how good is it really?",
        "situation": "A team tried many settings and wants to ship the one with the best score.",
        "after": "Log every try, choose on validation data, and see how much the best score flatters it.",
        "url": example_url("11-experiments/experiment-log"),
    },
    {
        "key": "12-anomaly-detection",
        "family": "Find patterns",
        "color": "green",
        "icon": ":material/troubleshoot:",
        "title": "Anomaly detection",
        "question": "Which few rows look unlike the rest?",
        "situation": "A forest survey has thousands of plots and wants the odd ones checked by hand.",
        "after": (
            "Score how unusual each row looks, flag as many as a person can check, and "
            "compare methods on known cases. A flag says where to look, not what is wrong."
        ),
        "url": example_url("12-anomaly-detection/autoencoder-anomalies"),
    },
]

# Everyday goals for the chooser on the home page: goal -> (section key, why, link).
# The link is a page or example to open. None means the section's main link.
GOALS = {
    "Explore a table without changing it": (
        "01-data-wrangling",
        "Count gaps and repeats before deciding what to change. For prediction, set test rows aside first.",
        {
            "label": "Try the first project",
            "url": f"{REPO_URL}/blob/HEAD/README.md#make-a-first-project",
        },
    ),
    "Clean up messy data": (
        "01-data-wrangling",
        "Track how many rows each cleaning step changes and check the totals.",
        None,
    ),
    "Check if a difference is real": (
        "02-statistics",
        "Statistics tells you if a gap between groups is bigger than chance alone would give.",
        None,
    ),
    "Predict a number": (
        "03-regression",
        "Regression predicts amounts, like a grade or a price, and tells you how far off it tends to be.",
        None,
    ),
    "Sort things into yes or no": (
        "04-classification",
        "Classification predicts yes or no, and you choose how cautious it should be.",
        None,
    ),
    "Find natural groups": (
        "05-clustering",
        "Clustering finds groups of similar cases without being told what the groups are.",
        None,
    ),
    "See many columns in one picture": (
        "06-dimensionality-reduction",
        "Dimensionality reduction draws data with many measurements as one flat map.",
        None,
    ),
    "See what comes next over time": (
        "07-time-series",
        "Forecasting uses past values to guess future ones, then checks itself on recent data.",
        None,
    ),
    "Find the main themes in customer feedback": (
        "08-nlp",
        "Theme finding groups thousands of messages by topic and shows which topics are growing.",
        {"label": "Open Feedback themes", "page": "pages/6_Feedback_themes.py"},
    ),
    "Pick the right way to find groups": (
        "05-clustering",
        "Different clustering methods find different groups. This compares four on the same data.",
        {
            "label": "Read the worked example",
            "url": example_url("05-clustering/choosing-a-method"),
        },
    ),
    "Send each message to the right team": (
        "04-classification",
        "A model trained on labeled messages can label new ones, with no AI chatbot needed.",
        {
            "label": "Read the worked example",
            "url": example_url("04-classification/explain-groups-and-route-feedback"),
        },
    ),
    "See why a model decided": (
        "04-classification",
        "SHAP splits one prediction into a push from each input. Try it on a passenger.",
        {"label": "Open the Survival predictor", "page": "pages/1_Survival_predictor.py"},
    ),
    "Understand what people wrote": (
        "08-nlp",
        "Text models turn words into something a computer can sort, like positive or negative.",
        None,
    ),
    "Learn how neural networks work": (
        "09-deep-learning",
        "Deep learning runs many image and speech tools. This section shows how it works inside.",
        {
            "label": "Read the worked example",
            "url": example_url("09-deep-learning/backprop-by-hand"),
        },
    ),
    "Use a known rule to predict with little data": (
        "09-deep-learning",
        "A physics-informed network learns from a few measurements and an equation you trust.",
        {
            "label": "Open the Physics-informed network",
            "page": "pages/8_Physics_informed_network.py",
        },
    ),
    "Choose between many versions of a model": (
        "11-experiments",
        "The best of many scores is partly luck. Log every try and test the winner once.",
        None,
    ),
    "Teach an open AI model my own labels": (
        "10-model-finetuning",
        "Fine-tuning adapts a free, open model to your task. It also shows if the effort pays off.",
        None,
    ),
    "Find the rows that look unusual": (
        "12-anomaly-detection",
        "Anomaly detection scores how unlike the rest each row looks, with no labels needed.",
        None,
    ),
}

# The opening and closing blocks of each interactive page. "words" must match terms in
# docs/glossary.md, because the definitions are read from there.
PAGES = {
    "survival": {
        "title": "Survival predictor",
        "section": "04-classification",
        "purpose": "See how a model estimates Titanic survival from age, sex, and ticket class.",
        "what": (
            "A model guesses how likely a Titanic passenger was to survive. It uses three facts, "
            "or features: age, sex, and ticket class. Change the facts and watch the guess move."
        ),
        "why": (
            "Real decisions about loans, insurance, and medical risk use models like this. "
            "Seeing how each fact moves the guess shows you what the model has learned."
        ),
        "try": [
            "Switch Sex between female and male and watch the chance change.",
            "Change Passenger class from first to third.",
            "Raise the age from 5 to 60.",
            "Under Why this prediction?, see which fact pushed the chance most.",
        ],
        "look_for": (
            "Change one fact at a time and see which change moves the estimate most. "
            "The model can show a pattern in the records. It cannot explain why someone survived."
        ),
        "words": ["Model", "Feature", "Probability / score", "SHAP", "Contribution"],
        "template": "04-classification/binary_classification",
    },
    "threshold": {
        "title": "Threshold explorer",
        "section": "04-classification",
        "purpose": "Choose where a score turns into a yes, and see what each choice costs.",
        "what": (
            "A model gives each person in a 1994 US census a score from 0 to 1. The score says "
            "how likely they are to earn over $50,000 a year. You pick the cut-off score where "
            "the answer turns to yes."
        ),
        "why": (
            "Most tools quietly use a cut-off of 0.5. The right cut-off depends on which mistake "
            "costs you more: missing a real case, or raising a false alarm."
        ),
        "try": [
            "Move the threshold down to 0.2 and watch Recall and Precision.",
            "Move it up to 0.8 and watch the same two numbers.",
            "Compare misses and false alarms. Pick a threshold, then run the final check once.",
        ],
        "look_for": (
            "Lowering the threshold can catch more high earners and raise more false alarms. "
            "Count both kinds of mistakes before you choose. Accuracy gives each the same weight."
        ),
        "words": [
            "Probability / score",
            "Threshold",
            "Precision",
            "Recall (also called sensitivity)",
            "F1",
            "Accuracy",
            "Confusion matrix",
            "Training set / validation set",
            "Test set / holdout",
        ],
        "template": "04-classification/binary_classification",
    },
    "segmentation": {
        "title": "Segmentation explorer",
        "section": "05-clustering",
        "purpose": "Let the computer sort employees into groups, then see what sets each group apart.",
        "what": (
            "The computer sorts a fictional workforce into groups of similar employees. It uses the "
            "columns you choose, and you decide how many groups to look for."
        ),
        "why": (
            "A group might suggest a question to ask employees about their training needs. "
            "Group membership alone cannot tell you which support will help someone."
        ),
        "try": [
            "Set the number of clusters (groups) to 2, then 6, and compare the profile table.",
            "Add MonthlyIncome or remove Age and see how the groups change.",
            "Look at the elbow chart to see where adding more groups stops helping.",
        ],
        "look_for": (
            "Good groups differ clearly in the profile table and sit apart in the scatter plot. "
            "If the groups differ on only one column, they are not telling you much. "
            "K-means always finds the number of groups you ask for, even in data that has none."
        ),
        "words": ["Clustering", "Feature", "Elbow plot", "Dimensionality reduction", "PCA"],
        "template": "05-clustering/segmentation",
    },
    "forecast": {
        "title": "Forecast playground",
        "section": "07-time-series",
        "purpose": "Test simple forecasts against naive ones on recent values they never saw.",
        "what": (
            "Three simple forecasts are tested on the last stretch of a real series, which they "
            "never saw. Naive forecasts that repeat a past value set the bar to beat. "
            "You pick the series and adjust two of the methods."
        ),
        "why": (
            "Plans for staff, stock, and budgets depend on forecasts. Test on recent data you "
            "kept aside. That is the honest way to know which method to trust."
        ),
        "try": [
            "Move the smoothing alpha (how much weight recent values get) from 0.1 to 0.9.",
            "Change the moving-average window, the number of recent values averaged, from 2 to 12.",
            "Switch to the yearly totals and compare the table.",
        ],
        "look_for": (
            "Compare the average size of a miss (MAE) with repeating the last value. "
            "On monthly data, also compare with repeating the last year. "
            "A method that wins on one stretch can lose on another."
        ),
        "words": [
            "Time series / trend / seasonality",
            "Smoothing / moving average",
            "Baseline",
            "MAE / RMSE",
            "MAPE",
        ],
        "template": "07-time-series/forecast_baselines",
    },
    "sentiment": {
        "title": "Sentiment",
        "section": "08-nlp",
        "purpose": "Score a movie review as positive or negative, and see which words decided it.",
        "what": (
            "A model trained on movie reviews reads your text. It says if the text sounds "
            "positive or negative, and shows which words pushed it each way."
        ),
        "why": (
            "Shops, support teams, and researchers have far more text than anyone can read. "
            "A model like this sorts it. The word list shows you if its reasons make sense."
        ),
        "try": [
            "Write a clearly happy review, then a clearly unhappy one.",
            "Write a mixed review, such as 'great acting but a boring plot'.",
            "Try a sarcastic sentence and see if the model is fooled.",
        ],
        "look_for": (
            "Blue words pushed the score toward positive. Orange words pushed it toward "
            "negative. The model counts words and adjacent word pairs, so it can miss sarcasm "
            "and connections between words farther apart."
        ),
        "words": ["Token", "TF-IDF", "Model", "Probability / score", "LIME", "Contribution"],
        "template": "08-nlp/text_classification",
    },
    "feedback": {
        "title": "Feedback themes",
        "section": "08-nlp",
        "purpose": "Sort a pile of messages into themes and see which themes are growing.",
        "what": (
            "The computer reads a pile of messages and sorts them into themes, such as late "
            "deliveries or login problems. It names each theme from its most telling words and "
            "shows how each theme's share changes over time."
        ),
        "why": (
            "A support team cannot read every message. Themes show what people write about most, "
            "and the trend shows what is getting worse, so you know where to act first. "
            "This uses classic methods only, with no AI chatbot."
        ),
        "try": [
            "Look at the theme table, then read the example messages for each theme.",
            "Change the number of themes from 6 to 4, then to 10, and see themes merge or split.",
            "Upload your own CSV of messages and pick the text and date columns.",
        ],
        "look_for": (
            "A good theme has top words that belong together and examples that match its name. "
            "In the trend chart, look for lines that climb steadily, not single jumps."
        ),
        "words": ["Token", "TF-IDF", "Topic model (NMF)", "Clustering"],
        "template": "08-nlp/feedback_themes",
    },
    "pinn": {
        "title": "Physics-informed network",
        "section": "09-deep-learning",
        "purpose": "Predict past a few noisy measurements by teaching a network the rule they follow.",
        "what": (
            "A few noisy measurements of a swing slowed by friction, like a pendulum. Three "
            "models predict what happens after the last one: a plain network, a curve fit "
            "that knows the formula, and a physics-informed network (PINN)."
        ),
        "why": (
            "Measurements are often few and costly, but the physics behind them is known. A "
            "PINN uses that equation to fill the gap. It can also find a number nobody "
            "measured, such as the friction."
        ),
        "try": [
            "Press Retrain with the starting settings and compare the three tiles.",
            "Set the physics weight to 0, then to 1000, and retrain each time.",
            "Raise the noise to 0.15, or drop the measurements to 5.",
            "Open Find the hidden friction and press its button.",
        ],
        "look_for": (
            "Past the shaded part, the plain network wanders off while the PINN stays near the "
            "truth. The curve fit does best, because it knows the exact formula. A weight of 0 "
            "turns the PINN into the plain network, and 1000 flattens it."
        ),
        "words": [
            "Neural network / epoch",
            "Loss / early stopping",
            "Derivative / differential equation",
            "Physics-informed neural network (PINN) / extrapolation",
            "MAE / RMSE",
        ],
        "template": "09-deep-learning/physics_informed_network",
    },
}

# The guide blocks of the explanation panels inside a page, keyed by panel.
EXPLAIN = {
    "survival_why": {
        "what": (
            "The chance for your passenger, split into a push from each fact. SHAP starts at "
            "the average passenger and adds one push per fact."
        ),
        "why": (
            "A chance on its own does not say what the model relied on. "
            "Seeing each push lets you check that its reasons make sense."
        ),
        "try": [
            "Switch Sex and watch its bar jump to the other side.",
            "Set the age to 5, then 60, and compare the Age bar.",
            "Open Show the numbers and add the three pushes to the average yourself.",
        ],
        "look_for": (
            "Bars to the right raise the chance. Bars to the left lower it. The bars add up "
            "exactly to the gap from the average. They explain the model, not history. "
            "A push is not a cause."
        ),
    },
    "survival_everyone": {
        "what": (
            "How far each fact moves the chance on average, over a fixed sample of the passengers "
            "the model learned from. It is SHAP's overall ranking of the three facts."
        ),
        "why": (
            "One passenger can be unusual. The ranking over many passengers shows what the model "
            "leans on in general."
        ),
        "try": ["Compare this ranking with the bars for the passenger you built."],
        "look_for": (
            "A long bar means the model's chance moves a lot with that fact. It does not mean the "
            "fact caused survival. Facts that move together, such as age and class, can share "
            "credit. Read close bars as a tie."
        ),
    },
    "sentiment_why": {
        "what": (
            "LIME's view of why the model scored your review. It removes words at random, "
            "rescores each copy, and sees which words move the score. The second tab shows the "
            "model's own word weights for comparison."
        ),
        "why": (
            "A score you cannot check is hard to trust. The marked words show if the model reacts "
            "to sensible words or to quirks of its training reviews."
        ),
        "try": [
            "Put 'not' before a positive word and see if its mark changes.",
            "Swap a marked word for a plain word, such as 'film', and watch the bars.",
            "Compare the two tabs and see if they pick the same top words.",
        ],
        "look_for": (
            "The two tabs should mostly agree on the top words. LIME is random, so small bars "
            "can swap places between runs. Trust the big ones. A marked word shows what this "
            "model reacts to. It does not show why the writer felt that way."
        ),
    },
}

# The sidebar: short headings, each with its pages.
# A page with a "section" in PAGES takes that section's icon,
# so it looks the same on its card, its header, and here.
NAVIGATION = {
    "Start here": [
        {"title": "Home", "icon": ":material/home:", "home": True},
        {"title": "About", "icon": ":material/info:", "page": "pages/7_About.py"},
    ],
    "Predict": [
        {"key": "survival", "page": "pages/1_Survival_predictor.py"},
        {"key": "threshold", "page": "pages/2_Threshold_explorer.py"},
        {"key": "forecast", "page": "pages/4_Forecast_playground.py"},
    ],
    "Find patterns": [{"key": "segmentation", "page": "pages/3_Segmentation_explorer.py"}],
    "Text": [
        {"key": "sentiment", "page": "pages/5_Sentiment.py"},
        {"key": "feedback", "page": "pages/6_Feedback_themes.py"},
        {"title": "Feedback flags", "icon": ":material/flag:", "page": "pages/9_Feedback_flags.py"},
    ],
    "Neural networks": [{"key": "pinn", "page": "pages/8_Physics_informed_network.py"}],
}

ABOUT_PURPOSE = "Who made this app, what it is built on, and how to run it yourself."
