# Data sources

Every dataset is registered in `src/dskit/data/datasets.toml` and loaded by name with `dskit.data.load_dataset(name)`.
`uv run poe doctor` shows which ones are on your machine.

* **library**: loaded from a Python library (seaborn, scikit-learn/OpenML, statsmodels, NLTK, Keras, Hugging Face `datasets`) and saved in `data/raw/`.
* **url**: downloaded from the publisher by `uv run poe fetch` and saved in `data/raw/`.
* **local**: cannot be downloaded automatically and is not redistributable.
  Bring your own file with these columns, named as listed below.
  Then run `uv run poe import-data --from <folder>`.
  These files are never committed.

Git ignores `data/raw/`.
`data/sample/` holds small samples, only where the license allows sharing.
Every other dataset has [stand-in data](glossary.md#data-and-set-up) with the same columns (`dskit/data/synthetic.py`).
[FAST mode](commands.md#fast-mode) and the tests use it.

| Dataset | Kind | Source | License / terms | Committed sample |
|---|---|---|---|---|
| `student_performance` | url | https://archive.ics.uci.edu/static/public/320/student+performance.zip | CC BY 4.0 (UCI Machine Learning Repository; Cortez and Silva, 2008) | yes |
| `adult_income` | library | sklearn.datasets.fetch_openml('adult', version=2) | CC BY 4.0 (UCI Adult / Census Income, via OpenML) | yes |
| `mushroom` | url | https://archive.ics.uci.edu/static/public/73/mushroom.zip | CC BY 4.0 (UCI Machine Learning Repository) | yes |
| `insurance_claims` | local | your own car-insurance claims table | unclear; not shared | no |
| `covid_symptoms` | local | Israeli Ministry of Health COVID-19 tests | published openly; not shared here | no |
| `employee_attrition` | local | IBM HR Analytics Employee Attrition sample | IBM sample data; not shared here | no |
| `credit` | library | statsmodels `get_rdataset('Credit', 'ISLR')` | GPL-2 (ISLR R package data) | yes |
| `air_passengers` | library | statsmodels.datasets.get_rdataset('AirPassengers') | Public domain (Box and Jenkins airline data, R datasets package) | yes |
| `brfss_2021` | url | https://www.cdc.gov/brfss/annual_data/2021/files/LLCP2021XPT.zip | Public domain (US CDC Behavioral Risk Factor Surveillance System) | yes |
| `lego` | url | https://cdn.rebrickable.com/media/downloads/ (12 tables) | free to use (Rebrickable) | yes |
| `candy_2017` | url | https://www.scq.ubc.ca/wp-content/uploads/2017/10/candyhierarchy2017.csv | published openly; not shared here | no |
| `survivor` | local | Excel export of the survivoR R package | MIT; the export is not shared | no |
| `nyc_payroll` | url | https://data.cityofnewyork.us/resource/k397-673e.csv | NYC Open Data terms of use (public) | no |
| `penguins` | library | seaborn.load_dataset('penguins') | CC0 (palmerpenguins) | no |
| `diamonds` | library | seaborn.load_dataset('diamonds') | ggplot2 example data (GPL-2) | no |
| `mpg` | library | seaborn.load_dataset('mpg') | UCI Auto MPG (CC BY 4.0) | no |
| `titanic` | library | seaborn.load_dataset('titanic') | Public domain | no |
| `tips` | library | seaborn.load_dataset('tips') | Public example data (Bryant and Smith, 1995) | no |
| `nycflights13` | library | statsmodels.datasets.get_rdataset('flights', 'nycflights13') | CC0 (nycflights13 R package) | no |
| `imdb_reviews` | library | datasets.load_dataset('stanfordnlp/imdb') | Released for research by Maas et al. (2011) | yes |
| `customer_feedback` | url | GitHub search API: microsoft/vscode issues | belongs to its authors; not shared | no |
| `brown_corpus` | library | nltk.corpus.brown (universal tagset) | Distributed with NLTK for research use | no |
| `shakespeare` | url | https://www.gutenberg.org/cache/epub/100/pg100.txt | public domain in the USA | no |
| `cifar10` | library | keras.datasets.cifar10 | Released for research by Krizhevsky (2009) | no |
| `covertype` | library | sklearn.datasets.fetch_covtype | CC BY 4.0 (UCI Machine Learning Repository; Blackard, 1998) | no |

## Where to get the local-only datasets

Name your file as listed here, so `uv run poe import-data` finds it.

* `insurance_claims` (`insurance_claims.csv`): a car-insurance claims table with a yes/no `CLAIM` column and features already turned into numbers.
  Any similar claims table works if you match up its columns.
  The license of the original table is unclear, so it is not shared.
  The notebook also runs on stand-in data.
* `covid_symptoms` (`covid_symptoms.csv`): the Israeli Ministry of Health COVID-19 test-results table (symptoms, age band, sex, contact, result).
  The ministry published it openly, and Kaggle has a copy called "COVID-19 Tests Israel".
* `employee_attrition` (`employee_attrition.csv`): the IBM HR Analytics Employee Attrition & Performance sample data, on Kaggle.
  The notebook uses the HR number and label columns.
  It does not need the attrition column, and the registered copy has it removed.
* `survivor` (`survivor_tables.xlsx`): the tables of the open-source `survivoR` R package (MIT), exported to one Excel sheet per table.
* `candy_2017`: downloaded automatically.
  The importer uses your own `candy_2017.csv` only if the download fails.

## Notes on particular datasets

Last checked: December 2026.

* `credit`: the registered copy keeps rows with Balance > 0.
* `lego`: the download is 12 gzipped CSV tables.
  LEGO is a trademark of the LEGO Group.
* `shakespeare`: the Project Gutenberg header and license text are stripped.
* `nyc_payroll`: the download keeps no name columns.
  It asks for rows sorted by surname, so a partial download is not tilted toward one fiscal year.
  The example uses fiscal year 2025 and reports only totals and averages.
  No sample is committed.
* `customer_feedback`: bug reports and feature requests people opened on VS Code from December 2025 to November 2026, read through the public GitHub search API with no token.
  The search allows 10 requests a minute and returns at most 100 issues each.
  So the download takes the first 100 issues from six windows in each of 12 months, which takes about 8 minutes.
  The issue text belongs to its authors.
  GitHub's Acceptable Use Policies (section 7) allow research use of public, non-personal information.
  The data is not shared here, except 100 short excerpts in the feedback-tagging eval set (see below).
  It keeps only the issue number and link, the title, the text the person wrote, the date, and the labels.
  It drops @mentions, account names in pasted diagnostics (such as "Username: ..."), email addresses, links, IP and MAC addresses, folder paths, sign-off names, code, logs, request ids and hashes, and system-information tables.
  A username can still survive in free text, for example inside a repository name.
  It also drops issues marked spam or invalid, the VS Code team's own test plans, very short texts, and texts mostly in other alphabets.
  The December 2026 download kept 5,994 issues, 464 to 533 a month.
  Without the internet it falls back to 20 Newsgroups help-forum posts, which have no dates.
  scikit-learn's `fetch_20newsgroups` downloads them (the "bydate" version, from a copy on figshare).
  Their home page (qwone.com/~jason/20Newsgroups/, checked December 2026) credits Ken Lang with collecting them and states no license.
  They are not shared here.
* Why not the CFPB complaint database: its bulk file (`complaints.csv.zip`, checked December 2026) has no narrative column, and its field documentation says complaint narratives "have been removed from the database".
* `student_performance`, `mushroom`, `adult_income`: licenses confirmed on the UCI Machine Learning Repository pages as CC BY 4.0.
* Five committed samples have terms that are not clear-cut.
  None of the pages forbids a small sample with credit, so the samples are included.
  * `imdb_reviews`: the Stanford page (ai.stanford.edu/~amaas/data/sentiment/) states no license.
    It only asks you to cite the ACL 2011 paper, and its README link was broken.
    The reviews themselves come from IMDB.
  * `examples/08-nlp/llm-eval-first/eval_set.csv`: 100 reviews from `imdb_reviews`, 50 negative and 50 positive, committed with the example.
    The same terms apply as for `imdb_reviews`.
  * `examples/08-nlp/feedback-tagging/eval_set.csv`: 100 VS Code issues from `customer_feedback`, each cut to an excerpt of at most 250 characters, with its issue number and link, committed with the example.
    The excerpts are the cleaned text described above, and the link leads to each full issue.
    The same terms apply as for `customer_feedback`.
  * `credit`: the ISLR and ISLR2 packages on CRAN are GPL-2.
    The book's site (statlearning.com) lists `Credit.csv` with no data terms, under a general "All Rights Reserved" footer.
    So this sample is GPL-2 data inside a repo whose code is MIT licensed.
  * `lego`: the Rebrickable downloads and terms pages could not be read: they block automated visits.
    The license entry above was not re-checked in December 2026.
* NLTK data: `dskit.nlp.text` downloads two NLTK packages on first use, the `punkt_tab` sentence tokenizer models and the `stopwords` lists.
  They come from the nltk_data repository on GitHub, which carries an Apache-2.0 license file.
  The NLTK data index lists no license for either package (checked December 2026).
  They are not shared here.

## Pretrained models

None of these weights are in the repo.
They download on first use and are saved locally: the Hugging Face models from the Hub, and MobileNetV2 from Keras's own storage.
Fine-tuned weights and adapters go to `data/outputs/`, which git ignores.
Each model card or download page was checked for its license and for any access approval ("gated").

| Model | Used in | License | Parameters | Gated |
|---|---|---|---|---|
| [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | sentiment fine-tune (base model) | Apache-2.0 | 67M | no |
| [distilbert/distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | movie-review sentiment, sentiment fine-tune | Apache-2.0 | 67M | no |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | LoRA instruction tuning | Apache-2.0 | 135M | no |
| [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | LLM eval first (the local model in `dskit.llm`) | Apache-2.0 | 360M | no |
| [MobileNetV2, ImageNet weights](https://keras.io/api/applications/mobilenet/) | `image_classifier` template (`weights="imagenet"`) | none stated (see below) | 2.3M without the top layer | no |

The first model is also the base of the `finetune_text_classifier` template, and SmolLM2 of the `lora_finetune` template.
In `sentiment-finetune`, the second model is the off-the-shelf comparison.
Keras downloads the MobileNetV2 weights from storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/.
Neither the Keras applications pages nor the TensorFlow MobileNet page (checked December 2026) states a license for these weights.
The Keras code itself is Apache-2.0.
The weights were trained on ImageNet, whose images have their own research-only terms.

The transfer-learning example (`09-deep-learning/transfer-learning`) trains its own small network on CIFAR-10 and downloads no pretrained weights.

## Hosted services

No hosted service is needed to build or test this repo.
One example can call one when you set a key.

* **OpenRouter Decisions API, with JEV (`typesafe/jev-1.13`, from TypeSafe AI):** used by `dskit.decisions` in the feedback-tagging example, only when `DSKIT_DECISIONS_API_KEY` is set.
  It has not been run here.
  It receives the masked excerpts of the 100 eval items.
  The API is marked alpha, at `https://openrouter.ai/api/alpha/decisions`, and listed JEV at $0.042 per million input tokens (checked December 2026).
  Its pages state no limits on text length, option count, or request rate.
