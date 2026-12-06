# Data sources

Every dataset is registered in `src/dskit/data/datasets.toml` and loaded by name with
`dskit.data.load_dataset(name)`. `uv run poe doctor` shows which ones are on your machine.

* **library**: loaded from a Python library (seaborn, scikit-learn/OpenML, statsmodels, NLTK, Keras, Hugging Face `datasets`) and saved in `data/raw/`.
* **url**: downloaded from the publisher by `uv run poe fetch` and saved in `data/raw/`.
* **local**: cannot be downloaded automatically and is not redistributable. Bring your own file with these columns, named as listed below. Then run `uv run poe import-data --from <folder>`. These files are never committed.

Git ignores `data/raw/`. `data/sample/` holds small samples, only where the licence allows sharing. Every other dataset has fake stand-in data with the same columns (`dskit/data/synthetic.py`). FAST mode and the tests use it.

| Dataset | Kind | Source | Licence / terms | Committed sample |
|---|---|---|---|---|
| `student_performance` | url | https://archive.ics.uci.edu/static/public/320/student+performance.zip | CC BY 4.0 (UCI Machine Learning Repository; Cortez and Silva, 2008) | yes |
| `adult_income` | library | sklearn.datasets.fetch_openml('adult', version=2) | CC BY 4.0 (UCI Adult / Census Income, via OpenML) | yes |
| `mushroom` | url | https://archive.ics.uci.edu/static/public/73/mushroom.zip | CC BY 4.0 (UCI Machine Learning Repository) | yes |
| `insurance_claims` | local | A car-insurance claims table with pre-encoded numeric columns. Not redistributable; bring your own file with these columns. (file: `insurance_claims.csv`) | Unclear; not redistributed. Use the synthetic stand-in or your own claims data. | no |
| `covid_symptoms` | local | Israeli Ministry of Health COVID-19 symptom test table. Not redistributed here; bring your own file with these columns. (file: `covid_symptoms.csv`) | Published openly by the Israeli Ministry of Health; not redistributed here. | no |
| `employee_attrition` | local | IBM HR Analytics Employee Attrition sample data (attrition column removed). Not redistributed here; bring your own file with these columns. (file: `employee_attrition.csv`) | IBM sample data; also on Kaggle as 'IBM HR Analytics Employee Attrition & Performance'. | no |
| `credit` | library | statsmodels.datasets.get_rdataset('Credit', 'ISLR'), rows with Balance > 0 | GPL-2 (ISLR R package data) | yes |
| `air_passengers` | library | statsmodels.datasets.get_rdataset('AirPassengers') | Public domain (Box and Jenkins airline data, R datasets package) | yes |
| `brfss_2021` | url | https://www.cdc.gov/brfss/annual_data/2021/files/LLCP2021XPT.zip | Public domain (US CDC Behavioral Risk Factor Surveillance System) | yes |
| `lego` | url | https://cdn.rebrickable.com/media/downloads/ (12 gzipped CSV tables) | Rebrickable database downloads, free to use; LEGO is a trademark of the LEGO Group. | yes |
| `candy_2017` | url | https://www.scq.ubc.ca/wp-content/uploads/2017/10/candyhierarchy2017.csv | Published openly by the survey authors for public analysis; not redistributed here. | no |
| `survivor` | local | Excel export of the survivoR R package tables, one sheet per table. Not redistributed here; bring your own file with these sheets. (file: `survivor_tables.xlsx`) | survivoR package data (MIT); the Excel export is not redistributed. | no |
| `nyc_payroll` | url | https://data.cityofnewyork.us/resource/k397-673e.csv | NYC Open Data terms of use (public) | no |
| `penguins` | library | seaborn.load_dataset('penguins') | CC0 (palmerpenguins) | no |
| `diamonds` | library | seaborn.load_dataset('diamonds') | ggplot2 example data (GPL-2) | no |
| `mpg` | library | seaborn.load_dataset('mpg') | UCI Auto MPG (CC BY 4.0) | no |
| `titanic` | library | seaborn.load_dataset('titanic') | Public domain | no |
| `tips` | library | seaborn.load_dataset('tips') | Public example data (Bryant and Smith, 1995) | no |
| `nycflights13` | library | statsmodels.datasets.get_rdataset('flights', 'nycflights13') | CC0 (nycflights13 R package) | no |
| `imdb_reviews` | library | datasets.load_dataset('stanfordnlp/imdb') | Released for research by Maas et al. (2011) | yes |
| `customer_feedback` | url | GitHub search API, no login: issues opened on microsoft/vscode, December 2025 to November 2026 | Issue text belongs to its authors. GitHub's Acceptable Use Policies (section 7) allow research use of public, non-personal information. Not shared here | no |
| `brown_corpus` | library | nltk.corpus.brown (universal tagset) | Distributed with NLTK for research use | no |
| `shakespeare` | url | https://www.gutenberg.org/cache/epub/100/pg100.txt | Public domain in the USA (Project Gutenberg header and licence text stripped) | no |
| `cifar10` | library | keras.datasets.cifar10 | Released for research by Krizhevsky (2009) | no |

## Where to get the local-only datasets

* `insurance_claims`: a car-insurance claims table with a yes/no `CLAIM` column and features already turned into numbers. Any similar claims table works if you match up its columns. The notebook also runs on the fake stand-in.
* `covid_symptoms`: the Israeli Ministry of Health COVID-19 test-results table (symptoms, age band, sex, contact, result). The ministry published it openly, and Kaggle has a copy called "COVID-19 Tests Israel".
* `employee_attrition`: the IBM HR Analytics Employee Attrition & Performance sample data, on Kaggle. The notebook uses the HR number and label columns. It does not need the attrition column.
* `survivor`: the tables of the open-source `survivoR` R package (MIT), exported to one Excel sheet per table.
* `candy_2017`: downloaded automatically. The importer uses your own `candy_2017.csv` only if the download fails.

## Notes on particular datasets

* `nyc_payroll`: the download keeps no name columns. It asks for rows sorted by surname, so a partial download is not tilted towards one fiscal year. The example uses fiscal year 2025 and reports only totals and averages. No sample is committed.
* `customer_feedback`: bug reports and feature requests people opened on VS Code, read through the public GitHub search API with no token. The search allows 10 requests a minute and returns at most 100 issues each. So the download takes the first 100 issues from six windows in each of 12 months, which takes about 8 minutes. It keeps only the title, the text the person wrote, the date and the labels. It drops @mentions, account names in pasted diagnostics (such as "Username: ..."), email addresses, links, IP and MAC addresses, folder paths, sign-off names, code, logs, request ids and hashes, and system-information tables. A username can still survive in free text, for example inside a repository name. It also drops issues marked spam or invalid, the VS Code team's own test plans, very short texts and texts mostly in other alphabets. The December 2026 download kept 5,994 issues, 464 to 533 a month. Without the internet it falls back to 20 Newsgroups help-forum posts, which have no dates.
* Why not the CFPB complaint database: its bulk file (`complaints.csv.zip`, checked December 2026) has no narrative column, and its field documentation says complaint narratives "have been removed from the database".
* `student_performance`, `mushroom`, `adult_income`: licences confirmed on the UCI Machine Learning Repository pages as CC BY 4.0.
* Three committed samples have terms that are not clear-cut. They were checked in December 2026. None of the pages forbids a small sample with credit, so the samples are included.
  * `imdb_reviews`: the Stanford page (ai.stanford.edu/~amaas/data/sentiment/) states no licence. It only asks you to cite the ACL 2011 paper, and its README link was broken. The reviews themselves come from IMDB.
  * `credit`: the ISLR and ISLR2 packages on CRAN are GPL-2. The book's site (statlearning.com) lists `Credit.csv` with no data terms, under a general "All Rights Reserved" footer. So this sample is GPL-2 data inside a repo whose code is MIT licensed.
  * `lego`: the Rebrickable downloads and terms pages could not be read: they block automated visits. The licence entry above was not re-checked in December 2026.

## Pretrained models

None of these weights are in the repo. They download from the Hugging Face Hub on first use and are saved locally. Fine-tuned weights and adapters go to `data/outputs/`, which git ignores. Each model card was checked for its licence and for any access approval ("gated").

| Model | Used in | Licence | Parameters | Gated |
|---|---|---|---|---|
| [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | `10-model-finetuning/sentiment-finetune` (base model), `finetune_text_classifier` template | Apache-2.0 | 67M | no |
| [distilbert/distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | `08-nlp/movie-review-sentiment`, `10-model-finetuning/sentiment-finetune` (off-the-shelf comparison) | Apache-2.0 | 67M | no |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | `10-model-finetuning/lora-instruction-tuning`, `lora_finetune` template | Apache-2.0 | 135M | no |

The transfer-learning example (`09-deep-learning/transfer-learning`) trains its own small network on CIFAR-10 and downloads no pretrained weights.
