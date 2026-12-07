---
title: Healthcare Review Analyzer
emoji: 🩺
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Healthcare Review Analyzer

Analyze hospital reviews with a Streamlit app. It presents a positive, negative,
or mixed result for each review, along with sentiment segments and a topic
breakdown for batches.

## Install

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS/Linux:**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the app

```sh
streamlit run app.py
```

The app has **Batch Analysis** and **Single Review** tabs. Enter one review per
line or upload a UTF-8 `.txt` or `.csv` file in Batch Analysis. Topic similarity
can be adjusted with the threshold slider. Single Review shows the review-level
result and the model's segment predictions.

The app uses model predictions for sentiment and semantic similarity for topic
assignment. It does not derive sentiment or topic labels from keyword rules.
Batch results stay available while adjusting the topic threshold.

## Deploy on Hugging Face Spaces

Create a new Space and select **Docker** as the SDK. Upload `app.py`,
`requirements.txt`, `Dockerfile`, `.dockerignore`, this `README.md`, and the
`.streamlit/config.toml` theme configuration.
The Space builds the Docker image and serves the app at the Space URL. The
first start can take longer while the sentiment and embedding models download.

## Optional fine-tuning utility

`train.py` remains available as a standalone experiment. To train it, install
the full `requirements.txt`, prepare a CSV with `review,label` columns, then
run:

```powershell
python train.py --csv labelled_reviews.csv
```

The app uses its configured sentiment classifier and does not load the
fine-tuned output from `train.py`.
