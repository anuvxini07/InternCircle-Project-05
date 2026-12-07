# InternCircle Project 05 — Titanic Survival Prediction

An interactive Streamlit ML app that predicts Titanic passenger survival using Logistic Regression.

## Files in this ZIP

- `app.py` — Streamlit interface and prediction display
- `train_model.py` — Downloads the public Titanic dataset, trains Logistic Regression, and saves `model.joblib`
- `requirements.txt` — Required Python libraries
- `README.md` — This guide
- `.gitignore` — Git ignore rules

## Important note about model.joblib

Your uploaded `model_joblib.py` was the training code, not the saved model binary. To avoid making you download another file manually, this project creates `model.joblib` automatically the first time the app runs. It uses the same feature selection, missing-age fill, sex encoding, 80/20 split, and Logistic Regression approach you completed in Colab.

The first run needs internet access to download the public Titanic CSV from the Seaborn data repository.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Running `python train_model.py` creates `model.joblib` in this folder. The app can also create it automatically if it is missing.

## Upload to GitHub

1. Sign in to https://github.com/
2. Create a repository named `InternCircle-Project-05`.
3. Choose **Add file → Upload files**.
4. Extract this ZIP and upload the five files shown above.
5. Commit the changes.

## Deploy to Streamlit Community Cloud

1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app**.
3. Select your repository, branch `main`, and main file `app.py`.
4. Click **Deploy**.
5. Wait for the app to finish building, then copy its public URL.

## Model inputs

The model uses these features in this exact order: `pclass`, `sex`, `age`, `fare`.
- `pclass`: 1, 2, or 3
- `sex`: female = 1, male = 0
- `age`: passenger age
- `fare`: ticket fare

Target: `survived` (0 = did not survive, 1 = survived).

## Submission checklist

- GitHub repository URL
- Deployed Streamlit app URL
- Screenshot showing a prediction

Do not upload passwords, tokens, or private personal information.
