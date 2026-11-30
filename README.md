# Anemia Prediction

Predicting anemia from complete blood count (CBC) values, with model comparison, SHAP explanations and a Streamlit app for live predictions.

**Data story:** [The 100% Red Flag](https://eeshapandit.github.io/Anemia-Prediction/), an interactive scrollytelling page (`docs/index.html`, plain HTML/CSS/SVG).

## Key findings

| | |
|---|---|
| **Duplicates** | 887 of 1,421 raw rows (62%) are exact duplicates. All modeling uses the 534 unique rows. |
| **Class balance** | 54% not anemic, 46% anemic. Balanced enough that no resampling is needed. |
| **Label rule** | Labels match a fixed cutoff with 100% agreement: anemic if Hemoglobin < 13.5 g/dL (Gender=1) or < 12.0 g/dL (Gender=0). |
| **Signal** | Hemoglobin and Gender carry all the predictive signal. MCH, MCHC and MCV have zero permutation importance. |
| **Served model** | Depth limited Decision Tree. It ties for best CV accuracy and its splits are exactly Gender then Hemoglobin. |

Because the label is a deterministic lab cutoff, near 100% accuracy means the models rediscovered the rule. The analysis notebook shows this directly instead of reporting the scores at face value.

## Results

5 fold stratified CV on the training split, plus an 80/20 held out test set. Scaling happens inside each sklearn `Pipeline`, so there is no leakage across folds.

| Model | CV accuracy | CV ROC AUC | Test accuracy | Test F1 |
|---|---|---|---|---|
| Clinical rule (baseline) | n/a | n/a | 1.000 | 1.000 |
| Logistic Regression | 0.986 | 1.000 | 0.981 | 0.980 |
| Logistic Regression + interactions | 0.988 | 1.000 | 0.991 | 0.990 |
| **Decision Tree (depth 4)** | **0.998** | 0.998 | **1.000** | **1.000** |
| Random Forest | 0.995 | 1.000 | 1.000 | 1.000 |
| Gradient Boosting | 0.998 | 0.998 | 1.000 | 1.000 |
| KNN (k=15) | 0.937 | 0.988 | 0.935 | 0.933 |

Plain logistic regression can't express a gender specific threshold, which is why it trails the trees slightly. Adding interaction terms closes most of that gap.

## Explainability

The SHAP summary for the Random Forest shows low hemoglobin pushing strongly toward anemic, Gender shifting the threshold, and the red cell indices sitting near zero. This makes clinical sense: MCV, MCH and MCHC describe the *type* of anemia (microcytic vs macrocytic), not whether someone is anemic.

The app shows a SHAP waterfall for every prediction, so you can see which inputs drove it.

## Note on gender coding

The original data description says `0 = male, 1 = female`. WHO cutoffs are roughly 13 g/dL for men and 12 g/dL for women, but in this data the higher cutoff (13.5) applies to Gender=1. The encoding may be reversed, so the app shows the raw code instead of a label.

## Tools and technology

| Area | Stack |
|---|---|
| Analysis and ML | Python, pandas, NumPy, scikit-learn (Pipelines, StratifiedKFold CV, permutation importance), Jupyter |
| Models | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN |
| Explainability | SHAP (TreeExplainer, beeswarm, waterfall), Matplotlib, Seaborn |
| App | Streamlit, joblib |
| Front end | Hand coded HTML, CSS and vanilla JavaScript, custom SVG charts, responsive light and dark design |
| Workflow | Git, GitHub, GitHub Pages |

## Project structure

```
├── anemia.csv                          dataset (CBC values + Result label)
├── Anemia disease prediction.ipynb     original EDA and first model comparison
├── notebooks/
│   └── model_analysis.ipynb            dedup, class balance, label rule, CV comparison, SHAP
├── src/
│   └── train.py                        trains all models, saves best pipeline + metrics
├── models/
│   ├── anemia_model.joblib             served pipeline (scaler + Decision Tree)
│   └── metrics.json                    full CV and test metrics
├── app.py                              Streamlit prediction app
├── docs/index.html                     interactive data story (GitHub Pages)
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python src/train.py          # retrain and regenerate models/ (optional, models are committed)
streamlit run app.py
```

## Features

| Column | Meaning |
|---|---|
| Gender | Encoded 0 / 1 (see note above) |
| Hemoglobin | Oxygen carrying protein in red blood cells, g/dL |
| MCH | Mean corpuscular hemoglobin, average hemoglobin per red cell, pg |
| MCHC | Mean corpuscular hemoglobin concentration, g/dL |
| MCV | Mean corpuscular volume, average red cell size, fL |
| Result | 1 = anemic, 0 = not anemic |

## Next steps

* Predict anemia **type** (microcytic, normocytic, macrocytic) from MCV, MCH and MCHC, where those features actually matter.
* Use a dataset with diagnosis based labels rather than a single lab cutoff.

*For learning purposes only. Not a medical tool.*

## About me

**Eesha Pandit**, open to **Data Engineer** and **Forward Deployed Engineer** roles. I work with healthcare data, pipelines, analytics and applied ML. If you're building something similar, let's chat.

[LinkedIn](https://www.linkedin.com/in/eeshapanditt) · [GitHub](https://github.com/Eeshapandit) · [Portfolio](https://eeshapanditt11.netlify.app) · eeshapanditt@gmail.com
