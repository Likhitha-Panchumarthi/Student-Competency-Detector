# Continuous Estimation of Student Competency and Knowledge-Gap Detection

A machine learning project that estimates each student's competency (0-100) for every concept they practice and flags hidden knowledge gaps, using the public ASSISTments skill-builder dataset. Results are shown in an interactive Streamlit app.

## What it does
- Predicts whether a student will answer the next question correctly (XGBoost), using 13 history-based features such as previous attempts, historical and recent accuracy, accuracy trend, hint use, response time and question difficulty.
- Converts the prediction into a competency score (0-100) per student and concept.
- Flags a possible knowledge gap with a transparent rule: competency below 50, at least 2 of the last 3 answers wrong, and a flat or falling trend.
- Provides a live simulator to test how recent answers change a student's competency estimate.

## Method
- Data: ASSISTments skill-builder data (~227K cleaned interactions, ~4K students, 95 skills).
- Chronological 70% / 10% / 20% train / validation / test split, with features built only from past data to avoid leakage.
- Models compared: logistic regression, random forest and XGBoost, against simple baselines. Probability calibration is also checked.

## Results
- Students flagged with a gap answered the next question correctly 40.0% of the time, versus 74.3% for students not flagged.
- Of 168 students scoring 80% or more overall, 12 still had at least one hidden knowledge gap.

The competency score and gap rule are hand-designed and rule-based, not learned.

## Project files
- `student_competency_deployable.ipynb` - data cleaning, feature engineering, model training and evaluation
- `app.py` - Streamlit web app
- `xgb_model.json` - trained XGBoost model
- `difficulty_map.pkl` - per-skill typical difficulty used by the live simulator
- `student_report_data.csv` - per-student, per-concept report shown in the app

## Run the app
```
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
Download the ASSISTments skill-builder dataset (`skill_builder_data_corrected_collapsed.csv`) from the official ASSISTments data page, place it in the project folder, and run the notebook. It is not included here because of its size.

## Tech stack
Python, XGBoost, scikit-learn, pandas, NumPy, Matplotlib, Streamlit
