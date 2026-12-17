import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb

st.set_page_config(page_title="Student Competency & Knowledge Gap Detector", layout="wide")

@st.cache_resource
def load_assets():
    model = xgb.XGBClassifier()          
    model.load_model("xgb_model.json")
    diff_data = joblib.load("difficulty_map.pkl")
    report_df = pd.read_csv("student_report_data.csv")
    return model, diff_data, report_df

model, diff_data, report_df = load_assets()

st.title("Continuous Estimation of Student Competency & Knowledge Gap Detection")
st.write("Concept-wise competency estimation (0–100) and persistent hidden knowledge-gap detection.")

tab1, tab2 = st.tabs(["1. Student Competency Report", "2. Live Competency Simulator"])

with tab1:
    gap_users = report_df[report_df["Status"] == "Possible knowledge gap"]["user_id"].unique()
    all_users = report_df["user_id"].unique()

    filter_gaps = st.checkbox("Show only students with a detected knowledge gap", value=True)
    user_list = gap_users if filter_gaps and len(gap_users) > 0 else all_users

    selected_user = st.selectbox("Select Student ID (user_id):", user_list)
    user_rows = report_df[report_df["user_id"] == selected_user].copy()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Concepts Practiced", len(user_rows))
    col2.metric("Detected Knowledge Gaps", int((user_rows["Status"] == "Possible knowledge gap").sum()))
    col3.metric("Concepts on Watch", int((user_rows["Status"] == "Watch").sum()))

    display_cols = ["skill_name", "previous_attempts", "Competency (0-100)", "Recent Trend", "Recent Wrong (of 3)", "Status"]
    st.dataframe(user_rows[display_cols], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Test Live Competency Update for a Student-Concept Pair")

    c1, c2 = st.columns(2)
    with c1:
        skill_names = sorted(report_df["skill_name"].dropna().unique())
        selected_skill = st.selectbox("Concept (Skill):", skill_names)
        prev_attempts = st.number_input("Total Previous Attempts on Concept:", min_value=3, max_value=200, value=8)
        hist_acc = st.slider("Historical Accuracy (0.0 to 1.0):", 0.0, 1.0, 0.75, 0.05)

    with c2:
        ans1 = st.selectbox("3rd Most Recent Answer:", [1, 0], format_func=lambda x: "Correct (1)" if x == 1 else "Incorrect (0)")
        ans2 = st.selectbox("2nd Most Recent Answer:", [0, 1], format_func=lambda x: "Correct (1)" if x == 1 else "Incorrect (0)")
        ans3 = st.selectbox("Immediately Preceding Answer:", [0, 1], format_func=lambda x: "Correct (1)" if x == 1 else "Incorrect (0)")
        last_hint = st.selectbox("Used Hint on Last Question?", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        avg_rt_sec = st.slider("Average Response Time (seconds):", 2, 120, 18)

    if st.button("Estimate Competency & Check Gap"):
        recent_acc = (ans1 + ans2 + ans3) / 3.0
        wrong_last_3 = 3 - (ans1 + ans2 + ans3)
        acc_trend = recent_acc - hist_acc
        prev_correct_sum = round(hist_acc * prev_attempts)
        log_rt = np.log1p(avg_rt_sec * 1000)

        skill_id_match = report_df[report_df["skill_name"] == selected_skill]["skill_id"].astype(str).iloc[0]
        typical_diff = diff_data["skill_diff"].get(skill_id_match, diff_data["overall_diff"])

        input_row = pd.DataFrame([{
            "previous_attempts": prev_attempts,
            "previous_correct_sum": prev_correct_sum,
            "historical_accuracy": hist_acc,
            "recent_accuracy": recent_acc,
            "previous_correct": ans3,
            "accuracy_trend": acc_trend,
            "problem_difficulty": typical_diff,
            "perf_vs_expected": hist_acc - (1.0 - typical_diff),
            "prev_hint_rate": 0.30 if last_hint == 1 else 0.10,
            "last_hint_used": last_hint,
            "prev_log_rt_mean": log_rt,
            "last_log_rt": log_rt,
            "rt_trend": 0.0
        }])

        p_typical = model.predict_proba(input_row)[0, 1]
        competency = float(np.clip(100 * (0.6 * p_typical + 0.4 * recent_acc), 0, 100))
        is_gap = (competency < 50) and (wrong_last_3 >= 2) and (acc_trend <= 0)

        status = "Possible knowledge gap" if is_gap else ("Watch" if competency < 65 else "OK")

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Success Prob (Typical Diff)", f"{p_typical:.2f}")
        m2.metric("Competency Score (0–100)", f"{competency:.1f}")
        m3.metric("Gap Status", status)
