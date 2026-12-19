

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import preprocessing  # لازم يكون موجود جنب الموديلات عشان joblib يعرف الـ classes

from datetime import datetime
from utils import FEATURES, GENDER_OPTIONS, EDUCATION_OPTIONS, build_features, sleep_hours  # noqa: F401
import io
import pypdfium2 as pdfium
from PIL import Image
from groq import Groq


from chatbot_config import GROQ_MODEL, SYSTEM_PROMPT, get_groq_api_key

import plotly.graph_objects as go
from scipy import stats


##################################################################################################################

st.set_page_config(
    page_title="Sleep Debt & Mood App",
    layout="wide",
)


# =====================================================================
#                      UI THEME (colors / sidebar / banner)
# =====================================================================
import csv
import plotly.io as pio

BASE_DIR = Path(__file__).resolve().parent

def _img(name: str):
    """Looks for the image next to this file first, then in ./assets."""
    for folder in (BASE_DIR, BASE_DIR / "assets"):
        if (folder / name).exists():
            return folder / name
    return None

FEEDBACK_CSV = BASE_DIR / "feedback.csv"

CDC_URL = "https://www.cdc.gov/sleep/"
CDC_LABEL = "CDC — Centers for Disease Control and Prevention"

# ------------------------------------------------------------------ palette
BG = "#0B1020"
PANEL = "#121A2F"
PANEL_2 = "#18223D"
BORDER = "#26314F"
TEXT = "#E6EAF5"
MUTED = "#9AA6C7"
PRIMARY = "#5B6CE0"
ACCENT = "#5EEAD4"
COLORWAY = ["#8B9CF7", "#5EEAD4", "#F6C177", "#F28FAD", "#7DD3FC", "#C4B5FD"]

PAGE_ICONS = {
    "Model": "🌙",
    "Analysis": "📊",
    "Excel Dashboard": "📗",
    "Power BI Dashboard": "📈",
    "Tableau Dashboard": "📉",
    "Doctor Assist": "🩺",
    "About": "ℹ️",
}

_CSS = f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 80% -10%, #1B2250 0%, {BG} 55%); }}
.block-container {{ padding-top: 1.2rem; max-width: 1250px; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}

/* sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {PANEL} 0%, {BG} 100%);
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] img {{ border-radius: 14px; }}
section[data-testid="stSidebar"] hr {{ border-color: {BORDER}; margin: 0.9rem 0; }}
.sb-label {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: {MUTED}; margin: 0.4rem 0 0.2rem 0.1rem;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 0.35rem 0.6rem; border-radius: 10px; width: 100%;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: {PANEL_2}; }}
.cdc-link {{
    display: block; padding: 0.55rem 0.75rem; border-radius: 10px; text-decoration: none !important;
    background: {PANEL_2}; border: 1px solid {BORDER}; color: {TEXT} !important;
    font-size: 0.85rem; line-height: 1.35;
}}
.cdc-link:hover {{ border-color: {ACCENT}; }}
.cdc-link span {{ color: {ACCENT}; }}

/* cards */
div[data-testid="stMetric"], div[data-testid="stExpander"], div[data-testid="stForm"] {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 14px;
}}
div[data-testid="stMetric"] {{ padding: 0.8rem 1rem; }}
div[data-testid="stExpander"] summary {{ font-weight: 500; }}
div[data-testid="stAlert"] {{ border-radius: 12px; }}

/* inputs + buttons */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, textarea {{
    background-color: {PANEL_2} !important; border-color: {BORDER} !important; border-radius: 10px !important;
}}
div[data-testid="stButton"] > button, div[data-testid="stFormSubmitButton"] > button {{
    border-radius: 10px; border: 1px solid {BORDER};
}}
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {{
    background: {PRIMARY}; border-color: {PRIMARY}; color: #fff;
}}
.banner-wrap img {{ border-radius: 16px; border: 1px solid {BORDER}; }}
</style>
"""


def _register_plotly_template() -> None:
    """Makes every px/go chart follow the dark palette without touching each chart."""
    axis = dict(gridcolor="rgba(154,166,199,0.15)", zerolinecolor="rgba(154,166,199,0.25)",
                linecolor=BORDER, tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, system-ui, sans-serif"),
        title=dict(font=dict(size=16, color=TEXT)),
        colorway=COLORWAY,
        xaxis=axis,
        yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        colorscale=dict(
            sequential=[[0, "#1E2A5A"], [0.5, "#6D7BE8"], [1, "#5EEAD4"]],
            sequentialminus=[[0, "#1E2A5A"], [0.5, "#6D7BE8"], [1, "#5EEAD4"]],
            diverging=[[0, "#F28FAD"], [0.5, "#18223D"], [1, "#5EEAD4"]],
        ),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    pio.templates["sleep_night"] = tpl
    pio.templates.default = "sleep_night"


def apply_theme() -> None:
    _register_plotly_template()
    st.markdown(_CSS, unsafe_allow_html=True)


def render_banner() -> None:
    img = _img("banner.png")
    if img:
        st.markdown('<div class="banner-wrap">', unsafe_allow_html=True)
        st.image(str(img), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ feedback
def _save_feedback(page: str, stars: int, comment: str) -> None:
    new = not FEEDBACK_CSV.exists()
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "page", "stars", "comment"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), page, stars, comment.strip()])


def _rating_widget():
    """Returns 1-5 or None. Uses st.feedback('stars') when available."""
    if hasattr(st, "feedback"):
        idx = st.feedback("stars", key="sb_stars")
        return None if idx is None else idx + 1
    return st.select_slider("Rating", options=[1, 2, 3, 4, 5], value=5,
                            format_func=lambda n: "★" * n, key="sb_stars_fallback")


def _feedback_block(current_page: str) -> None:
    st.markdown('<div class="sb-label">Rate this app</div>', unsafe_allow_html=True)
    stars = _rating_widget()
    with st.form("sb_feedback_form", clear_on_submit=True):
        comment = st.text_area("Feedback", placeholder="Tell us what to improve…",
                               height=90, label_visibility="collapsed")
        sent = st.form_submit_button("Send feedback", use_container_width=True)
    if sent:
        if stars is None and not comment.strip():
            st.warning("Pick a rating or write a comment first.")
        else:
            try:
                _save_feedback(current_page, stars or 0, comment)
                st.success("Thank you! 💙")
            except OSError as exc:
                st.error(f"Could not save feedback: {exc}")


# ------------------------------------------------------------------- sidebar
def render_sidebar(pages):
    """Order: logo -> pages -> CDC link -> stars -> feedback box. Returns selected page."""
    with st.sidebar:
        logo = _img("sidebar_logo.png")
        if logo:
            st.image(str(logo), use_container_width=True)

        st.markdown('<div class="sb-label">Pages</div>', unsafe_allow_html=True)
        page = st.radio(
            "page", pages,
            format_func=lambda p: f"{PAGE_ICONS.get(p, '•')}  {p}",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="sb-label">Learn more</div>', unsafe_allow_html=True)
        st.markdown(
            f'<a class="cdc-link" href="{CDC_URL}" target="_blank" rel="noopener">'
            f"<span>↗</span> {CDC_LABEL}</a>",
            unsafe_allow_html=True,
        )

        st.divider()
        _feedback_block(page)
    return page

apply_theme()

###########################################################################################################################


BASE_DIR = Path(__file__).parent

REG_PATH = BASE_DIR / "sleep_debt_xgb_regressor_modelA.joblib"
CLS_PATH = BASE_DIR / "sleep_debt_xgb_classifier_modelA.joblib"
MODELING_DATA_PATH = BASE_DIR / "Sleep_Debt_Modeling_Dataset.csv"
FULL_DATA_PATH = BASE_DIR / "Sleep_Debt_Full_Dataset.csv"


@st.cache_resource
def load_models():
    """يرجع (موديل الـ Regression، حزمة الـ Classification)."""
    reg_model = joblib.load(REG_PATH)
    cls_artifact = joblib.load(CLS_PATH)   # dict: pipeline, class_names, high_class_index, high_risk_threshold, features
    return reg_model, cls_artifact


@st.cache_data
def load_modeling_data():
    return pd.read_csv(MODELING_DATA_PATH)


@st.cache_data
def load_full_data():
    return pd.read_csv(FULL_DATA_PATH)


reg_model, cls_artifact = load_models()
modeling_df = load_modeling_data()
###############
@st.cache_data
def render_pdf_pages(pdf_path_str: str, scale: float = 2.0):
    pdf = pdfium.PdfDocument(pdf_path_str)
    images = []
    for i in range(len(pdf)):
        page = pdf[i]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        images.append(buf.getvalue())
    return images
##########
@st.cache_data
def load_excel_data(excel_path: str):
    xls = pd.ExcelFile(excel_path)
    sheets = {name: pd.read_excel(xls, sheet_name=name) for name in xls.sheet_names}
    return xls.sheet_names, sheets
#####################

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_sleep_dataset() -> pd.DataFrame:
    xlsx_path = BASE_DIR / "Sleep_Debt_Analysis_Dataset.xlsx"
    if xlsx_path.exists():
        return pd.read_excel(xlsx_path)

    csv_path = BASE_DIR / "Sleep_Debt_Analysis_Dataset.csv"
    return pd.read_csv(csv_path)
######################################################################################################################################

#model


# ---- constants ----
GENDER_LABELS = {"Male": 1, "Female": 2}

EDUCATION_LABELS = {
    "Below preparatory school": 1,
    "Preparatory / incomplete secondary": 2,
    "Secondary school or technical diploma": 3,
    "Some university / institute": 4,
    "Bachelor's degree or higher": 5,
}

REG_RMSE = 3.8  # test-set RMSE of the regression model (score points)


def _time_labels(step_minutes=15):
    """12-hour labels such as '11:00 PM' for the whole day."""
    return [datetime(2000, 1, 1, h, m).strftime("%I:%M %p").lstrip("0")
            for h in range(24) for m in range(0, 60, step_minutes)]


def _to_time(label):
    return datetime.strptime(label, "%I:%M %p").time()


TIME_LABELS = _time_labels()


def model_page():
    st.title("Sleep Debt & Mood Estimator")
    st.caption(
        "Answer a few questions about your sleep and background. "
        "Two models will estimate depressive-symptom levels from your answers."
    )

    # ------------------------------------------------------------------ form
    with st.form("sleep_form"):
        st.subheader("Your sleep")
        st.caption(
            "Bedtime = when you go to sleep. Wake-up time = when you get out of bed. "
            "Example: bedtime 11:00 PM, wake-up 7:00 AM. Please check AM / PM."
        )
        col_work, col_free = st.columns(2)
        with col_work:
            st.markdown("**On workdays**")
            work_bed = _to_time(st.selectbox("Bedtime", TIME_LABELS, index=TIME_LABELS.index("11:00 PM"), key="work_bed"))
            work_wake = _to_time(st.selectbox("Wake-up time", TIME_LABELS, index=TIME_LABELS.index("7:00 AM"), key="work_wake"))
        with col_free:
            st.markdown("**On days off**")
            free_bed = _to_time(st.selectbox("Bedtime", TIME_LABELS, index=TIME_LABELS.index("12:00 AM"), key="free_bed"))
            free_wake = _to_time(st.selectbox("Wake-up time", TIME_LABELS, index=TIME_LABELS.index("9:00 AM"), key="free_wake"))

        st.subheader("About you")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            age = st.number_input("Age", min_value=18, max_value=80, value=30, step=1)
        with col_b:
            gender = st.selectbox("Gender", list(GENDER_LABELS.keys()))
        with col_c:
            education = st.selectbox("Education level", list(EDUCATION_LABELS.keys()), index=4)

        with st.expander("Advanced options (optional)"):
            st.caption(
                "The models were trained on US data, where household income is measured "
                "relative to the US poverty line. Leave this off if it does not apply to you."
            )
            use_income = st.checkbox("Include household income")
            income = st.number_input("Annual household income (USD)", min_value=0, value=30000, step=1000)
            household = st.number_input("People in the household", min_value=1, max_value=15, value=3, step=1)

        submitted = st.form_submit_button("Calculate", type="primary")

    if not submitted:
        return

    # -------------------------------------------------------------- features
    features = build_features(
        work_bed, work_wake, free_bed, free_wake,
        age, GENDER_LABELS[gender], EDUCATION_LABELS[education],
        annual_income_usd=income if use_income else None,
        household_size=household if use_income else None,
    )

    sleep_work = features.loc[0, "SLD012"]
    sleep_free = features.loc[0, "SLD013"]
    problems = []
    for label, bed, wake, hours in [("workdays", work_bed, work_wake, sleep_work),
                                    ("days off", free_bed, free_wake, sleep_free)]:
        if not 2 <= hours <= 14:
            hint = " Did you swap your bedtime and wake-up time?" if 2 <= sleep_hours(wake, bed) <= 14 else ""
            problems.append(f"On {label} your sleep comes out as {hours:g} hours.{hint}")
    if problems:
        st.error("Sleep duration must be between 2 and 14 hours. " + " ".join(problems))
        return

    # ---------------------------------------------------------------- models
    score = float(np.clip(reg_model.predict(features)[0], 0, 24))
    low, high = max(0.0, score - REG_RMSE), min(24.0, score + REG_RMSE)

    cls_pipe = cls_artifact["pipeline"]
    risk = float(cls_pipe.predict_proba(features)[0, cls_artifact["high_class_index"]])
    threshold = float(cls_artifact["high_risk_threshold"])
    flagged = risk >= threshold

    # --------------------------------------------------------------- results
    st.divider()
    st.subheader("Results")
    left, right = st.columns(2)

    with left:
        st.markdown("#### Estimated symptom score")
        st.metric("Score (0 = none, 24 = highest)", f"{score:.1f} / 24")
        st.progress(score / 24)
        st.caption(f"Typical range: {low:.1f} to {high:.1f}")
        st.info(
            "**Regression model.** Estimates your depressive-symptom score as a number "
            "from 0 to 24. It is approximate: sleep, age and background explain only a small "
            "part of the differences between people."
        )

    with right:
        st.markdown("#### Follow-up indicator")
        if flagged:
            st.warning("**Follow-up suggested.** Your answers resemble the group with the highest symptom levels.")
        else:
            st.success("**Not flagged.** Your answers do not resemble the group with the highest symptom levels.")
        st.caption(f"Model risk score: {risk:.2f} (flag threshold: {threshold:.2f})")
        st.info(
            "**Classification model.** Checks whether your answers look like those of the highest-symptom "
            "group (score 15 or more). It is a screening-style flag, so it is set to catch more cases "
            "and will also flag many people who are fine. The risk score is a ranking score, "
            "not a true probability."
        )

    st.caption(
        "The two models answer different questions, so they can disagree "
        "(for example, a moderate score with no flag). That is expected."
    )

    with st.expander("What was sent to the models?"):
        shown = features.rename(columns={
            "SLD012": "Sleep hours (workdays)",
            "SLD013": "Sleep hours (days off)",
            "Bedtime_Shift_Hours": "Bedtime shift, days off vs workdays (h)",
            "Waketime_Shift_Hours": "Wake-up shift, days off vs workdays (h)",
            "RIDAGEYR": "Age",
            "RIAGENDR": "Gender code (1 = male, 2 = female)",
            "DMDEDUC2_Clean": "Education code (1-5)",
            "INDFMPIR": "Income-to-poverty ratio (blank = not provided)",
        })
        st.dataframe(shown.T.rename(columns={0: "Value"}))

    st.warning(
        "This is an educational tool trained on US survey data (NHANES 2021-2023). "
        "It is not a diagnosis. If you are worried about your mood, please talk to a health professional."
    )

#########################################################################################





#analses


 # analyses
@st.cache_data
def load_analysis_data() -> pd.DataFrame:
    df = load_sleep_dataset().copy()

    # الفئات العمرية
    df["Age_Group"] = pd.cut(
        df["RIDAGEYR"],
        bins=[0, 29, 44, 59, 200],
        labels=["18-29", "30-44", "45-59", "60+"],
        right=True,
    )

    # النوع
    df["Gender_Label"] = df["RIAGENDR"].map({1.0: "Male", 2.0: "Female"})

    # فئات الدخل (PIR)
    df["PIR_Group"] = pd.cut(
        df["INDFMPIR"],
        bins=[-1, 1.3, 3.5, 10],
        labels=["Low (<=1.3)", "Mid (1.3-3.5)", "High (>3.5)"],
    )

    # حالة تعويض النوم في الإجازة
    df["Comp_Status"] = np.where(
        df["Sleep_Duration_Difference"] > 0.5,
        "Compensates (>+0.5h)",
        np.where(
            df["Sleep_Duration_Difference"] < -0.5,
            "Shorter Weekend (<-0.5h)",
            "Stable (±0.5h)",
        ),
    )

    # شرائح مدة النوم في الإجازة
    df["Weekend_Sleep_Bin"] = pd.cut(
        df["SLD013"],
        bins=[0, 5, 6, 7, 8, 9, 10, 16],
        labels=["<=5h", "5-6h", "6-7h", "7-8h", "8-9h", "9-10h", ">10h"],
    )
    return df




def analysis_page() -> None:
    """Interactive Q&A Exploratory Data Analysis page (NHANES 2021-2023)."""
    st.title("Data Analysis & Key Insights")
    st.caption(
        "U.S. NHANES 2021-2023 (n = 6,337 adults; 8-item depression score n = 5,458). "
        "Click any question below to explore the interactive chart and key takeaway."
    )

    df = load_analysis_data()

    # 1. Sleep duration: Workdays vs. Days off
    with st.expander("1. How does sleep duration differ between workdays and days off?", expanded=True):
        df_sleep = df[["SLD012", "SLD013"]].dropna().melt(var_name="Day_Type", value_name="Hours")
        df_sleep["Day_Type"] = df_sleep["Day_Type"].map(
            {"SLD012": "Workday (SLD012)", "SLD013": "Days Off (SLD013)"}
        )
        fig1 = px.histogram(
            df_sleep,
            x="Hours",
            color="Day_Type",
            barmode="overlay",
            histnorm="probability density",
            nbins=24,
            opacity=0.55,
            labels={"Hours": "Sleep Duration (hours)", "Day_Type": "Period"},
            title="Sleep Duration Distribution: Workdays vs. Days Off",
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.write(
            "Average sleep duration is **7.73 hours** on workdays compared to **8.29 hours** on days off—"
            "a mean increase of **+0.56 hours** (*p* < 0.001, paired *t*-test)."
        )

    # 2. Catching up on sleep (Compensation status)
    with st.expander("2. Do participants make up for lost sleep during workdays by sleeping longer on days off?"):
        comp_counts = df["Comp_Status"].value_counts().reset_index()
        comp_counts.columns = ["Status", "Count"]
        fig2 = px.pie(
            comp_counts,
            names="Status",
            values="Count",
            hole=0.45,
            color_discrete_sequence=["#64748B", "#10B981", "#EF4444"],
            title="Days-Off Sleep Compensation Status",
        )
        fig2.update_traces(textinfo="percent+label")
        st.plotly_chart(fig2, use_container_width=True)
        st.write(
            "**56.8%** of participants maintain a stable sleep duration (±0.5 h) between workdays and days off. "
            "**34.0%** compensate by sleeping more than 0.5 hours longer on days off, while **9.2%** actually "
            "sleep less on days off."
        )

    # 3. Bedtime and wake-up time shifts
    with st.expander("3. Do bedtime and wake-up times change between workdays and days off?"):
        df_shifts = df[["Bedtime_Shift_Hours", "Waketime_Shift_Hours"]].dropna().melt(
            var_name="Shift_Type", value_name="Hours_Shifted"
        )
        df_shifts["Shift_Type"] = df_shifts["Shift_Type"].map(
            {
                "Bedtime_Shift_Hours": "Bedtime Shift (h)",
                "Waketime_Shift_Hours": "Wake-up Shift (h)",
            }
        )
        fig3 = px.histogram(
            df_shifts,
            x="Hours_Shifted",
            color="Shift_Type",
            barmode="overlay",
            nbins=30,
            opacity=0.6,
            range_x=[-4, 6],
            labels={"Hours_Shifted": "Shift (Days Off - Workdays, hours)", "Shift_Type": "Metric"},
            title="Distribution of Bedtime and Wake-up Shifts",
        )
        fig3.add_vline(x=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig3, use_container_width=True)
        st.write(
            "Most shifts skew positive (later bedtimes and later wake-up times on days off). "
            "Average absolute shifts indicate that participants frequently adjust their sleep schedule across the week."
        )

    # 4. Distribution of depression symptoms
    with st.expander("4. How are depression symptoms distributed among participants?"):
        sev_order = ["Minimal", "Mild", "Moderate", "Moderately Severe", "Severe"]
        sev_counts = df["Depression_Level"].value_counts().reindex(sev_order).fillna(0).reset_index()
        sev_counts.columns = ["Severity", "Participants"]
        fig4 = px.bar(
            sev_counts,
            x="Severity",
            y="Participants",
            text="Participants",
            color="Severity",
            title="PHQ-9 Depression Severity Distribution",
        )
        fig4.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig4.update_layout(showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)
        st.write(
            "The vast majority of participants report **Minimal (66.7%)** or **Mild (20.1%)** symptoms, "
            "while **Moderate (8.3%)**, **Moderately Severe (3.5%)**, and **Severe (1.5%)** levels account for "
            "smaller portions of the sample."
        )

    # 5. Sleep duration on days off vs. depression symptoms
    with st.expander("5. Is sleep duration on days off associated with depression symptoms?"):
        q5 = df[["Weekend_Sleep_Bin", "Depression_8Item_Score"]].dropna()
        g5 = (
            q5.groupby("Weekend_Sleep_Bin", observed=False)["Depression_8Item_Score"]
            .agg(["mean", "sem"])
            .reset_index()
        )
        g5["ci95"] = 1.96 * g5["sem"].fillna(0)
        fig5 = px.line(
            g5,
            x="Weekend_Sleep_Bin",
            y="mean",
            error_y="ci95",
            markers=True,
            labels={"Weekend_Sleep_Bin": "Days-Off Sleep Duration", "mean": "Mean 8-Item Score (±95% CI)"},
            title="Days-Off Sleep Duration vs. Mean Depression Score",
        )
        st.plotly_chart(fig5, use_container_width=True)
        st.write(
            "The overall monotonic correlation is weak and non-significant (**ρ = 0.021, p = 0.128**). "
            "However, the plot reveals a clear **U-shaped pattern**: symptom scores are lowest around **7-8 hours** "
            "and rise among both short (<=5 h) and long (>10 h) sleepers."
        )

    # 6. Timing shifts vs. depression scores
    with st.expander("6. Are changes in bedtime and wake-up times between workdays and days off associated with depression scores?"):
        metrics = [
            ("Waketime_Shift_Absolute", "|Wake-up Shift|"),
            ("Bedtime_Shift_Absolute", "|Bedtime Shift|"),
            ("Waketime_Shift_Hours", "Wake-up Shift (signed)"),
            ("Bedtime_Shift_Hours", "Bedtime Shift (signed)"),
        ]
        rows = []
        for col, label in metrics:
            sub = df[[col, "Depression_8Item_Score"]].dropna()
            if len(sub) > 2:
                rho, p = stats.spearmanr(sub[col], sub["Depression_8Item_Score"])
                rows.append({"Metric": label, "Spearman_rho": rho, "p_value": p})
        df_shift = pd.DataFrame(rows).sort_values("Spearman_rho")
        fig6 = px.bar(
            df_shift,
            x="Spearman_rho",
            y="Metric",
            orientation="h",
            text="Spearman_rho",
            labels={"Spearman_rho": "Spearman ρ", "Metric": "Timing Shift Metric"},
            title="Correlation (Spearman ρ) Between Sleep Shifts & 8-Item Score",
        )
        fig6.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig6, use_container_width=True)
        st.write(
            "The strongest association is with the absolute shift in **wake-up time** "
            "(|Wake-up Shift|: **ρ = 0.105, p < 0.001**), followed by the absolute shift in bedtime "
            "(**ρ = 0.080**). This reflects a statistical association, not causation."
        )

    # 7. Removing the sleep item (PHQ-9 vs. 8-Item Scale)
    with st.expander(
        "7. Does removing the sleep-related item from the depression scale change participants' symptom assessments?"
    ):
        pair7 = df[["PHQ9_Total", "Depression_8Item_Score"]].dropna()
        r_val, _ = stats.pearsonr(pair7["PHQ9_Total"], pair7["Depression_8Item_Score"])
        rho_val, _ = stats.spearmanr(pair7["PHQ9_Total"], pair7["Depression_8Item_Score"])
        phq_mean = pair7["PHQ9_Total"].mean()
        item8_mean = pair7["Depression_8Item_Score"].mean()
        diff_mean = (pair7["PHQ9_Total"] - pair7["Depression_8Item_Score"]).mean()

        c1, c2 = st.columns(2)
        with c1:
            df_cmp = pair7.melt(var_name="Scale", value_name="Score")
            df_cmp["Scale"] = df_cmp["Scale"].map(
                {"PHQ9_Total": "PHQ-9 (9 Items)", "Depression_8Item_Score": "8-Item (No Sleep)"}
            )
            fig7a = px.histogram(
                df_cmp,
                x="Score",
                color="Scale",
                barmode="overlay",
                nbins=25,
                opacity=0.6,
                color_discrete_map={
                    "PHQ-9 (9 Items)": "#6366F1",
                    "8-Item (No Sleep)": "#10B981",
                },
                title="Score Distribution: PHQ-9 vs. 8-Item",
            )
            fig7a.update_layout(legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig7a, use_container_width=True)

        with c2:
            agg7 = pair7.groupby(["PHQ9_Total", "Depression_8Item_Score"]).size().reset_index(name="Count")
            fig7b = px.scatter(
                agg7,
                x="PHQ9_Total",
                y="Depression_8Item_Score",
                size="Count",
                color="Count",
                labels={
                    "PHQ9_Total": "PHQ-9 Score",
                    "Depression_8Item_Score": "8-Item Score (No Sleep)",
                },
                title=f"Agreement (r = {r_val:.3f}, rho = {rho_val:.3f})",
            )
            max_s = float(max(pair7["PHQ9_Total"].max(), pair7["Depression_8Item_Score"].max()))
            fig7b.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=max_s,
                y1=max_s,
                line=dict(color="red", dash="dash", width=1.5),
            )
            st.plotly_chart(fig7b, use_container_width=True)

        st.info(
            f"**Key Takeaway:** Removing the sleep item lowers the average score by **{diff_mean:.2f} points** "
            f"(PHQ-9 mean: **{phq_mean:.2f}** vs. 8-item mean: **{item8_mean:.2f}**), "
            f"while preserving almost identical participant ranking (**Pearson r = {r_val:.3f}**, "
            f"**Spearman ρ = {rho_val:.3f}**)."
        )

    # 8. Age group & Gender moderation
    with st.expander(
        "8. Does the relationship between sleep changes and depression symptoms differ by age group and gender?"
    ):
        c1, c2 = st.columns(2)
        age_rows = []
        with c1:
            for g in ["18-29", "30-44", "45-59", "60+"]:
                sub = df[df["Age_Group"] == g][["Waketime_Shift_Absolute", "Depression_8Item_Score"]].dropna()
                if len(sub) > 2:
                    rho_a, _ = stats.spearmanr(sub["Waketime_Shift_Absolute"], sub["Depression_8Item_Score"])
                    age_rows.append({"Age Group": g, "Spearman_rho": rho_a})
            df_age_mod = pd.DataFrame(age_rows)
            df_age_mod["Direction"] = np.where(df_age_mod["Spearman_rho"] >= 0, "Positive", "Negative")
            fig8a = px.bar(
                df_age_mod,
                x="Age Group",
                y="Spearman_rho",
                color="Direction",
                text="Spearman_rho",
                color_discrete_map={"Positive": "#3B82F6", "Negative": "#EF4444"},
                labels={"Spearman_rho": "Spearman ρ"},
                title="|Wake-up Shift|-Depression ρ by Age",
            )
            fig8a.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig8a.add_hline(y=0, line_color="black")
            st.plotly_chart(fig8a, use_container_width=True)

        with c2:
            q8 = df[df["Comp_Status"] != "Shorter Weekend (<-0.5h)"].dropna(
                subset=["Gender_Label", "Depression_8Item_Score", "Comp_Status"]
            )
            fig8b = px.violin(
                q8,
                x="Gender_Label",
                y="Depression_8Item_Score",
                color="Comp_Status",
                box=True,
                points=False,
                labels={
                    "Gender_Label": "Gender",
                    "Depression_8Item_Score": "8-Item Score",
                    "Comp_Status": "Sleep Pattern",
                },
                title="Depression Score by Gender & Compensation",
            )
            fig8b.update_yaxes(range=[0, 24])
            st.plotly_chart(fig8b, use_container_width=True)

        f_sub = df[df["Gender_Label"] == "Female"][["Waketime_Shift_Absolute", "Depression_8Item_Score"]].dropna()
        m_sub = df[df["Gender_Label"] == "Male"][["Waketime_Shift_Absolute", "Depression_8Item_Score"]].dropna()
        rho_f, _ = stats.spearmanr(f_sub["Waketime_Shift_Absolute"], f_sub["Depression_8Item_Score"])
        rho_m, p_m = stats.spearmanr(m_sub["Waketime_Shift_Absolute"], m_sub["Depression_8Item_Score"])

        st.info(
            f"**Key Takeaway:** Across **age groups**, the correlation is weak and shifts direction "
            f"(slightly negative in **45-59**, slightly positive in **60+**). "
            f"Across **gender**, the wake-up shift association is stronger among **females (ρ = {rho_f:.3f}, p < 0.001)** "
            f"than **males (ρ = {rho_m:.3f}, p = {p_m:.4f})**."
        )

    # 9. Integrated view: Age x Income PIR
    with st.expander(
        "9. Are different sleep patterns associated with differences in depression scores "
        "across participants from different age and social backgrounds?"
    ):
        piv = df.pivot_table(
            index="Age_Group",
            columns="PIR_Group",
            values="Depression_8Item_Score",
            aggfunc="mean",
            observed=False,
        )
        fig9 = px.imshow(
            piv,
            text_auto=".2f",
            aspect="auto",
            labels={"x": "Income Bracket (INDFMPIR)", "y": "Age Group", "color": "Mean 8-Item Score"},
            title="Mean Depression Score by Age Group & Income Level",
        )
        st.plotly_chart(fig9, use_container_width=True)

        st.info(
            "**Key Takeaway:** The highest average symptom scores appear in younger adults aged **18-29** "
            "with middle (**5.60**) and low (**4.80**) income ratios, gradually decreasing to the lowest mean score "
            "among adults aged **60+** in the high-income group (**1.88**)."
        )




##################################################################################################################




def excel_page():
    st.title("Excel Dashboard — Sleep Debt & Depression Risk")
    st.markdown(
        "Interactive view of the **Excel Dashboard** exported as landscape PDF pages, "
        "plus direct access to the raw dataset and quick Plotly charts."
    )

    # المسارات (عدّلها لو الملفات في فولدر فرعي)
    excel_path = "Sleep_Debt_Full_Dataset.xlsx"
    # بيقبل الاسمين تحسبًا لو ملفك متسجل بامتداد مكرر
    pdf_candidates = [
        "Sleep_Debt_Excel_Dashboard.pdf",
        "Sleep_Debt_Excel_Dashboard_Clean.pdf",
        "Sleep_Debt_Excel_Dashboard.pdf.pdf",
    ]
    pdf_path = next((p for p in pdf_candidates if os.path.exists(p)), None)

    # أزرار التحميل في الأعلى
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(excel_path):
            with open(excel_path, "rb") as f:
                st.download_button(
                    label="Download Excel Workbook (.xlsx)",
                    data=f,
                    file_name="Sleep_Debt_Full_Dataset.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
        else:
            st.warning(f"Excel file not found: `{excel_path}`")

    with col2:
        if pdf_path:
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="Download Excel Dashboard PDF",
                    data=f,
                    file_name="Sleep_Debt_Excel_Dashboard.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
        else:
            st.warning("Excel Dashboard PDF not found in the project folder.")

    st.divider()

    # التبويبات الرئيسية زي Power BI
    tab_dash, tab_data, tab_charts = st.tabs(
        ["Dashboard View", "Dataset Preview", "Quick Interactive Charts"]
    )

    # 1) تبويب عرض الداشبورد (كل صفحة PDF في تاب لوحدها)
    with tab_dash:
        if pdf_path:
            try:
                pages = render_pdf_pages(pdf_path, scale=2.0)
                if len(pages) == 1:
                    st.image(
                        pages[0],
                        caption="Excel Dashboard — Page 1 of 1",
                        use_container_width=True,
                    )
                else:
                    page_tabs = st.tabs([f"Page {i + 1}" for i in range(len(pages))])
                    for i, p_tab in enumerate(page_tabs):
                        with p_tab:
                            st.image(
                                pages[i],
                                caption=f"Excel Dashboard — Page {i + 1} of {len(pages)}",
                                use_container_width=True,
                            )
            except Exception as e:
                st.error(f"Error rendering PDF pages: {e}")
        else:
            st.info(
                "Please place `Sleep_Debt_Excel_Dashboard.pdf` inside the same folder as `app_sleep_dept.py`."
            )

    # 2) تبويب معاينة البيانات من ملف الإكسل
    with tab_data:
        if os.path.exists(excel_path):
            try:
                df = pd.read_excel(excel_path, sheet_name="Sleep_Debt_Full_Dataset")
                st.write(f"**Rows:** {df.shape[0]:,} | **Columns:** {df.shape[1]}")
                st.dataframe(df.head(100), use_container_width=True)
            except Exception as e:
                st.error(f"Error loading Excel data: {e}")
        else:
            st.warning("Excel dataset file not found.")

    # 3) تبويب شارتات تفاعلية سريعة
    with tab_charts:
        if os.path.exists(excel_path):
            try:
                df = pd.read_excel(excel_path, sheet_name="Sleep_Debt_Full_Dataset")
                c1, c2 = st.columns(2)

                with c1:
                    if "Waketime_Shift_Group" in df.columns and "Depression_8Item_Score" in df.columns:
                        grp = (
                            df.groupby("Waketime_Shift_Group")["Depression_8Item_Score"]
                            .mean()
                            .reset_index()
                        )
                        fig1 = px.bar(
                            grp,
                            x="Waketime_Shift_Group",
                            y="Depression_8Item_Score",
                            title="Avg Depression Score by Waketime Shift",
                            color="Depression_8Item_Score",
                        )
                        st.plotly_chart(fig1, use_container_width=True)

                with c2:
                    if "Sleep_Change_Group" in df.columns and "Depression_8Item_Score" in df.columns:
                        grp2 = (
                            df.groupby("Sleep_Change_Group")["Depression_8Item_Score"]
                            .mean()
                            .reset_index()
                        )
                        fig2 = px.bar(
                            grp2,
                            x="Sleep_Change_Group",
                            y="Depression_8Item_Score",
                            title="Avg Depression Score by Sleep Change Group",
                            color="Depression_8Item_Score",
                        )
                        st.plotly_chart(fig2, use_container_width=True)
            except Exception as e:
                st.error(f"Error generating charts: {e}")

###############################################################




def powerbi_page():
    st.title("Power BI Dashboard")
    st.caption(
        "Browse the 3 Power BI report views below or download the interactive .PBIX file."
    )

    pdf_path = BASE_DIR / "Sleep_Debt_Effect power bi Dashboard.pdf"
    pbix_path = BASE_DIR / "Sleep_Debt_Effect_Dashboard.pbix"

    if pbix_path.exists():
        with open(pbix_path, "rb") as f:
            st.download_button(
                label="Download Interactive .PBIX",
                data=f.read(),
                file_name=pbix_path.name,
                mime="application/octet-stream",
            )
    else:
        st.info("ملف `Sleep_Debt_Effect_Dashboard.pbix` غير موجود في نفس الفولدر حاليًا.")

    if not pdf_path.exists():
        st.error(f"ملف الـ PDF غير موجود في المسار: `{pdf_path}`")
        return

    pages = render_pdf_pages(str(pdf_path))
    if len(pages) < 3:
        st.warning("ملف الـ PDF يحتوي على أقل من 3 صفحات.")
        for idx, img_bytes in enumerate(pages, start=1):
            st.image(img_bytes, caption=f"Page {idx}", use_container_width=True)
        return

    tab1, tab2, tab3 = st.tabs([
        "1. Sleep Overview",
        "2. Timing & Mood",
        "3. Demographics",
    ])

    with tab1:
        st.image(pages[2], caption="1. Sleep Overview", use_container_width=True)
    with tab2:
        st.image(pages[1], caption="2. Timing & Mood", use_container_width=True)
    with tab3:
        st.image(pages[0], caption="3. Demographics", use_container_width=True)


#############################################################

def tableau_page():
    st.title("Tableau Dashboard")
    st.caption("Browse the Tableau dashboard pages below or download the interactive workbook.")

    pdf_path = BASE_DIR / "Tablu Dashboard.pdf"
    twb_path = next(
        (BASE_DIR / n for n in ("Tablu Dashboard.twbx", "Tablu Dashboard.twb") if (BASE_DIR / n).exists()),
        None,
    )

    if twb_path is not None:
        with open(twb_path, "rb") as f:
            st.download_button(
                label="Download Tableau Workbook",
                data=f.read(),
                file_name=twb_path.name,
                mime="application/octet-stream",
            )
    else:
        st.info("Tableau workbook (`Tablu Dashboard.twbx` / `.twb`) not found in the project folder.")

    if not pdf_path.exists():
        st.error(f"PDF file not found: `{pdf_path}`")
        return

    pages = render_pdf_pages(str(pdf_path))
    if len(pages) == 1:
        st.image(pages[0], caption="Tableau Dashboard", use_container_width=True)
        return

    tabs = st.tabs([f"Page {i + 1}" for i in range(len(pages))])
    for i, tab in enumerate(tabs):
        with tab:
            st.image(pages[i], caption=f"Tableau Dashboard — Page {i + 1} of {len(pages)}",
                     use_container_width=True)


#############################################################

_DOCTOR_ASSIST_CSS = """
<style>
.da-header-title {
    font-size: 1.65rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 0.2rem;
    letter-spacing: -0.01em;
}
.da-header-sub {
    font-size: 0.88rem;
    color: #94a3b8;
    margin-bottom: 1.1rem;
}
.da-context-card {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1.1rem;
    color: #e2e8f0;
    font-size: 0.95rem;
}
.da-context-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 0.25rem;
}
.da-msg-card {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin-top: 0.7rem;
    color: #e2e8f0;
    line-height: 1.55;
    font-size: 0.94rem;
}
.da-msg-user {
    background-color: #0f172a;
    border-color: #1e3a8a;
}
.da-msg-role {
    font-size: 0.76rem;
    font-weight: 600;
    color: #93c5fd;
    margin-bottom: 0.3rem;
    letter-spacing: 0.03em;
}
.da-msg-role-user {
    color: #cbd5e1;
}
div[data-testid="stTextInput"] input {
    background-color: #1e2022 !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    padding: 0.6rem 0.8rem !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
}
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button {
    background-color: #5B6CE0 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.45rem 1.1rem !important;
    font-weight: 500 !important;
}
div[data-testid="stButton"] > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #4B5BD0 !important;
    color: #ffffff !important;
}
</style>
"""


def _build_dynamic_system_prompt() -> str:
    """Appends optional session calculator result without blocking general chat."""
    user_result = st.session_state.get("last_calculator_result")
    if not user_result:
        return (
            f"{SYSTEM_PROMPT}\n\n"
            "CURRENT_USER_RESULT: None provided yet. Answer general project, dataset, "
            "model, and sleep hygiene questions freely, and note calmly that no calculator "
            "result is attached yet if asked about a personal result."
        )
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"CURRENT_USER_RESULT: {user_result}"
    )


def _call_groq_assistant(api_key: str, messages: list[dict[str, str]]) -> str:
    """Sends conversation history + system prompt to Groq and returns assistant reply."""
    client = Groq(api_key=api_key)
    payload = [{"role": "system", "content": _build_dynamic_system_prompt()}] + messages
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=payload,
        temperature=0.4,
        max_completion_tokens=700,
    )
    content = completion.choices[0].message.content
    return (content or "").strip()


def Doctor_Assist_page() -> None:
    """Renders the Doctor Assist AI page inside the Streamlit app."""
    st.markdown(_DOCTOR_ASSIST_CSS, unsafe_allow_html=True)

    st.markdown('<div class="da-header-title">Doctor Assist</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="da-header-sub">'
        "Sleep Debt &amp; Depression Risk Assistant (U.S. NHANES 2021-2023) — "
        "Statistical and educational guidance only; not a medical diagnosis."
        "</div>",
        unsafe_allow_html=True,
    )

    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "API key was not found. Please check your external text file variable "
            "(`groq_api_key` / `groq_api_key.txt`) or Streamlit secrets (`GROQ_API_KEY`)."
        )
        return

    user_result = st.session_state.get("last_calculator_result")
    context_text = (
        str(user_result)
        if user_result
        else "No calculator result attached yet. General project, dataset, model, and sleep questions are available."
    )
    st.markdown(
        f'<div class="da-context-card">'
        f'<div class="da-context-label">Session Context</div>'
        f"<div>{context_text}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if "doctor_assist_messages" not in st.session_state:
        st.session_state.doctor_assist_messages = []

    with st.form(key="doctor_assist_form", clear_on_submit=True):
        question_input = st.text_input(
            "Ask Doctor Assist",
            placeholder="Ask about the project, NHANES data, models, or sleep hygiene (AR / EN)...",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question_input and question_input.strip():
        prompt_to_send = question_input.strip()
        st.session_state.doctor_assist_messages.append(
            {"role": "user", "content": prompt_to_send}
        )
        with st.spinner("Generating response..."):
            try:
                history_for_api = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.doctor_assist_messages
                    if m["role"] in ("user", "assistant")
                ]
                reply = _call_groq_assistant(api_key, history_for_api)
            except Exception as exc:
                reply = f"Request failed: {exc}"

        st.session_state.doctor_assist_messages.append(
            {"role": "assistant", "content": reply}
        )

    for msg in reversed(st.session_state.doctor_assist_messages):
        is_user = msg["role"] == "user"
        card_cls = "da-msg-card da-msg-user" if is_user else "da-msg-card"
        role_cls = "da-msg-role da-msg-role-user" if is_user else "da-msg-role"
        role_label = "You" if is_user else "Doctor Assist"
        st.markdown(
            f'<div class="{card_cls}">'
            f'<div class="{role_cls}">{role_label}</div>'
            f"<div>{msg['content']}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )



#####################################################################################################################

def _load_image(filename: str):
    """Safely load an image file from the project directory if available."""
    if os.path.exists(filename):
        try:
            return Image.open(filename)
        except Exception:
            return None
    return None


def about_page():
    st.title("About & Supervision")
    st.markdown(
        "This capstone project was developed as part of the training program delivered at the "
        "**National Telecommunication Institute (NTI)** and hosted at **Creativa Innovation Hub "
        "(Alexandria)**, under the supervision of **Dr. Mohammad Safwat** and instructor "
        "**Eng. Hassan Ibrahim**."
    )

    st.divider()

    # Institutional Logos & Overview
    creativa_img = _load_image("creativa.jpg")
    nti_img = _load_image("nti.jpg")

    col_creativa, col_nti = st.columns(2, gap="large")

    with col_creativa:
        if creativa_img is not None:
            st.image(creativa_img, use_container_width=True)
        st.markdown("### Creativa — Digital Innovation Hub")
        st.markdown(
            "Digital innovation and entrepreneurship hub hosting the training environment in "
            "Alexandria. "
            "[Creativa Hub Alexandria on LinkedIn](https://www.linkedin.com/company/creativa-hub-alexandria/posts/)"
        )

    with col_nti:
        if nti_img is not None:
            st.image(nti_img, use_container_width=True)
        st.markdown("### NTI — National Telecommunication Institute")
        st.markdown(
            "Provided technical supervision, analytics curriculum guidance, and hands-on "
            "mentorship throughout the capstone development lifecycle."
        )

    st.divider()

    # Supervision & Mentorship
    st.subheader("Supervision & Mentorship")
    sup_col1, sup_col2 = st.columns(2)

    with sup_col1:
        st.markdown(
            "**Program / Instructor Lead:**\n\n"
            "Dr. Mohammad Safwat — "
            "[LinkedIn Profile](https://www.linkedin.com/in/dr-mohammad-safwat)"
        )

    with sup_col2:
        st.markdown(
            "**Technical Instructor:**\n\n"
            "Hassan Ibrahim — "
            "[LinkedIn Profile](https://www.linkedin.com/in/hassan-ibrahim-36a13b388/)"
        )

    st.divider()

    # Project Team
    st.subheader("Project Team")
    team_col1, team_col2, team_col3 = st.columns(3)

    with team_col1:
        st.markdown(
            "**Ahmed Hany**\n\n"
            "[LinkedIn Profile](https://www.linkedin.com/in/ahmed-hany-722970415)"
        )

    with team_col2:
        st.markdown(
            "**Rofida Ibrahim**\n\n"
            "[LinkedIn Profile](https://www.linkedin.com/in/rofida-ibrahim/)"
        )

    with team_col3:
        st.markdown(
            "**Ahmed Wahba**\n\n"
            "[LinkedIn Profile](https://www.linkedin.com/in/ahmed-wahba-iti/)"
        )

    st.divider()

    # Share / QR code (end of page)
    st.subheader("Share the Dashboard")
    qr_img = None
    for qr_name in ("QR.png", "QR.jpg", "QR.jpeg"):
        qr_img = _load_image(qr_name)
        if qr_img is not None:
            break

    qr_col, txt_col = st.columns([1, 2], gap="large")
    with qr_col:
        if qr_img is not None:
            st.image(qr_img, use_container_width=True)
        else:
            st.info("Place `QR.png` in the project folder.")
    with txt_col:
        st.markdown(
            "Scan the QR code with your phone to open the live dashboard.\n\n"
            "[Open the dashboard](https://sleepdebt-yq9ptishkavbt4hnvf8teg.streamlit.app/)"
        )


##############################################################################################################################


PAGES = [
    "Model",
    "Analysis",
    "Excel Dashboard",
    "Power BI Dashboard",
    "Tableau Dashboard",
    "Doctor Assist",
    "About",
]

page = render_sidebar(PAGES)
render_banner()

if page == "Model":
    model_page()
elif page == "Analysis":
    analysis_page()
elif page == "Excel Dashboard":
    excel_page()
elif page == "Power BI Dashboard":
    powerbi_page()
elif page == "Tableau Dashboard":
    tableau_page()
elif page == "Doctor Assist":
    Doctor_Assist_page()
elif page == "About":
    about_page()
