import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    mean_absolute_error, r2_score
)
import warnings
warnings.filterwarnings("ignore")

# ========================
# PAGE CONFIG
# ========================
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="💼",
    layout="wide"
)

# ========================
# CUSTOM CSS
# ========================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
        background-color: #ffffff !important;
    }

    .main { background-color: #ffffff !important; }

    section[data-testid="stSidebar"] {
        background-color: #f7f7f7 !important;
    }

    .hero-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: white;
        padding: 40px;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 30px;
    }

    .hero-box h1 { font-size: 2.5rem; font-weight: 700; margin-bottom: 5px; }
    .hero-box p  { font-size: 1.1rem; color: #a0c4ff; }

    .metric-card {
        background: white;
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        border-left: 5px solid #0f3460;
    }

    .metric-card h2 { font-size: 2rem; color: #0f3460; font-weight: 700; margin: 0; }
    .metric-card p  { color: #666; font-size: 0.9rem; margin: 5px 0 0 0; }

    .upload-box {
        background: white;
        border: 2px dashed #0f3460;
        border-radius: 20px;
        padding: 50px;
        text-align: center;
        margin: 30px auto;
        max-width: 600px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px; background: white; padding: 10px;
        border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }

    .stTabs [data-baseweb="tab"] {
        background: #f0f4ff; border-radius: 8px;
        padding: 10px 20px; font-weight: 600; color: #0f3460;
    }

    .stTabs [aria-selected="true"] {
        background: #0f3460 !important; color: white !important;
    }

    .section-title {
        font-size: 1.4rem; font-weight: 700; color: #0f3460;
        margin-bottom: 15px; padding-bottom: 8px;
        border-bottom: 3px solid #0f3460;
    }

    .insight-box {
        background: linear-gradient(135deg, #e8f4f8, #f0e8ff);
        border-radius: 12px; padding: 15px 20px;
        margin: 10px 0; border-left: 4px solid #0f3460;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0f3460, #16213e);
        color: white; border: none; border-radius: 10px;
        padding: 12px 30px; font-weight: 600;
        font-size: 1rem; width: 100%;
    }

    .login-card {
        background: white; border-radius: 20px;
        padding: 50px 40px; box-shadow: 0 8px 30px rgba(0,0,0,0.12);
        max-width: 420px; margin: 60px auto; text-align: center;
    }

    .login-card h2 { color: #0f3460; font-size: 1.8rem; font-weight: 700; margin-bottom: 8px; }
    .login-card p  { color: #888; margin-bottom: 30px; font-size: 0.95rem; }

    .pred-result {
        background: linear-gradient(135deg, #0f3460, #16213e);
        color: white; border-radius: 15px; padding: 30px;
        text-align: center; margin: 20px 0;
    }

    .pred-result h2 { font-size: 2.5rem; margin: 0; }
    .pred-result p  { color: #a0c4ff; margin: 5px 0 0 0; }
</style>
""", unsafe_allow_html=True)

# ========================
# LOGIN SYSTEM
# ========================
VALID_USERNAME = "yash123"
VALID_PASSWORD = "yash@123"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def do_login(username, password):
    if username == VALID_USERNAME and password == VALID_PASSWORD:
        st.session_state.logged_in = True
    else:
        st.session_state.login_error = True

if not st.session_state.logged_in:
    if "captcha_text" not in st.session_state:
        st.session_state.captcha_text = "".join(np.random.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), 5))
    if "login_error" not in st.session_state:
        st.session_state.login_error = False
    if "captcha_error" not in st.session_state:
        st.session_state.captcha_error = False

    def refresh_captcha():
        st.session_state.captcha_text = "".join(np.random.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), 5))
        st.session_state.captcha_error = False

    st.markdown("""
    <div class="login-card">
        <h2>💼 Employee Performance</h2>
        <p>Sign in to access the predictor</p>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown("### 🔐 Login")
        username_input = st.text_input("👤 Username", placeholder="Enter username")
        password_input = st.text_input("🔑 Password", type="password", placeholder="Enter password")

        st.markdown("#### Captcha")
        st.markdown(
            f"""
            <div style="padding:12px 16px; background:#f0f4ff; border:1px dashed #0f3460; border-radius:10px; text-align:center; font-size:22px; font-weight:700; letter-spacing:4px; color:#0f3460; margin-bottom:10px;">
                {st.session_state.captcha_text}
            </div>
            """,
            unsafe_allow_html=True
        )
        captcha_input = st.text_input("✍️ Enter captcha text", placeholder="Type the captcha shown above")

        c1, c2 = st.columns([1, 1])
        with c1:
            login_pressed = st.button("Login →")
        with c2:
            if st.button("↻ Refresh Captcha"):
                refresh_captcha()
                st.rerun()

        if login_pressed:
            if captcha_input.strip().upper() != st.session_state.captcha_text:
                st.session_state.captcha_error = True
                st.error("❌ Captcha does not match. Please try again.")
            else:
                do_login(username_input, password_input)
                if st.session_state.logged_in:
                    st.rerun()

        if st.session_state.get("login_error"):
            st.error("❌ Invalid username or password. Please try again.")
            st.session_state.login_error = False

    st.stop()

# ========================
# LOGOUT
# ========================
col_title, col_logout = st.columns([8, 1])
with col_logout:
    if st.button("🚪 Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ========================
# HERO HEADER
# ========================
st.markdown("""
<div class="hero-box">
    <h1>💼 Employee Performance Predictor</h1>
    <p>Upload your employee dataset • Explore insights • Predict performance scores & promotions</p>
</div>
""", unsafe_allow_html=True)

# ========================
# FILE UPLOAD
# ========================
st.markdown("<div class='upload-box'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "📂 Upload Employee CSV file",
    type=["csv"],
    help="Upload a CSV with employee data (e.g., Age, Department, Salary, Performance_Score, Promotion)"
)
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is None:
    st.info("👆 Please upload your employee CSV file to begin.")
    st.markdown("""
    **Expected columns in your dataset:**
    - `Emp_ID`, `Name`, `Gender`, `Age`
    - `Department`, `City`, `Employment_Type`
    - `Experience_Years`, `Working_Hours_Per_Day`
    - `Projects_Handled`, `Leaves_Taken`, `Salary`
    - `Performance_Score` *(target for regression)*
    - `Promotion` *(target for classification)*
    """)
    st.stop()

# ========================
# LOAD & PREPARE DATA
# ========================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df

df = load_data(uploaded_file)

# Identify column types
SKIP_COLS = ['Emp_ID', 'Name']
num_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in SKIP_COLS]
cat_cols = [c for c in df.select_dtypes(include='object').columns if c not in SKIP_COLS]

# Impute numeric missing values
if num_cols:
    imp = SimpleImputer(strategy="mean")
    df[num_cols] = imp.fit_transform(df[num_cols])

TARGET_SCORE     = 'Performance_Score'
TARGET_PROMO     = 'Promotion'
has_score        = TARGET_SCORE in df.columns
has_promo        = TARGET_PROMO in df.columns

# ========================
# TOP METRICS
# ========================
st.markdown("### 📊 Workforce Overview")
cols_m = st.columns(5)
metric_data = [
    (len(df), "Total Employees"),
    (df['Department'].nunique() if 'Department' in df.columns else "—", "Departments"),
    (f"{df[TARGET_SCORE].mean():.1f}" if has_score else "—", "Avg Performance Score"),
    (f"{(df[TARGET_PROMO]=='Yes').sum()}" if has_promo else "—", "Promoted Employees"),
    (df.isnull().sum().sum(), "Missing Values"),
]
for col, (val, label) in zip(cols_m, metric_data):
    with col:
        st.markdown(f"<div class='metric-card'><h2>{val}</h2><p>{label}</p></div>", unsafe_allow_html=True)

st.markdown("---")



def find_employee_match(dataframe, query):
    """Return the first matching employee row by Emp_ID or Name (case-insensitive exact match)."""
    if not query:
        return None

    q = str(query).strip().lower()
    if not q:
        return None

    for col in ["Emp_ID", "Name"]:
        if col in dataframe.columns:
            series = dataframe[col].astype(str).str.strip().str.lower()
            matched = dataframe[series == q]
            if not matched.empty:
                return matched.iloc[0]

    return None


def get_feature_default(dataframe, row, feature):
    """Build a sensible default value for a widget based on an optional matched employee row."""
    if feature not in dataframe.columns:
        return None

    if row is not None and pd.notna(row.get(feature, np.nan)):
        return row[feature]

    if pd.api.types.is_numeric_dtype(dataframe[feature]):
        return float(dataframe[feature].dropna().mean()) if not dataframe[feature].dropna().empty else 0.0

    values = dataframe[feature].dropna().astype(str).tolist()
    return values[0] if values else ""


@st.cache_data(show_spinner=False)
def train_regression_model(X, y):
    """Train and cache a regression model plus diagnostics."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=80,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
        "mae": mae,
        "r2": r2,
    }


@st.cache_data(show_spinner=False)
def train_classification_model(X, y):
    """Train and cache a classification model plus diagnostics."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )
    model = RandomForestClassifier(
        n_estimators=80,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred_test)
    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
        "acc": acc,
    }


def employee_label(row):
    """Return a readable employee label for annotations."""
    if row is None:
        return "Selected Employee"
    if 'Name' in row.index and pd.notna(row['Name']):
        return str(row['Name'])
    if 'Emp_ID' in row.index and pd.notna(row['Emp_ID']):
        return str(row['Emp_ID'])
    return "Selected Employee"


def get_selected_value(row, column):
    """Safely get a value from the selected employee row."""
    if row is None or column not in row.index:
        return np.nan
    value = row[column]
    return value if pd.notna(value) else np.nan


def estimate_salary(current_salary, performance_band):
    """Simple business heuristic for expected salary after review."""
    if current_salary is None or pd.isna(current_salary):
        return np.nan
    band = str(performance_band).lower()
    multiplier = 1.00
    if 'excellent' in band:
        multiplier = 1.15
    elif 'good' in band:
        multiplier = 1.08
    elif 'average' in band:
        multiplier = 1.03
    elif 'needs improvement' in band:
        multiplier = 0.98
    return float(current_salary) * multiplier


def render_final_summary(
    *,
    selected_name,
    selected_id,
    performance_band=None,
    performance_score=None,
    score_max=None,
    score_pct=None,
    promotion_pct=None,
    current_salary=None,
    salary_column_present=False,
    top_features=None,
    rank_percentile=None,
):
    """Render a compact business-style summary at the end of prediction."""
    st.markdown("## 📋 Final Result Summary")
    cols = st.columns(4)

    with cols[0]:
        st.metric("Performance", performance_band or "—")

    with cols[1]:
        st.metric("Promotion Chance", f"{promotion_pct:.1f}%" if promotion_pct is not None else "—")

    with cols[2]:
        expected_salary = estimate_salary(current_salary, performance_band if performance_band is not None else "")
        if salary_column_present and pd.notna(expected_salary):
            st.metric("Expected Salary", f"₹{expected_salary:,.0f}")
        elif salary_column_present and pd.notna(current_salary):
            st.metric("Expected Salary", f"₹{float(current_salary):,.0f}")
        else:
            st.metric("Expected Salary", "—")

    with cols[3]:
        if rank_percentile is not None and pd.notna(rank_percentile):
            st.metric("Position", f"Top {max(1, 100 - int(rank_percentile))}%")
        else:
            st.metric("Position", "—")

    left, right = st.columns([2, 1])

    with left:
        summary_parts = []
        if selected_name or selected_id:
            summary_parts.append(f"Employee: **{selected_name or selected_id}**")
        if performance_score is not None and score_max not in [None, 0, np.nan]:
            summary_parts.append(f"Predicted score: **{float(performance_score):.1f}/{float(score_max):.0f}**")
        if score_pct is not None and pd.notna(score_pct):
            summary_parts.append(f"Score share: **{float(score_pct):.1f}%**")
        if promotion_pct is not None:
            summary_parts.append(f"Promotion probability: **{float(promotion_pct):.1f}%**")
        if current_salary is not None and pd.notna(current_salary):
            summary_parts.append(f"Current salary: **₹{float(current_salary):,.0f}**")
        if rank_percentile is not None and pd.notna(rank_percentile):
            summary_parts.append(f"Estimated percentile: **Top {100 - int(rank_percentile)}%**")
        if top_features:
            summary_parts.append(f"Top model drivers: **{', '.join(top_features[:3])}**")

        st.info(" • ".join(summary_parts) if summary_parts else "Prediction completed.")

    with right:
        if performance_band is not None:
            band_lower = performance_band.lower()
            if 'excellent' in band_lower:
                st.success("Top performer")
            elif 'good' in band_lower:
                st.info("Strong performer")
            elif 'average' in band_lower:
                st.warning("Mid-range performer")
            elif 'promot' in band_lower or 'likely' in band_lower:
                st.success("Promotion likely")
            else:
                st.error("Needs support")
# ========================
# TABS
# ========================
tab_predict, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🤖 Predict Performance",
    "📊 Score Distribution",
    "🔗 Correlation Analysis",
    "👥 Category Breakdown",
    "📈 Performance Trends",
    "🏆 Top & Bottom Performers",
    "📌 Employee Insights",
])

# ────────────────────────────────────
# TAB 2: SCORE DISTRIBUTION
# ────────────────────────────────────
with tab2:
    st.markdown("<div class='section-title'>📊 Performance Score Distributions</div>", unsafe_allow_html=True)

    if not num_cols:
        st.warning("No numeric columns found.")
    else:
        selected_cols = st.multiselect("Select columns to visualize", num_cols,
                                       default=[TARGET_SCORE] if has_score else num_cols[:3])

        if selected_cols:
            fig, axes = plt.subplots(len(selected_cols), 2, figsize=(14, 4 * len(selected_cols)))
            fig.patch.set_facecolor('#ffffff')

            if len(selected_cols) == 1:
                axes = [axes]

            for i, col in enumerate(selected_cols):
                axes[i][0].hist(df[col].dropna(), bins=20, color='#0f3460', edgecolor='white', alpha=0.85)
                axes[i][0].set_title(f'Histogram: {col}', fontweight='bold', color='#0f3460')
                axes[i][0].set_facecolor('#f8f9ff')
                axes[i][0].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.1f}')
                axes[i][0].legend()

                axes[i][1].boxplot(df[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor='#0f3460', alpha=0.7),
                    medianprops=dict(color='white', linewidth=2),
                    whiskerprops=dict(color='#0f3460'),
                    capprops=dict(color='#0f3460'))
                axes[i][1].set_title(f'Box Plot: {col}', fontweight='bold', color='#0f3460')
                axes[i][1].set_facecolor('#f8f9ff')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown("<div class='insight-box'>💡 <b>Insight:</b> Red dashed line = mean score. Dots beyond whiskers in box plot = outlier employees. These could be star performers or ones needing support.</div>", unsafe_allow_html=True)

# ────────────────────────────────────
# TAB 3: CORRELATION
# ────────────────────────────────────
with tab3:
    st.markdown("<div class='section-title'>🔗 Feature Correlation with Performance</div>", unsafe_allow_html=True)

    if len(num_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation.")
    else:
        corr = df[num_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor('#ffffff')
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
        ax.set_title("Employee Feature Correlation Matrix", fontsize=14,
                     fontweight='bold', color='#0f3460', pad=20)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        if has_score:
            st.markdown("<div class='section-title'>🎯 Drivers of Performance Score</div>", unsafe_allow_html=True)
            score_corr = corr[TARGET_SCORE].drop(TARGET_SCORE).sort_values(key=abs, ascending=False)
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            fig2.patch.set_facecolor('#ffffff')
            colors = ['#2d6a4f' if v > 0 else '#e63946' for v in score_corr.values]
            ax2.barh(score_corr.index, score_corr.values, color=colors, alpha=0.85)
            ax2.axvline(0, color='black', linewidth=0.8)
            ax2.set_title(f'Correlation with {TARGET_SCORE}', fontweight='bold', color='#0f3460')
            ax2.set_facecolor('#f8f9ff')
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

        st.markdown("<div class='insight-box'>💡 <b>Insight:</b> Green bars = positive drivers of performance (more → higher score). Red bars = negative drivers. Focus HR efforts on the strongest predictors.</div>", unsafe_allow_html=True)

# ────────────────────────────────────
# TAB 4: CATEGORY BREAKDOWN
# ────────────────────────────────────
with tab4:
    st.markdown("<div class='section-title'>👥 Department & Category Analysis</div>", unsafe_allow_html=True)

    if not cat_cols or not num_cols:
        st.warning("Need both categorical and numeric columns.")
    else:
        cat_select = st.selectbox("Select Categorical Column", cat_cols,
                                   index=cat_cols.index('Department') if 'Department' in cat_cols else 0)
        num_select = st.selectbox("Select Metric to Compare", num_cols,
                                   index=num_cols.index(TARGET_SCORE) if has_score else 0)

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            fig.patch.set_facecolor('#ffffff')
            means = df.groupby(cat_select)[num_select].mean().sort_values(ascending=False)
            bars = ax.bar(means.index, means.values,
                          color=plt.cm.Blues(np.linspace(0.4, 0.9, len(means))))
            ax.set_title(f'Avg {num_select} by {cat_select}', fontweight='bold', color='#0f3460')
            ax.set_facecolor('#f8f9ff')
            plt.xticks(rotation=30, ha='right', fontsize=9)
            for bar, val in zip(bars, means.values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                        f'{val:.1f}', ha='center', fontsize=8, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(7, 5))
            fig.patch.set_facecolor('#ffffff')
            counts = df[cat_select].value_counts()
            ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                   colors=plt.cm.Blues(np.linspace(0.3, 0.9, len(counts))),
                   startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
            ax.set_title(f'Employee Distribution: {cat_select}', fontweight='bold', color='#0f3460')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Promotion breakdown if available
        if has_promo and cat_select in cat_cols:
            st.markdown("<div class='section-title'>🎯 Promotion Rate by Category</div>", unsafe_allow_html=True)
            promo_rate = df.groupby(cat_select)[TARGET_PROMO].apply(lambda x: (x == 'Yes').mean() * 100)
            fig3, ax3 = plt.subplots(figsize=(10, 4))
            fig3.patch.set_facecolor('#ffffff')
            colors3 = plt.cm.Greens(np.linspace(0.4, 0.9, len(promo_rate)))
            ax3.bar(promo_rate.index, promo_rate.values, color=colors3, edgecolor='white')
            ax3.set_ylabel('Promotion Rate (%)', fontweight='bold')
            ax3.set_title(f'Promotion Rate by {cat_select}', fontweight='bold', color='#0f3460')
            ax3.set_facecolor('#f8f9ff')
            plt.xticks(rotation=30, ha='right')
            for i, (idx, val) in enumerate(promo_rate.items()):
                ax3.text(i, val + 0.5, f'{val:.0f}%', ha='center', fontweight='bold', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close()

        # Violin
        st.markdown("<div class='section-title'>🎻 Score Spread per Group</div>", unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(12, 5))
        fig4.patch.set_facecolor('#ffffff')
        unique_cats = df[cat_select].dropna().unique().tolist()
        groups = [df[df[cat_select] == g][num_select].dropna().values for g in unique_cats]
        groups = [g for g in groups if len(g) > 0]
        if groups:
            parts = ax4.violinplot(groups, showmedians=True)
            for pc in parts['bodies']:
                pc.set_facecolor('#0f3460')
                pc.set_alpha(0.7)
            ax4.set_xticks(range(1, len(unique_cats)+1))
            ax4.set_xticklabels(unique_cats, rotation=20, ha='right')
            ax4.set_title(f'{num_select} by {cat_select}', fontweight='bold', color='#0f3460')
            ax4.set_facecolor('#f8f9ff')
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

        st.markdown("<div class='insight-box'>💡 <b>Insight:</b> Departments with high promotion rates but low performance scores may indicate lenient criteria. Align promotion policy with performance data.</div>", unsafe_allow_html=True)

# ────────────────────────────────────
# TAB 5: PERFORMANCE TRENDS
# ────────────────────────────────────
with tab5:
    st.markdown("<div class='section-title'>📈 Performance Scatter & Trends</div>", unsafe_allow_html=True)

    if len(num_cols) < 2:
        st.warning("Need at least 2 numeric columns.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            x_axis = st.selectbox("X-axis", num_cols,
                                   index=num_cols.index('Experience_Years') if 'Experience_Years' in num_cols else 0)
        with col2:
            y_axis = st.selectbox("Y-axis", num_cols,
                                   index=num_cols.index(TARGET_SCORE) if has_score else min(1, len(num_cols)-1))

        color_by = st.selectbox("Color by", ["None"] + cat_cols)

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#f8f9ff')

        if color_by != "None":
            categories = df[color_by].unique()
            colors = plt.cm.tab10(np.linspace(0, 1, len(categories)))
            for cat, color in zip(categories, colors):
                subset = df[df[color_by] == cat]
                ax.scatter(subset[x_axis], subset[y_axis], label=cat, alpha=0.7, color=color, s=80)
            ax.legend(title=color_by, fontsize=8)
        else:
            ax.scatter(df[x_axis], df[y_axis], color='#0f3460', alpha=0.6, s=80)

        try:
            z = np.polyfit(df[x_axis].dropna(), df[y_axis].dropna(), 1)
            p = np.poly1d(z)
            xline = np.linspace(df[x_axis].min(), df[x_axis].max(), 100)
            ax.plot(xline, p(xline), 'r--', linewidth=2, label='Trend Line')
            ax.legend()
        except Exception:
            pass

        ax.set_xlabel(x_axis, fontweight='bold')
        ax.set_ylabel(y_axis, fontweight='bold')
        ax.set_title(f'{x_axis} vs {y_axis}', fontweight='bold', color='#0f3460', fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("<div class='insight-box'>💡 <b>Insight:</b> Red dashed trend line = overall direction. If Experience vs Performance slopes upward, senior employees tend to score higher — validate with HR policy.</div>", unsafe_allow_html=True)

# ────────────────────────────────────
# TAB 6: TOP & BOTTOM PERFORMERS
# ────────────────────────────────────
with tab6:
    st.markdown("<div class='section-title'>🏆 Top & Bottom Employee Performers</div>", unsafe_allow_html=True)

    if not num_cols:
        st.warning("No numeric columns found.")
    else:
        rank_col = st.selectbox("Rank by", num_cols,
                                 index=num_cols.index(TARGET_SCORE) if has_score else 0)
        n = st.slider("Show top/bottom N employees", 3, min(20, len(df)), min(5, len(df)))

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**🥇 Top Performers**")
            top = df.nlargest(n, rank_col).reset_index(drop=True)
            top.index += 1
            st.dataframe(top, use_container_width=True)
        with col2:
            st.markdown("**📉 Needs Improvement**")
            bottom = df.nsmallest(n, rank_col).reset_index(drop=True)
            bottom.index += 1
            st.dataframe(bottom, use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#ffffff')

        top_label = top.get('Name', top.index).values if 'Name' in top.columns else [f'#{i}' for i in range(1, n+1)]
        bot_label  = bottom.get('Name', bottom.index).values if 'Name' in bottom.columns else [f'#{i}' for i in range(1, n+1)]

        axes[0].barh(range(n), top[rank_col].values[::-1], color='#0f3460', alpha=0.85)
        axes[0].set_yticks(range(n))
        axes[0].set_yticklabels(top_label[::-1], fontsize=8)
        axes[0].set_title(f'Top {n} Employees', fontweight='bold', color='#0f3460')
        axes[0].set_facecolor('#f8f9ff')
        axes[0].set_xlabel(rank_col)

        axes[1].barh(range(n), bottom[rank_col].values, color='#e63946', alpha=0.85)
        axes[1].set_yticks(range(n))
        axes[1].set_yticklabels(bot_label, fontsize=8)
        axes[1].set_title(f'Bottom {n} Employees', fontweight='bold', color='#e63946')
        axes[1].set_facecolor('#f8f9ff')
        axes[1].set_xlabel(rank_col)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Score bands
        st.markdown("<div class='section-title'>🎯 Performance Band Distribution</div>", unsafe_allow_html=True)
        band_col = st.selectbox("Select column for band analysis", num_cols,
                                 index=num_cols.index(TARGET_SCORE) if has_score else 0, key="band")
        max_val = df[band_col].max()

        def get_band(score):
            pct = score / max_val * 100
            if pct >= 80: return "🌟 Excellent (80-100%)"
            elif pct >= 60: return "✅ Good (60-79%)"
            elif pct >= 40: return "⚠️ Average (40-59%)"
            else: return "❌ Needs Improvement (<40%)"

        df['Score Band'] = df[band_col].apply(get_band)
        band_counts = df['Score Band'].value_counts()

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        fig2.patch.set_facecolor('#ffffff')
        colors_band = ['#2d6a4f', '#0f3460', '#e9c46a', '#e63946']
        bars2 = ax2.bar(band_counts.index, band_counts.values,
                        color=colors_band[:len(band_counts)], edgecolor='white', linewidth=2)
        for bar, val in zip(bars2, band_counts.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                     str(val), ha='center', fontweight='bold')
        ax2.set_title(f'Employee Bands ({band_col})', fontweight='bold', color='#0f3460')
        ax2.set_facecolor('#f8f9ff')
        ax2.set_ylabel('Count')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        st.markdown("<div class='insight-box'>💡 <b>Insight:</b> Use bands to prioritise interventions — Excellent → retain & reward; Needs Improvement → targeted coaching plans.</div>", unsafe_allow_html=True)
        df.drop(columns=['Score Band'], inplace=True, errors='ignore')

# ────────────────────────────────────
# TAB 1: PREDICT PERFORMANCE
# ────────────────────────────────────

with tab_predict:
    st.markdown("<div class='section-title'>🤖 ML-Powered Performance Prediction</div>", unsafe_allow_html=True)

    FEATURE_CANDIDATES = [
        'Emp_ID', 'Name',
        'Age', 'Experience_Years', 'Working_Hours_Per_Day',
        'Projects_Handled', 'Leaves_Taken', 'Salary',
        'Department', 'Gender', 'Employment_Type', 'City'
    ]

    LOOKUP_ONLY_COLS = ['Emp_ID', 'Name']
    model_features = [f for f in FEATURE_CANDIDATES if f in df.columns and f not in LOOKUP_ONLY_COLS]
    available_features = model_features

    if not available_features:
        st.warning("Could not find expected feature columns in the uploaded dataset.")
        st.stop()

    df_ml = df[available_features].copy()

    encoders = {}
    for c in df_ml.select_dtypes(include='object').columns:
        if c in ["Emp_ID", "Name"]:
            continue
        le = LabelEncoder()
        df_ml[c] = le.fit_transform(df_ml[c].astype(str))
        encoders[c] = le

    st.markdown("#### 🧠 Choose Prediction Task")
    pred_type = st.radio(
        "What do you want to predict?",
        ["🎯 Performance Score (Regression)", "📈 Promotion Likelihood (Classification)"],
        horizontal=True
    )

    lookup_cols = [c for c in ["Emp_ID", "Name"] if c in df.columns]
    matched_row = None
    employee_locked = False

    st.markdown("#### 🔎 Search Existing Employee")
    if lookup_cols:
        lookup_query = st.text_input(
            "Enter Employee ID or Name",
            placeholder="Type employee ID or name exactly as in CSV"
        )
        if lookup_query.strip():
            matched_row = find_employee_match(df, lookup_query)
            if matched_row is not None:
                employee_locked = True
                st.success(f"Matched employee found: {matched_row.get('Name', matched_row.get('Emp_ID', 'Employee'))}")
                cols_show = lookup_cols + [c for c in ['Age', 'Department', 'City'] if c in df.columns]
                st.dataframe(pd.DataFrame([matched_row[cols_show]]), use_container_width=True)
                st.caption("Matched record detected. All editable fields below are locked to prevent accidental changes.")
            else:
                st.warning("No exact match found in Emp_ID or Name.")
    else:
        st.info("Your CSV does not contain Emp_ID or Name, so manual entry will be used.")

    with st.form("prediction_form"):
        st.markdown("#### ⚙️ Enter Employee Details")

        inputs = {}
        for feat in available_features:
            default_val = get_feature_default(df, matched_row, feat)

            if feat == 'Age':
                default_val = int(default_val) if pd.notna(default_val) else 35
                inputs[feat] = st.slider(
                    "Age", 20, 65,
                    default_val if 20 <= default_val <= 65 else 35,
                    disabled=employee_locked
                )
            elif feat == 'Experience_Years':
                default_val = int(default_val) if pd.notna(default_val) else 5
                inputs[feat] = st.slider(
                    "Experience (Years)", 0, 40,
                    default_val if 0 <= default_val <= 40 else 5,
                    disabled=employee_locked
                )
            elif feat == 'Working_Hours_Per_Day':
                default_val = int(default_val) if pd.notna(default_val) else 8
                inputs[feat] = st.slider(
                    "Working Hours/Day", 4, 14,
                    default_val if 4 <= default_val <= 14 else 8,
                    disabled=employee_locked
                )
            elif feat == 'Projects_Handled':
                default_val = int(default_val) if pd.notna(default_val) else 8
                inputs[feat] = st.slider(
                    "Projects Handled", 1, 30,
                    default_val if 1 <= default_val <= 30 else 8,
                    disabled=employee_locked
                )
            elif feat == 'Leaves_Taken':
                default_val = int(default_val) if pd.notna(default_val) else 10
                inputs[feat] = st.slider(
                    "Leaves Taken", 0, 30,
                    default_val if 0 <= default_val <= 30 else 10,
                    disabled=employee_locked
                )
            elif feat == 'Salary':
                default_val = int(default_val) if pd.notna(default_val) else 60000
                inputs[feat] = st.number_input(
                    "Salary (₹)", 20000, 500000,
                    default_val if 20000 <= default_val <= 500000 else 60000,
                    step=5000,
                    disabled=employee_locked
                )
            elif feat in ["Department", "Gender", "Employment_Type", "City"]:
                opts = df[feat].dropna().astype(str).unique().tolist() or ["Unknown"]
                default_val = str(default_val) if pd.notna(default_val) else opts[0]
                default_idx = opts.index(default_val) if default_val in opts else 0
                sel = st.selectbox(
                    feat.replace("_", " "),
                    opts,
                    index=default_idx,
                    disabled=employee_locked
                )
                inputs[feat] = encoders[feat].transform([sel])[0] if feat in encoders else sel
            else:
                if pd.api.types.is_numeric_dtype(df[feat]):
                    inputs[feat] = st.number_input(
                        feat,
                        value=float(default_val) if pd.notna(default_val) else 0.0,
                        disabled=employee_locked
                    )
                else:
                    inputs[feat] = st.text_input(
                        feat,
                        value=str(default_val) if pd.notna(default_val) else "",
                        disabled=employee_locked
                    )

        predict_btn = st.form_submit_button("🚀 Predict Performance")

    st.markdown("---")
    st.markdown("#### 📊 Prediction Results")

    if predict_btn:
        selected_name = str(matched_row['Name']) if matched_row is not None and 'Name' in matched_row.index and pd.notna(matched_row['Name']) else None
        selected_id = str(matched_row['Emp_ID']) if matched_row is not None and 'Emp_ID' in matched_row.index and pd.notna(matched_row['Emp_ID']) else None
        X_input = pd.DataFrame([inputs]).reindex(columns=df_ml.columns, fill_value=0)

        if "Regression" in pred_type:
            if not has_score:
                st.error(f"Column '{TARGET_SCORE}' not found in dataset.")
            elif df[TARGET_SCORE].dropna().nunique() < 2:
                st.error(f"Column '{TARGET_SCORE}' must contain at least two different values.")
            else:
                bundle = train_regression_model(df_ml, df[TARGET_SCORE].values)
                model = bundle["model"]
                y_test = np.asarray(bundle["y_test"])
                y_pred_test = np.asarray(bundle["y_pred_test"])
                mae = bundle["mae"]
                r2 = bundle["r2"]

                pred_score = float(model.predict(X_input)[0])
                max_v = float(df[TARGET_SCORE].max()) if pd.notna(df[TARGET_SCORE].max()) else 0
                pct = (pred_score / max_v * 100) if max_v not in [0, np.nan] else 0
                if pct >= 80:
                    label, emoji = "Excellent", "🌟"
                elif pct >= 60:
                    label, emoji = "Good", "✅"
                elif pct >= 40:
                    label, emoji = "Average", "⚠️"
                else:
                    label, emoji = "Needs Improvement", "❌"

                st.markdown(f"""
                <div class='pred-result'>
                    <p>Predicted Performance Score</p>
                    <h2>{pred_score:.1f} / {max_v:.0f}</h2>
                    <p>{emoji} {label}</p>
                </div>
                """, unsafe_allow_html=True)

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("MAE (Test)", f"{mae:.2f}")
                col_b.metric("R² Score", f"{r2:.2f}")
                col_c.metric("Predicted % of Max", f"{pct:.1f}%")

                st.markdown("##### 📈 Performance Diagnostics")
                with st.expander("Show 6 prediction charts", expanded=True):
                    c1, c2 = st.columns(2)

                    with c1:
                        fig1, ax1 = plt.subplots(figsize=(6, 4))
                        ax1.scatter(y_test, y_pred_test, alpha=0.7)
                        min_v = float(min(y_test.min(), y_pred_test.min()))
                        max_v_line = float(max(y_test.max(), y_pred_test.max()))
                        ax1.plot([min_v, max_v_line], [min_v, max_v_line], linestyle='--')
                        ax1.set_title("Actual vs Predicted", fontweight='bold', color='#0f3460')
                        ax1.set_xlabel("Actual")
                        ax1.set_ylabel("Predicted")
                        ax1.grid(True, alpha=0.2)
                        st.pyplot(fig1, use_container_width=True)
                        plt.close(fig1)

                    with c2:
                        residuals = y_test - y_pred_test
                        fig2, ax2 = plt.subplots(figsize=(6, 4))
                        ax2.hist(residuals, bins=18, edgecolor='white', alpha=0.85)
                        ax2.axvline(0, linestyle='--')
                        ax2.set_title("Residual Distribution", fontweight='bold', color='#0f3460')
                        ax2.set_xlabel("Residual")
                        ax2.set_ylabel("Count")
                        st.pyplot(fig2, use_container_width=True)
                        plt.close(fig2)

                    c3, c4 = st.columns(2)
                    with c3:
                        n_show = min(25, len(y_test))
                        fig3, ax3 = plt.subplots(figsize=(6, 4))
                        ax3.plot(range(n_show), y_test[:n_show], marker='o', label='Actual')
                        ax3.plot(range(n_show), y_pred_test[:n_show], marker='o', label='Predicted')
                        ax3.set_title("Sample-wise Comparison", fontweight='bold', color='#0f3460')
                        ax3.set_xlabel("Sample")
                        ax3.set_ylabel("Score")
                        ax3.legend()
                        ax3.grid(True, alpha=0.2)
                        st.pyplot(fig3, use_container_width=True)
                        plt.close(fig3)

                    with c4:
                        fi = pd.Series(model.feature_importances_, index=df_ml.columns).sort_values(ascending=True)
                        fig4, ax4 = plt.subplots(figsize=(6, 4))
                        ax4.barh(fi.index, fi.values)
                        ax4.set_title("Feature Importance", fontweight='bold', color='#0f3460')
                        ax4.set_xlabel("Importance")
                        st.pyplot(fig4, use_container_width=True)
                        plt.close(fig4)
                        top_features = fi.sort_values(ascending=False).head(3).index.tolist()

                    c5, c6 = st.columns(2)
                    with c5:
                        fig5, ax5 = plt.subplots(figsize=(6, 4))
                        ax5.hist(df[TARGET_SCORE].dropna(), bins=20, alpha=0.7, edgecolor='white')
                        ax5.axvline(pred_score, linestyle='--')
                        ax5.set_title("Score Distribution + Prediction", fontweight='bold', color='#0f3460')
                        ax5.set_xlabel("Score")
                        ax5.set_ylabel("Count")
                        st.pyplot(fig5, use_container_width=True)
                        plt.close(fig5)

                    with c6:
                        abs_err = np.abs(y_test - y_pred_test)
                        fig6, ax6 = plt.subplots(figsize=(6, 4))
                        ax6.bar(range(min(20, len(abs_err))), abs_err[:20])
                        ax6.set_title("Absolute Error (First 20 Samples)", fontweight='bold', color='#0f3460')
                        ax6.set_xlabel("Sample")
                        ax6.set_ylabel("|Error|")
                        st.pyplot(fig6, use_container_width=True)
                        plt.close(fig6)

                st.markdown("<div class='insight-box'>💡 The model was trained on your uploaded employee dataset. Higher R² = better fit. The six charts show how stable the prediction is, where the model makes mistakes, and which features matter most.</div>", unsafe_allow_html=True)

                rank_percentile = None
                if has_score:
                    try:
                        rank_percentile = float((df[TARGET_SCORE] <= pred_score).mean() * 100)
                    except Exception:
                        rank_percentile = None

                render_final_summary(
                    selected_name=selected_name,
                    selected_id=selected_id,
                    performance_band=label,
                    performance_score=pred_score,
                    score_max=max_v,
                    score_pct=pct,
                    promotion_pct=None,
                    current_salary=inputs.get('Salary', np.nan),
                    salary_column_present=('Salary' in df.columns),
                    top_features=top_features if 'top_features' in locals() else None,
                    rank_percentile=rank_percentile,
                )

        else:
            if not has_promo:
                st.error(f"Column '{TARGET_PROMO}' not found in dataset.")
            elif df[TARGET_PROMO].dropna().astype(str).nunique() < 2:
                st.error(f"Column '{TARGET_PROMO}' must contain at least two classes.")
            else:
                y = (df[TARGET_PROMO].astype(str).str.lower().isin(["yes", "1", "true", "y"])).astype(int).values
                X = df_ml.copy()

                bundle = train_classification_model(X, y)
                model = bundle["model"]
                X_test = bundle["X_test"]
                y_test = np.asarray(bundle["y_test"])
                y_pred_test = np.asarray(bundle["y_pred_test"])
                acc = bundle["acc"]

                X_input_aligned = X_input.reindex(columns=X.columns, fill_value=0)
                pred_proba = model.predict_proba(X_input_aligned)[0]
                pred_class = model.predict(X_input_aligned)[0]
                promo_pct = pred_proba[1] * 100
                outcome = "Likely to be Promoted ✅" if pred_class == 1 else "Promotion Unlikely ❌"

                st.markdown(f"""
                <div class='pred-result'>
                    <p>Promotion Probability</p>
                    <h2>{promo_pct:.1f}%</h2>
                    <p>{outcome}</p>
                </div>
                """, unsafe_allow_html=True)

                st.metric("Model Accuracy (Test)", f"{acc*100:.1f}%")

                st.markdown("##### 📈 Promotion Diagnostics")
                with st.expander("Show prediction charts", expanded=True):
                    c1, c2 = st.columns(2)
                    with c1:
                        fig_g, ax_g = plt.subplots(figsize=(6, 4))
                        bar_color = '#2d6a4f' if pred_class == 1 else '#e63946'
                        ax_g.barh(['Promotion\nProbability'], [promo_pct], color=bar_color, alpha=0.85, height=0.4)
                        ax_g.barh(['Promotion\nProbability'], [100 - promo_pct], left=[promo_pct],
                                  color='#eeeeee', alpha=0.5, height=0.4)
                        ax_g.set_xlim(0, 100)
                        ax_g.set_xlabel('Probability (%)', fontweight='bold')
                        ax_g.axvline(50, color='black', linestyle='--', linewidth=1, label='50% threshold')
                        ax_g.text(promo_pct / 2, 0, f'{promo_pct:.1f}%', va='center', ha='center',
                                  fontweight='bold', color='white', fontsize=12)
                        ax_g.legend()
                        st.pyplot(fig_g, use_container_width=True)
                        plt.close(fig_g)

                    with c2:
                        cm = confusion_matrix(y_test, y_pred_test)
                        fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
                        im = ax_cm.imshow(cm)
                        ax_cm.set_title("Confusion Matrix", fontweight='bold', color='#0f3460')
                        ax_cm.set_xlabel("Predicted")
                        ax_cm.set_ylabel("Actual")
                        for i in range(cm.shape[0]):
                            for j in range(cm.shape[1]):
                                ax_cm.text(j, i, cm[i, j], ha='center', va='center')
                        fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
                        st.pyplot(fig_cm, use_container_width=True)
                        plt.close(fig_cm)

                    c3, c4 = st.columns(2)
                    with c3:
                        fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
                        fig_fi2, ax_fi2 = plt.subplots(figsize=(6, 4))
                        ax_fi2.barh(fi.index, fi.values)
                        ax_fi2.set_title("Promotion Feature Importance", fontweight='bold', color='#0f3460')
                        ax_fi2.set_xlabel("Importance")
                        st.pyplot(fig_fi2, use_container_width=True)
                        plt.close(fig_fi2)
                        top_features = fi.sort_values(ascending=False).head(3).index.tolist()

                    with c4:
                        test_proba = model.predict_proba(X_test)[:, 1]
                        fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
                        ax_hist.hist(test_proba, bins=15, edgecolor='white', alpha=0.85)
                        ax_hist.axvline(0.5, linestyle='--')
                        ax_hist.set_title("Test Probability Distribution", fontweight='bold', color='#0f3460')
                        ax_hist.set_xlabel("Promotion Probability")
                        ax_hist.set_ylabel("Count")
                        st.pyplot(fig_hist, use_container_width=True)
                        plt.close(fig_hist)

                    c5, c6 = st.columns(2)
                    with c5:
                        actual_counts = pd.Series(y).value_counts().sort_index()
                        fig_bal, ax_bal = plt.subplots(figsize=(6, 4))
                        ax_bal.bar(['No', 'Yes'], [actual_counts.get(0, 0), actual_counts.get(1, 0)])
                        ax_bal.set_title("Class Balance", fontweight='bold', color='#0f3460')
                        ax_bal.set_ylabel("Count")
                        st.pyplot(fig_bal, use_container_width=True)
                        plt.close(fig_bal)

                    with c6:
                        fig_thr, ax_thr = plt.subplots(figsize=(6, 4))
                        ax_thr.plot([0, 50, 100], [0, 1, 1], linestyle='--')
                        ax_thr.axvline(promo_pct, linestyle='--')
                        ax_thr.set_title("Threshold View", fontweight='bold', color='#0f3460')
                        ax_thr.set_xlabel("Probability (%)")
                        ax_thr.set_ylabel("Decision")
                        st.pyplot(fig_thr, use_container_width=True)
                        plt.close(fig_thr)

                st.markdown("<div class='insight-box'>💡 Values above 50% → promotion likely. The charts show the decision boundary, model confidence, and how the classifier behaves on your dataset.</div>", unsafe_allow_html=True)

                rank_percentile = None
                if has_score and TARGET_SCORE in df.columns:
                    try:
                        if matched_row is not None and TARGET_SCORE in matched_row.index and pd.notna(matched_row[TARGET_SCORE]):
                            rank_percentile = float((df[TARGET_SCORE] <= float(matched_row[TARGET_SCORE])).mean() * 100)
                        else:
                            rank_percentile = float((df[TARGET_SCORE] <= df[TARGET_SCORE].median()).mean() * 100)
                    except Exception:
                        rank_percentile = None

                current_salary = inputs.get('Salary', np.nan)
                render_final_summary(
                    selected_name=selected_name,
                    selected_id=selected_id,
                    performance_band=("Likely to be Promoted" if pred_class == 1 else "Promotion Unlikely"),
                    performance_score=None,
                    score_max=None,
                    score_pct=None,
                    promotion_pct=promo_pct,
                    current_salary=current_salary,
                    salary_column_present=('Salary' in df.columns),
                    top_features=top_features if 'top_features' in locals() else None,
                    rank_percentile=rank_percentile,
                )

    else:
        st.info("👈 Search an employee or enter details, then click **Predict Performance**.")
        st.markdown("""
        **What this tab does:**
        - **Performance Score Prediction** — uses a Random Forest Regressor trained on your dataset to predict the numeric performance score for any employee profile.
        - **Promotion Likelihood** — uses a Random Forest Classifier to estimate how likely an employee is to be promoted, with a probability gauge.
        - If `Emp_ID` or `Name` matches the CSV, the form is prefilled from that employee record.
        """)




# ────────────────────────────────────
# TAB 7: EMPLOYEE INSIGHTS
# ────────────────────────────────────
with tab7:
    st.markdown("<div class='section-title'>📌 Simple Employee Insights Dashboard</div>", unsafe_allow_html=True)
    st.caption("Red highlight = selected employee. Each chart includes a short explanation for quick HR review.")

    if matched_row is None:
        st.info("Search an employee in the Predict tab first to see highlighted insights here.")
    else:
        selected_name = employee_label(matched_row)
        selected_id = get_selected_value(matched_row, 'Emp_ID')
        selected_department = get_selected_value(matched_row, 'Department') if 'Department' in df.columns else np.nan

        c1, c2 = st.columns(2)
        with c1:
            if 'Department' in df.columns:
                fig, ax = plt.subplots(figsize=(7, 5))
                dept_counts = df['Department'].value_counts()
                explode = [0.12 if dept == selected_department else 0 for dept in dept_counts.index]
                colors = plt.cm.Blues(np.linspace(0.35, 0.9, len(dept_counts)))
                ax.pie(
                    dept_counts.values,
                    labels=dept_counts.index,
                    autopct='%1.1f%%',
                    startangle=90,
                    explode=explode,
                    shadow=True,
                    colors=colors,
                    wedgeprops={'edgecolor': 'white', 'linewidth': 1}
                )
                ax.set_title("Department Distribution")
                st.pyplot(fig, use_container_width=True)
                st.caption("Pie chart shows how employees are split across departments. The selected employee's department is slightly exploded.")
                st.markdown(f"**Selected employee:** {selected_name} | **Department:** {selected_department}")
                plt.close(fig)

        with c2:
            if 'Performance_Score' in df.columns and 'Salary' in df.columns:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(df['Salary'], df['Performance_Score'], alpha=0.55)
                sel_salary = get_selected_value(matched_row, 'Salary')
                sel_score = get_selected_value(matched_row, 'Performance_Score')
                if pd.notna(sel_salary) and pd.notna(sel_score):
                    ax.scatter(sel_salary, sel_score, color='red', s=220, label=f'{selected_name}')
                    ax.annotate(selected_name, (sel_salary, sel_score), textcoords="offset points", xytext=(8, 8))
                ax.set_title("Salary vs Performance")
                ax.set_xlabel("Salary")
                ax.set_ylabel("Performance Score")
                ax.legend(loc='best')
                st.pyplot(fig, use_container_width=True)
                st.caption("Each dot is an employee. The red dot marks the selected employee so you can compare salary and performance quickly.")
                plt.close(fig)

        c3, c4 = st.columns(2)
        with c3:
            if 'Experience_Years' in df.columns and 'Salary' in df.columns:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(df['Experience_Years'], df['Salary'], alpha=0.55)
                sel_exp = get_selected_value(matched_row, 'Experience_Years')
                sel_salary = get_selected_value(matched_row, 'Salary')
                if pd.notna(sel_exp) and pd.notna(sel_salary):
                    ax.scatter(sel_exp, sel_salary, color='red', s=220, label=f'{selected_name}')
                    ax.annotate(selected_name, (sel_exp, sel_salary), textcoords="offset points", xytext=(8, 8))
                ax.set_title("Experience vs Salary")
                ax.set_xlabel("Experience (Years)")
                ax.set_ylabel("Salary")
                ax.legend(loc='best')
                st.pyplot(fig, use_container_width=True)
                st.caption("This chart shows whether salary is increasing with experience. The red point shows the selected employee.")
                plt.close(fig)

        with c4:
            if 'Projects_Handled' in df.columns and has_score:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(df['Projects_Handled'], df[TARGET_SCORE], alpha=0.55)
                sel_projects = get_selected_value(matched_row, 'Projects_Handled')
                sel_score = get_selected_value(matched_row, TARGET_SCORE)
                if pd.notna(sel_projects) and pd.notna(sel_score):
                    ax.scatter(sel_projects, sel_score, color='red', s=220, label=f'{selected_name}')
                    ax.annotate(selected_name, (sel_projects, sel_score), textcoords="offset points", xytext=(8, 8))
                ax.set_title("Projects Handled vs Performance")
                ax.set_xlabel("Projects Handled")
                ax.set_ylabel("Performance Score")
                ax.legend(loc='best')
                st.pyplot(fig, use_container_width=True)
                st.caption("More projects can indicate stronger responsibility or workload. The red dot shows the selected employee.")
                plt.close(fig)

        c5, c6 = st.columns(2)
        with c5:
            if 'Leaves_Taken' in df.columns:
                fig, ax = plt.subplots(figsize=(7, 5))
                leave_counts = df['Leaves_Taken'].value_counts().sort_index()
                sel_leave = get_selected_value(matched_row, 'Leaves_Taken')
                colors = []
                for idx in leave_counts.index:
                    if pd.notna(sel_leave) and idx == sel_leave:
                        colors.append('red')
                    else:
                        colors.append('#0f3460')
                bars = ax.bar(leave_counts.index.astype(str), leave_counts.values, color=colors)
                if pd.notna(sel_leave) and str(sel_leave) in leave_counts.index.astype(str).tolist():
                    try:
                        sel_pos = leave_counts.index.astype(str).tolist().index(str(int(sel_leave)))
                        ax.text(sel_pos, leave_counts.values[sel_pos] + max(leave_counts.values) * 0.02, f'Selected: {int(sel_leave)}', ha='center', fontweight='bold', color='red')
                    except Exception:
                        pass
                ax.set_title("Leaves Taken Distribution")
                ax.set_xlabel("Leaves Taken")
                ax.set_ylabel("Employee Count")
                st.pyplot(fig, use_container_width=True)
                st.caption("Bar chart shows how many employees fall into each leave bucket. The red bar marks the selected employee's leave count.")
                plt.close(fig)

        with c6:
            if 'Age' in df.columns:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.hist(df['Age'].dropna(), bins=15)
                sel_age = get_selected_value(matched_row, 'Age')
                if pd.notna(sel_age):
                    ax.axvline(sel_age, linestyle='--')
                    ax.annotate(selected_name, (sel_age, ax.get_ylim()[1]*0.9), textcoords='offset points', xytext=(6, 0))
                ax.set_title("Age Distribution")
                ax.set_xlabel("Age")
                ax.set_ylabel("Count")
                st.pyplot(fig, use_container_width=True)
                st.caption("Histogram shows the age spread in your dataset. The selected employee is marked with a vertical line.")
                plt.close(fig)

        if has_promo:
            st.markdown("### 🎯 Promotion Ratio")
            fig, ax = plt.subplots(figsize=(6, 5))
            promo = df[TARGET_PROMO].value_counts()
            explode = [0.1 if str(k).lower() in ['yes', '1', 'true', 'y'] and str(get_selected_value(matched_row, TARGET_PROMO)).lower() in ['yes', '1', 'true', 'y'] else 0 for k in promo.index]
            ax.pie(promo.values, labels=promo.index, autopct='%1.1f%%', explode=explode, startangle=90, shadow=True)
            ax.set_title("Promotion Ratio")
            st.pyplot(fig, use_container_width=True)
            st.caption("Shows the overall promotion split in the dataset. This helps compare the selected employee's promotion status with the full team.")
            plt.close(fig)

        st.markdown("### 📝 Simple Explanation")
        st.info(
            f"{selected_name} is now highlighted in the dashboard. Red markers always mean the selected employee. Use these charts to compare name, values, and category position at a glance."
        )
# ========================
# FOOTER
# ========================
# ========================
# FOOTER
# ========================
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#666; padding:20px; background:white;'>
    💼 <b>Employee Performance Predictor</b> — Built with Streamlit, scikit-learn & Python<br>
    <small>Upload any employee CSV to get instant insights and AI-powered predictions</small>
</div>
""", unsafe_allow_html=True)
