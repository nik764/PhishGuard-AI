import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import re
import ipaddress

from urllib.parse import urlsplit

from src.url_features import extract_features
from src.url_features_v2 import extract_additional_features


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PhishGuard AI | Cybersecurity",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# URL INPUT VALIDATION
# ==========================================================

def validate_url(url):
    """Validate URL syntax before passing it to the ML model.

    This checks formatting only. It does not determine whether a
    website exists, is trustworthy, or is safe.
    """
    url = url.strip()

    if not url:
        return False, "Please enter a website URL."

    # Require an explicit HTTP or HTTPS scheme.
    try:
        parsed = urlsplit(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return False, (
                "Invalid URL. Enter a complete URL beginning with "
                "http:// or https://."
            )

        if not parsed.netloc or not parsed.hostname:
            return False, (
                "The URL is incomplete. Please enter a valid domain."
            )

        if any(char.isspace() or ord(char) < 32 for char in url):
            return False, "The URL contains spaces or invalid control characters."

        # Accessing .port also validates that a supplied port is numeric
        # and within the allowed range.
        try:
            parsed.port
        except ValueError:
            return False, "The URL contains an invalid port number."

        hostname = parsed.hostname.rstrip(".").lower()

        if not hostname:
            return False, "The URL does not contain a valid hostname."

        # A valid IP address is an acceptable host.
        try:
            ipaddress.ip_address(hostname)
            return True, None
        except ValueError:
            pass

        # Convert internationalized domain names to ASCII safely.
        try:
            hostname = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            return False, "The domain name contains invalid characters."

        if len(hostname) > 253:
            return False, "The domain name is too long."

        # Require a dotted domain for ordinary hostnames.
        if "." not in hostname:
            return False, "Invalid domain. Enter a complete website domain."

        labels = hostname.split(".")

        if any(not label for label in labels):
            return False, "The domain contains an empty section."

        for label in labels:
            if len(label) > 63:
                return False, "A section of the domain name is too long."

            if not re.fullmatch(
                r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?",
                label
            ):
                return False, "The domain contains invalid characters."

        # Basic validation of the final domain suffix.
        if not re.fullmatch(
            r"(?:[a-z]{2,}|xn--[a-z0-9-]+)",
            labels[-1]
        ):
            return False, "The website domain extension is invalid."

        return True, None

    except Exception:
        return False, "Invalid URL format. Please enter a valid website URL."


def is_trusted_domain(url):
    """Return True only for explicitly reviewed official domains."""
    try:
        hostname = urlsplit(url).hostname
        if not hostname:
            return False

        hostname = hostname.rstrip(".").lower()

        # Exact hostnames only. Do not trust arbitrary domains that
        # merely contain the word "google".
        trusted_hosts = {
            "skills.google",
            "www.skills.google",
        }
        return hostname in trusted_hosts

    except (ValueError, AttributeError):
        return False


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load(
        "models/phishing_url_model_27_features_candidate.pkl"
    )


model = load_model()


# ==========================================================
# SESSION STATE
# ==========================================================

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "last_scan" not in st.session_state:
    st.session_state.last_scan = None


# ==========================================================
# CHART HELPER: AI VOTE DOUGHNUT
# ==========================================================

def show_vote_chart(votes):
    labels = ["Potential Phishing", "Legitimate"]
    values = [votes["phishing"], votes["legitimate"]]

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        colors=["#ef4444", "#22c55e"],
        wedgeprops={
            "width": 0.38,
            "edgecolor": "#101a2d",
            "linewidth": 3
        },
        textprops={
            "color": "white",
            "fontsize": 10
        }
    )

    ax.text(
        0, 0, "MODEL\nVOTES",
        ha="center",
        va="center",
        color="white",
        fontsize=12,
        fontweight="bold"
    )

    ax.axis("equal")
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ==========================================================
# INTERACTIVE URL STRUCTURE ANALYSIS
# ==========================================================

def show_url_structure_chart(features):
    chart_features = [
        {
            "name": "URL Length",
            "key": "URLLength",
            "explanation": "Total number of characters in the URL."
        },
        {
            "name": "Domain Length",
            "key": "DomainLength",
            "explanation": "Number of characters in the domain name."
        },
        {
            "name": "Subdomain Length",
            "key": "SubdomainLength",
            "explanation": "Number of characters in the subdomain."
        },
        {
            "name": "Path Length",
            "key": "PathLength",
            "explanation": "Number of characters in the URL path."
        },
        {
            "name": "Domain Digits",
            "key": "DomainDigitCount",
            "explanation": "Number of numeric digits in the domain."
        },
        {
            "name": "Domain Hyphens",
            "key": "DomainHyphenCount",
            "explanation": "Number of hyphens in the domain."
        }
    ]

    names, values, explanations = [], [], []

    for item in chart_features:
        value = features.get(item["key"])
        if value is not None:
            names.append(item["name"])
            values.append(float(value))
            explanations.append(item["explanation"])

    if not names:
        st.warning("URL structure chart data is unavailable.")
        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=names,
            y=values,
            mode="lines+markers",
            line=dict(color="#22d3ee", width=3, shape="linear"),
            marker=dict(
                size=12,
                color="#38bdf8",
                line=dict(color="#ffffff", width=1.5)
            ),
            customdata=explanations,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Extracted value: <b>%{y}</b><br>"
                "%{customdata}<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=dict(
            text="URL Structure Analysis",
            font=dict(color="#e5edf9", size=20)
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,13,25,0)",
        font=dict(color="#cbd5e1", family="Inter"),
        height=390,
        margin=dict(l=35, r=25, t=65, b=65),
        xaxis=dict(
            title="URL Features",
            tickfont=dict(color="#e2e8f0"),
            gridcolor="rgba(148,163,184,0.12)",
            showgrid=False
        ),
        yaxis=dict(
            title="Extracted Feature Value",
            tickfont=dict(color="#e2e8f0"),
            gridcolor="rgba(148,163,184,0.18)",
            zerolinecolor="rgba(148,163,184,0.3)"
        ),
        hoverlabel=dict(
            bgcolor="#101e32",
            bordercolor="#22d3ee",
            font=dict(color="white", size=13)
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.caption(
        "This chart displays URL characteristics extracted during the scan. "
        "Different features represent different measurements; the chart is "
        "not a phishing risk score."
    )


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(37,99,235,0.13), transparent 35%),
        radial-gradient(ellipse at 90% 20%, rgba(6,182,212,0.08), transparent 30%),
        #080d19;
    color: #e5edf9;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] { background: rgba(8,13,25,0.85); }
[data-testid="stSidebar"] { background: #0b1425; border-right: 1px solid #1e2d46; }
[data-testid="stSidebar"] * { color: #dbeafe; }
h1, h2, h3 { color: #e5edf9 !important; font-weight: 800 !important; }
p, label { color: #cbd5e1; }

.brand {
    font-size: 27px; font-weight: 800; color: #ffffff; letter-spacing: -1px;
}
.brand span { color: #38bdf8; }
.brand-subtitle {
    color: #94a3b8; font-size: 11px; letter-spacing: 2px;
    text-transform: uppercase; margin-top: 3px;
}
.hero {
    background: linear-gradient(120deg, #101f39, #102b49);
    border: 1px solid #24466a; border-radius: 18px;
    padding: 30px; margin: 12px 0 25px 0;
}
.hero-label, .section-label {
    color: #38bdf8; font-size: 12px; font-weight: 700;
    letter-spacing: 2px; text-transform: uppercase;
}
.hero-title {
    color: #ffffff; font-size: 36px; font-weight: 800; margin: 10px 0;
}
.hero-description { color: #b6c8dc; font-size: 15px; line-height: 1.7; }
.info-card {
    background: linear-gradient(145deg, #111e33, #0d1728);
    border: 1px solid #21334d; border-radius: 15px;
    padding: 20px; min-height: 115px;
}
.card-label {
    color: #94a3b8; font-size: 12px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px;
}
.card-value { color: #f1f5f9; font-size: 25px; font-weight: 800; margin-top: 9px; }
.card-note { color: #64748b; font-size: 12px; margin-top: 5px; }
.result-safe {
    background: linear-gradient(120deg, #0b302b, #102d35);
    border: 1px solid #16866d; border-radius: 16px; padding: 24px;
}
.result-danger {
    background: linear-gradient(120deg, #39151e, #2a1829);
    border: 1px solid #b44b5d; border-radius: 16px; padding: 24px;
}
.result-title { font-size: 25px; font-weight: 800; color: #ffffff; }
.result-description { color: #cbd5e1; font-size: 13px; margin-top: 6px; }
.stButton > button {
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: white; border: none; border-radius: 10px;
    padding: 11px 22px; font-weight: 700; width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0e7490);
    color: white; border: none;
}
.stTextInput input {
    background: #0b1425 !important; color: white !important;
    border: 1px solid #334966 !important; border-radius: 10px !important;
}
.stTextInput input:focus { border-color: #38bdf8 !important; }
[data-testid="stMetric"] {
    background: #101b2e; border: 1px solid #243852;
    padding: 16px; border-radius: 12px;
}
[data-testid="stMetricValue"] { color: #38bdf8; }
[data-testid="stExpander"] {
    background: #101b2e; border: 1px solid #243852; border-radius: 12px;
}
hr { border-color: #243852; }
.footer { text-align: center; color: #64748b; font-size: 12px; padding: 20px 0; }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:15px 0 25px 0;">
        <div style="font-size:38px;">🛡️</div>
        <div class="brand">PhishGuard<span> AI</span></div>
        <div class="brand-subtitle">Intelligent URL Security</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        ["Dashboard", "Scan History", "About Project", "Model Information"]
    )

    st.markdown("---")

    st.markdown("""
    <div style="background:#101e32;border:1px solid #263b59;
                border-radius:12px;padding:15px;">
        <div style="color:#38bdf8;font-weight:700;">AI MODEL STATUS</div>
        <div style="color:#34d399;margin-top:8px;">● Model Loaded</div>
        <div style="color:#94a3b8;font-size:11px;margin-top:5px;">
            27-feature Random Forest
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">AI-Powered Cybersecurity</div>
        <div class="hero-title">Protect Yourself from Phishing</div>
        <div class="hero-description">
            Analyze suspicious website URLs using a machine learning
            model trained to identify potentially malicious URL patterns.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-label">SECURITY SCANNER</div>',
        unsafe_allow_html=True
    )
    st.subheader("Analyze a Website URL")

    with st.container(border=True):
        url = st.text_input(
            "Website URL",
            placeholder="https://www.example.com"
        )
        scan_button = st.button("🔍  Analyze Website URL")

    if scan_button:
        is_valid, validation_error = validate_url(url)

        if not is_valid:
            st.error(f"⚠️ {validation_error}")

        else:
            try:
                with st.spinner("Analyzing URL with the AI model..."):
                    original_features = extract_features(url)
                    additional_features = extract_additional_features(url)

                    features = {
                        **original_features,
                        **additional_features
                    }

                    expected_features = list(model.feature_names_in_)

                    if len(expected_features) != 27:
                        raise ValueError(
                            "The loaded model does not contain 27 features."
                        )

                    missing_features = [
                        feature for feature in expected_features
                        if feature not in features
                    ]

                    if missing_features:
                        raise ValueError(
                            f"Missing features: {missing_features}"
                        )

                    input_data = pd.DataFrame([{
                        feature: features[feature]
                        for feature in expected_features
                    }])

                    if input_data.isnull().any().any():
                        raise ValueError(
                            "Some extracted features contain missing values."
                        )

                    if not all(
                        pd.api.types.is_numeric_dtype(dtype)
                        for dtype in input_data.dtypes
                    ):
                        raise ValueError(
                            "Some extracted features are not numeric."
                        )

                    prediction = model.predict(input_data)[0]
                    probabilities = model.predict_proba(input_data)[0]
                    classes = list(model.classes_)

                    # Keep the model's raw output and votes visible.
                    confidence = probabilities[classes.index(prediction)]
                    phishing_vote = probabilities[classes.index(0)]
                    legitimate_vote = probabilities[classes.index(1)]

                    model_result = (
                        "Potential Phishing" if prediction == 0 else "Legitimate"
                    )

                    # A narrowly scoped exception for the verified Google Skills
                    # hosts. Numeric URL paths are NOT treated as automatically safe.
                    trusted_domain_match = is_trusted_domain(url)

                    if trusted_domain_match:
                        result = "Legitimate"
                        result_type = "legitimate"
                        classification_method = "Verified domain rule"
                    elif prediction == 0:
                        result = "Potential Phishing"
                        result_type = "phishing"
                        classification_method = "Random Forest model"
                    else:
                        result = "Legitimate"
                        result_type = "legitimate"
                        classification_method = "Random Forest model"

                    scan_record = {
                        "URL": url,
                        "Result": result,
                        "Classification Method": classification_method,
                        "Model's Original Result": model_result,
                        "Model Vote Confidence": f"{confidence * 100:.2f}%",
                        "Phishing Vote": f"{phishing_vote * 100:.2f}%",
                        "Legitimate Vote": f"{legitimate_vote * 100:.2f}%"
                    }

                    st.session_state.scan_history.insert(0, scan_record)

                    st.session_state.last_scan = {
                        **scan_record,
                        "features": features,
                        "votes": {
                            "phishing": float(phishing_vote),
                            "legitimate": float(legitimate_vote)
                        }
                    }

                st.markdown("---")
                st.markdown(
                    '<div class="section-label">ANALYSIS RESULT</div>',
                    unsafe_allow_html=True
                )

                if result_type == "legitimate":
                    if trusted_domain_match:
                        st.markdown("""
                        <div class="result-safe">
                            <div style="font-size:34px;">🛡️</div>
                            <div class="result-title">Verified Trusted Domain</div>
                            <div class="result-description">
                                This exact hostname is on PhishGuard AI's reviewed
                                trusted-domain list for Google Skills. The Random
                                Forest's original prediction is shown separately
                                in the model vote analysis below.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="result-safe">
                            <div style="font-size:34px;">🛡️</div>
                            <div class="result-title">Legitimate Classification</div>
                            <div class="result-description">
                                The AI model classified this URL as legitimate
                                based on its extracted characteristics.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-danger">
                        <div style="font-size:34px;">⚠️</div>
                        <div class="result-title">Potential Phishing Detected</div>
                        <div class="result-description">
                            The AI model identified characteristics associated
                            with phishing URLs. Avoid entering sensitive information.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.write("")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("AI Model's Original Vote Confidence", f"{confidence * 100:.2f}%")
                with col2:
                    st.metric("Features Analyzed", "27")
                with col3:
                    st.metric("ML Algorithm", "Random Forest")

                if trusted_domain_match:
                    st.info(
                        "Trusted-domain rule applied: the hostname matches "
                        "skills.google or www.skills.google. The Random Forest's "
                        "original prediction and votes remain visible below. "
                        "This exception does not apply to other URLs ending in numbers."
                    )

                st.caption(
                    "These percentages represent the Random Forest's class vote "
                    "distribution, not verified probabilities of website safety."
                )

                st.markdown("---")
                show_url_structure_chart(features)

                st.markdown("---")
                st.subheader("AI Prediction Analysis")
                chart_col, details_col = st.columns([1, 1])

                with chart_col:
                    show_vote_chart({
                        "phishing": float(phishing_vote),
                        "legitimate": float(legitimate_vote)
                    })

                with details_col:
                    st.markdown("### Model Vote Distribution")
                    st.metric("Phishing Vote", f"{phishing_vote * 100:.2f}%")
                    st.metric("Legitimate Vote", f"{legitimate_vote * 100:.2f}%")
                    st.caption(
                        "The chart visualizes the model's votes for the two "
                        "classes. It is not a website safety guarantee."
                    )

                with st.expander("🔬 View All 27 Extracted Features"):
                    feature_df = pd.DataFrame(
                        features.items(),
                        columns=["Feature", "Value"]
                    )
                    st.dataframe(
                        feature_df,
                        width="stretch",
                        hide_index=True
                    )

            except Exception as e:
                st.error(f"Unable to scan URL: {e}")

    st.markdown("---")
    st.markdown(
        '<div class="section-label">MODEL OVERVIEW</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">Machine Learning</div>
            <div class="card-value">Random Forest</div>
            <div class="card-note">Weighted classification model</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">URL Features</div>
            <div class="card-value">27 Features</div>
            <div class="card-note">URL and domain characteristics</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">Test Accuracy</div>
            <div class="card-value">98.32%</div>
            <div class="card-note">Held-out dataset evaluation</div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================================
# SCAN HISTORY
# ==========================================================

elif page == "Scan History":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">Activity Monitoring</div>
        <div class="hero-title">Scan History</div>
        <div class="hero-description">
            Review URLs analyzed during this application session.
        </div>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.scan_history
    total_scans = len(history)
    phishing_count = sum(
        1 for item in history if item["Result"] == "Potential Phishing"
    )
    legitimate_count = sum(
        1 for item in history if item["Result"] == "Legitimate"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Scans", total_scans)
    with col2:
        st.metric("Potential Phishing", phishing_count)
    with col3:
        st.metric("Legitimate", legitimate_count)

    st.markdown("---")

    if history:
        distribution_df = pd.DataFrame({
            "Result": ["Potential Phishing", "Legitimate"],
            "Scans": [phishing_count, legitimate_count]
        })

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Prediction Distribution")
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            values = [phishing_count, legitimate_count]
            labels = ["Potential Phishing", "Legitimate"]

            if sum(values) > 0:
                ax.pie(
                    values,
                    labels=labels,
                    autopct="%1.1f%%",
                    startangle=90,
                    colors=["#ef4444", "#22c55e"],
                    wedgeprops={
                        "width": 0.38,
                        "edgecolor": "#101a2d",
                        "linewidth": 3
                    },
                    textprops={"color": "white", "fontsize": 9}
                )

            ax.axis("equal")
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)

        with chart_col2:
            st.subheader("Scan Count by Result")
            st.bar_chart(
                distribution_df.set_index("Result"),
                height=300
            )

        st.markdown("---")
        st.subheader("Recent Scans")
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, width="stretch", hide_index=True)

        if st.button("🗑️ Clear Scan History"):
            st.session_state.scan_history = []
            st.session_state.last_scan = None
            st.rerun()
    else:
        st.info("No URLs have been scanned in this session yet.")
        st.caption(
            "Scan some URLs from the Dashboard to generate your charts."
        )


# ==========================================================
# ABOUT PROJECT
# ==========================================================

elif page == "About Project":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">Project Overview</div>
        <div class="hero-title">About PhishGuard AI</div>
        <div class="hero-description">
            An academic Artificial Intelligence and Machine Learning
            project focused on phishing URL detection.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Description")
    st.write("""
    PhishGuard AI is an AI-powered phishing URL detection system.
    It uses machine learning to analyze URL structure, domain
    characteristics, suspicious keywords, brand-related terms,
    and hosting platform indicators.

    A Weighted Random Forest Classifier uses these extracted
    characteristics to classify a URL as potentially phishing
    or legitimate.
    """)

    st.subheader("Technologies Used")
    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">Python</div>
            <div class="card-note">Core programming language</div>
        </div>
        """, unsafe_allow_html=True)

    with tech2:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">Scikit-learn</div>
            <div class="card-note">Machine learning library</div>
        </div>
        """, unsafe_allow_html=True)

    with tech3:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">Streamlit</div>
            <div class="card-note">Application interface</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Datasets")
    st.markdown("""
    - PhiUSIIL Phishing URL Dataset
    - LegitPhish Dataset
    - Phish360 Dataset
    """)

    st.subheader("Project Objectives")
    st.markdown("""
    - Identify potentially phishing URLs using machine learning.
    - Extract meaningful URL and domain features.
    - Apply a Random Forest classification algorithm.
    - Demonstrate how AI can support cybersecurity.
    """)

    st.info(
        "This is an academic machine learning demonstration. It analyzes "
        "URL characteristics and does not inspect live website content "
        "or guarantee website safety."
    )


# ==========================================================
# MODEL INFORMATION
# ==========================================================

elif page == "Model Information":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">Artificial Intelligence / Machine Learning</div>
        <div class="hero-title">Model Information</div>
        <div class="hero-description">
            Technical overview and evaluation results of the
            PhishGuard AI classification model.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Model Architecture")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">Algorithm</div>
            <div class="card-value">Random Forest</div>
            <div class="card-note">Ensemble learning classifier</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">Input Features</div>
            <div class="card-value">27</div>
            <div class="card-note">19 original + 8 additional features</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Model Evaluation")
    st.caption(
        "Results from the held-out test set containing 61,983 records."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Accuracy", "98.32%")
    with col2:
        st.metric("False Positives", "659")
    with col3:
        st.metric("False Negatives", "383")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Phishing Precision", "98.06%")
    with col2:
        st.metric("Phishing Recall", "98.86%")
    with col3:
        st.metric("Legitimate Recall", "97.67%")

    st.markdown("---")
    st.subheader("Model Performance Comparison")

    performance_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Phishing Precision",
            "Phishing Recall",
            "Legitimate Recall"
        ],
        "Score (%)": [98.32, 98.06, 98.86, 97.67]
    })

    st.bar_chart(
        performance_df.set_index("Metric"),
        height=350
    )

    st.caption(
        "These scores represent evaluation on the held-out dataset, "
        "not guaranteed real-world performance."
    )

    st.markdown("---")
    st.subheader("Top 10 Important Features")

    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": model.feature_names_in_,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=True
        )

        st.bar_chart(
            importance_df.set_index("Feature"),
            height=400
        )

        st.caption(
            "Feature importance indicates the relative contribution of "
            "each feature across the trained Random Forest. It does not "
            "explain an individual prediction or establish causation."
        )
    else:
        st.info("Feature importance is unavailable for this model.")

    st.markdown("---")
    st.subheader("Feature Engineering")
    st.write("""
    The model uses 27 numerical features extracted from URLs.
    These features describe URL structure, domain characteristics,
    suspicious patterns, brand keywords, and hosting platforms.
    """)

    st.markdown("""
    **Original 19 features**
    - URL and domain length
    - IP address and TLD characteristics
    - Subdomain count
    - Obfuscation indicators
    - Letters, digits and special characters
    - HTTPS indicator
    - Domain name entropy

    **Additional 8 features**
    - Suspicious keyword indicator
    - Brand keyword indicator
    - Known hosting platform indicator
    - Subdomain length
    - Domain digit count
    - Domain hyphen count
    - Path length
    - Query parameter indicator
    """)

    st.markdown("---")
    st.subheader("Model Limitations")
    st.warning("""
    - Accuracy is based on the available held-out dataset.
    - The model may produce false positives and false negatives.
    - It does not inspect website content or redirects.
    - It does not perform live domain reputation checks.
    - It cannot guarantee that a website is safe.
    """)


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")
st.markdown("""
<div class="footer">
    🛡️ <b>PhishGuard AI</b><br>
    AI-Powered Phishing URL Detection System<br>
    <span style="color:#475569;">
        Weighted Random Forest Classifier · 27 URL Features
    </span>
</div>
""", unsafe_allow_html=True)
