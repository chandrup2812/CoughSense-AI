import os
import base64
import re
import tempfile
import subprocess
from datetime import datetime

import imageio_ffmpeg
import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CoughSense AI | Respiratory Audio Research",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME / RESPONSIVE STYLING
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #071827;
        --panel: #102A3A;
        --panel-soft: #123246;
        --teal: #12C6B0;
        --blue: #3987F5;
        --text: #EAF3F8;
        --muted: #A9C0CD;
        --border: #25485B;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        color: var(--text);
        background:
            radial-gradient(ellipse at 78% 12%, rgba(0, 115, 126, .18), transparent 34%),
            radial-gradient(ellipse at 8% 88%, rgba(35, 93, 168, .16), transparent 38%),
            linear-gradient(135deg, #020B13 0%, #061827 48%, #07111F 100%);
        background-attachment: fixed;
        position: relative;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background: radial-gradient(circle at 70% 25%, rgba(18,198,176,.10), transparent 26%),
                    radial-gradient(circle at 88% 76%, rgba(255,139,63,.10), transparent 24%);
        animation: ambientPulse 9s ease-in-out infinite alternate;
    }
    @keyframes ambientPulse {
        0% { opacity: .45; transform: scale(1); }
        100% { opacity: .95; transform: scale(1.06); }
    }
    @media (prefers-reduced-motion: reduce) {
        .stApp::before { animation: none !important; }
    }

    section[data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(18,198,176,.10), transparent 34%),
            linear-gradient(180deg, #071725 0%, #06111D 100%);
        border-right: 1px solid #1B3B4E;
        box-shadow: 12px 0 35px rgba(0,0,0,.18);
    }
    section[data-testid="stSidebar"] * { color: #D9E8EF; }

    /* Premium outlined action-button navigation */
    section[data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(18,198,176,.10), transparent 34%),
            linear-gradient(180deg, #071725 0%, #06111D 100%);
        border-right: 1px solid #1B3B4E;
        box-shadow: 12px 0 35px rgba(0,0,0,.18);
    }
    section[data-testid="stSidebar"] * { color: #D9E8EF; }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 11px !important;
        padding: 12px 2px 16px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        position: relative !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        overflow: hidden !important;
        background: rgba(3, 13, 23, .48) !important;
        border: 1px solid rgba(193, 216, 228, .64) !important;
        border-radius: 13px !important;
        padding: 12px 38px 12px 15px !important;
        min-height: 48px !important;
        transition: all .2s ease !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: #DCE8EF !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        letter-spacing: .05px !important;
        margin: 0 !important;
        transition: color .2s ease !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label::after {
        content: "↗";
        position: absolute;
        right: 14px;
        top: 50%;
        transform: translateY(-50%);
        color: #A8C3D0;
        font-size: 17px;
        font-weight: 500;
        transition: transform .2s ease, color .2s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(10, 42, 57, .88) !important;
        border-color: #31D7C0 !important;
        box-shadow: 0 0 0 1px rgba(49,215,192,.10), 0 8px 22px rgba(0,0,0,.22) !important;
        transform: translateX(3px) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover::after {
        color: #5DE6D1;
        transform: translate(3px, -50%);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(100deg, #08A98F 0%, #13C5AA 100%) !important;
        border: 1px solid #6AF2D9 !important;
        box-shadow: 0 8px 24px rgba(13,185,165,.25), inset 0 1px 0 rgba(255,255,255,.22) !important;
        transform: translateX(2px) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #03252A !important;
        font-weight: 800 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::after {
        color: #03252A;
        content: "→";
        font-size: 20px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label [data-testid="stRadio"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child,
    section[data-testid="stSidebar"] div[role="radio"] > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] input {
        position: absolute !important;
        opacity: 0 !important;
        width: 1px !important;
        height: 1px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        letter-spacing: -.5px !important;
        font-size: 21px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #6F9AAA !important;
        font-size: 10px !important;
        font-weight: 800 !important;
        letter-spacing: 1.7px !important;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: #F3F8FB !important;
    }
    p, label, span { color: #D0E0E8; }

    .hero {
        background: linear-gradient(120deg, rgba(17, 66, 83, .96), rgba(15, 39, 58, .94));
        border: 1px solid #286074;
        border-radius: 22px;
        padding: 27px 30px;
        margin-bottom: 22px;
        box-shadow: 0 16px 45px rgba(0,0,0,.20);
    }
    .eyebrow {
        color: #65E2CF;
        font-weight: 800;
        letter-spacing: 2px;
        font-size: 11px;
    }
    .hero h1 { margin: 8px 0 6px 0; font-size: 38px; }
    .hero p { margin: 0; color: #C4DBE5; font-size: 15px; }

    .panel {
        background: rgba(15, 35, 50, .94);
        border: 1px solid #234456;
        border-radius: 18px;
        padding: 20px 22px;
        margin: 8px 0 18px 0;
    }
    .metric-card {
        background: linear-gradient(145deg, #123246, #102637);
        border: 1px solid #285268;
        border-radius: 16px;
        padding: 18px;
        min-height: 112px;
    }
    .metric-label {
        color: #91B4C4;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        color: #F1FBFF;
        font-family: 'Manrope', sans-serif;
        font-size: 24px;
        font-weight: 800;
        margin-top: 8px;
        overflow-wrap: anywhere;
    }
    .small-note { color: #A9C0CD; font-size: 13px; }
    .dashboard-panel {
        background: linear-gradient(145deg, rgba(10, 27, 42, .98), rgba(7, 20, 33, .98));
        border: 1px solid #1C4055;
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 14px 38px rgba(0,0,0,.20);
        min-height: 100%;
    }
    .dashboard-kicker {
        color: #43D9C1;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.8px;
        text-transform: uppercase;
    }
    .dashboard-number {
        color: #F2FAFF;
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        margin-top: 6px;
    }
    .dashboard-sub {
        color: #91AEBE;
        font-size: 12px;
    }
    .lung-stage {
        background: radial-gradient(circle at 50% 42%, rgba(0, 201, 190, .16), rgba(7, 24, 39, .08) 52%, transparent 72%);
        border: 1px solid rgba(54, 139, 161, .25);
        border-radius: 18px;
        padding: 10px;
        text-align: center;
    }
    .food-card {
        background: rgba(16, 42, 58, .96);
        border: 1px solid #2B5368;
        border-radius: 15px;
        padding: 16px 18px;
        margin: 8px 0;
    }

    div.stButton > button, div.stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #12B9AD, #35D0B8);
        color: #06202A;
        border: 0;
        border-radius: 11px;
        font-weight: 800;
        min-height: 45px;
        padding: 0 20px;
        transition: all .18s ease-in-out;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #70E8D7;
        color: #06202A;
        transform: translateY(-1px);
    }
    [data-testid="stForm"] {
        background: rgba(16, 38, 56, .95);
        border: 1px solid #24475A;
        border-radius: 16px;
        padding: 18px 20px;
    }
    [data-testid="stFileUploader"] {
        background: rgba(16, 38, 56, .92);
        border: 1px dashed #3C8793;
        border-radius: 15px;
        padding: 12px;
    }
    .stAlert { border-radius: 12px; }
    small { color: #A9C0CD !important; }

    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem 1rem; }
        .hero { padding: 21px 18px; }
        .hero h1 { font-size: 29px; }
        .panel { padding: 16px; }
        .metric-value { font-size: 20px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Optional animated DNA background asset. Keep this GIF beside app.py.
MOTION_BG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coughsense_dna_motion.gif")
if os.path.exists(MOTION_BG_PATH):
    try:
        with open(MOTION_BG_PATH, "rb") as motion_file:
            motion_bg_b64 = base64.b64encode(motion_file.read()).decode("ascii")
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image:
                    linear-gradient(90deg, rgba(2,10,18,.91), rgba(3,13,23,.76) 48%, rgba(2,10,18,.70)),
                    url("data:image/gif;base64,{motion_bg_b64}");
                background-size: cover, cover;
                background-position: center, center;
                background-attachment: fixed;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        pass


# ============================================================
# MODEL LOADING — KEEP THE ORIGINAL TRAINED MODEL
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cough_status_model_final.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "cough_feature_names.pkl")

EXPECTED_FEATURES = [
    "mfcc_mean",
    "mfcc_std",
    "rms_mean",
    "zcr_mean",
    *[f"mfcc_{i}" for i in range(1, 14)],
]


@st.cache_resource
def load_model_assets():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("cough_status_model_final.pkl was not found beside app.py.")
    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError("cough_feature_names.pkl was not found beside app.py.")

    loaded_model = joblib.load(MODEL_PATH)
    loaded_feature_names = list(joblib.load(FEATURE_PATH))
    return loaded_model, loaded_feature_names


try:
    model, feature_names = load_model_assets()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.write(
        "Check that **cough_status_model_final.pkl** and "
        "**cough_feature_names.pkl** are in the same GitHub folder as **app.py**."
    )
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()

if len(feature_names) != 17 or set(feature_names) != set(EXPECTED_FEATURES):
    st.error("The feature-name file does not match the expected 17-feature training setup.")
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================
if "participant_details" not in st.session_state:
    st.session_state["participant_details"] = {}
if "latest_result" not in st.session_state:
    st.session_state["latest_result"] = None


# ============================================================
# AUDIO CONVERSION AND FEATURE EXTRACTION
# ============================================================
SUPPORTED_FORMATS = ["wav", "mp3", "m4a", "webm", "ogg", "flac", "aac", "mp4"]


def convert_to_wav(uploaded_file):
    """Convert uploaded audio to 16 kHz mono PCM WAV using bundled FFmpeg."""
    source_path = None
    wav_path = None
    suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".audio"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as source:
            source.write(uploaded_file.getvalue())
            source_path = source.name

        wav_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        wav_path = wav_temp.name
        wav_temp.close()

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            wav_path,
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1000:]
            raise ValueError(detail or "The uploaded audio could not be decoded.")

        audio, sample_rate = librosa.load(wav_path, sr=16000, mono=True)
        if audio.size == 0:
            raise ValueError("The uploaded file contains no readable audio.")
        duration_seconds = float(len(audio) / sample_rate)
        return wav_path, duration_seconds, sample_rate

    except Exception:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
        raise
    finally:
        if source_path and os.path.exists(source_path):
            os.remove(source_path)


def extract_audio_features(audio_path):
    """
    Original 17-feature pipeline:
    global MFCC mean/std, RMS mean, ZCR mean, and MFCC 1–13 means.
    """
    audio, sample_rate = librosa.load(audio_path, sr=16000, mono=True)
    if audio.size == 0:
        raise ValueError("Audio is empty after conversion.")

    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    rms = librosa.feature.rms(y=audio)
    zcr = librosa.feature.zero_crossing_rate(audio)

    values = {
        "mfcc_mean": float(np.mean(mfcc)),
        "mfcc_std": float(np.std(mfcc)),
        "rms_mean": float(np.mean(rms)),
        "zcr_mean": float(np.mean(zcr)),
    }
    for index in range(13):
        values[f"mfcc_{index + 1}"] = float(np.mean(mfcc[index]))

    return values


def bmi_value(height_cm, weight_kg):
    if height_cm and weight_kg and height_cm > 0 and weight_kg > 0:
        return round(weight_kg / ((height_cm / 100) ** 2), 1)
    return None


# ============================================================
# NUTRITION GUIDE — GENERAL WELLNESS ONLY, NOT MODEL-BASED
# ============================================================
def build_food_guidance(symptoms, diet_preference, allergies_text, avoid_text):
    """
    Suggestions are general comfort/nutrition ideas based on self-reported
    symptoms and dietary preference. They are not medical treatment.
    The ML prediction is deliberately NOT used to generate food advice.
    """
    symptoms_lower = {item.lower() for item in symptoms}
    allergy_words = {
        word.strip().lower()
        for word in re.split(r"[,;\n]+", allergies_text or "")
        if word.strip()
    }
    avoid_words = {
        word.strip().lower()
        for word in re.split(r"[,;\n]+", avoid_text or "")
        if word.strip()
    }

    suggestions = [
        ("Hydration", "Water, and other usual fluids that suit you. Take small, frequent sips if your throat feels uncomfortable."),
        ("Balanced meals", "Rice, chapati, oats, millets, vegetables, and a suitable protein source can help maintain a balanced diet."),
        ("Protein choices", "Choose dal, beans, chickpeas, tofu, paneer, eggs, fish, or chicken according to your dietary preference."),
    ]

    if "sore throat" in symptoms_lower:
        suggestions.append(
            ("Soft and soothing foods", "Try soft rice, porridge, idli, soup, or other comfortable foods if swallowing feels sore.")
        )
    if "fever" in symptoms_lower:
        suggestions.append(
            ("Fluids and easy meals", "If appetite is low, consider small, easy-to-eat meals and regular fluids. Follow medical advice if you have a fever.")
        )
    if "cough" in symptoms_lower or "wheezing" in symptoms_lower:
        suggestions.append(
            ("Comfort options", "Warm (not very hot) drinks or soup may feel soothing. Avoid foods or drinks that you personally notice trigger discomfort or reflux.")
        )
    if "breathlessness" in symptoms_lower or "chest discomfort" in symptoms_lower:
        suggestions.append(
            ("Important health note", "Food is not a treatment for breathlessness or chest discomfort. Seek prompt medical assessment; severe or sudden symptoms need emergency care.")
        )

    if diet_preference == "Vegetarian":
        suggestions.append(
            ("Vegetarian meal ideas", "Dal with rice, vegetable khichdi, curd rice if tolerated, paneer/tofu with vegetables, or chickpea sundal.")
        )
    elif diet_preference == "Vegan":
        suggestions.append(
            ("Vegan meal ideas", "Dal, chickpeas, beans, tofu, soy foods, vegetable khichdi, and nuts/seeds if safe for you.")
        )
    elif diet_preference == "Non-vegetarian":
        suggestions.append(
            ("Meal ideas", "Choose whichever you normally eat and tolerate: egg, fish, or chicken with rice/chapati and vegetables; include plant proteins too.")
        )

    filtered = []
    for heading, description in suggestions:
        combined = f"{heading} {description}".lower()
        if any(term in combined for term in allergy_words if len(term) >= 3):
            continue
        if any(term in combined for term in avoid_words if len(term) >= 3):
            continue
        filtered.append((heading, description))

    return filtered, sorted(allergy_words), sorted(avoid_words)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
PAGES = [
    "🏠  Overview",
    "👤  Patient Information",
    "🎙️  Cough Audio Analysis",
    "📊  Prediction Results",
    "🥗  Nutrition & Food Guide",
    "📁  Reports",
    "ℹ️  About CoughSense AI",
]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 10px 16px 10px;margin:2px 0 16px 0;
                    border:1px solid rgba(49,115,132,.35);border-radius:17px;
                    background:linear-gradient(145deg,rgba(13,48,64,.88),rgba(7,24,38,.92));
                    box-shadow:0 10px 28px rgba(0,0,0,.18);">
          <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:42px;height:42px;border-radius:13px;display:flex;
                        align-items:center;justify-content:center;font-size:22px;
                        background:linear-gradient(145deg,#13BCA8,#087B83);
                        box-shadow:0 5px 16px rgba(18,198,176,.20);">🎙️</div>
            <div>
              <div style="font-family:Manrope,sans-serif;font-size:18px;font-weight:800;color:#F0FBFF;">CoughSense AI</div>
              <div style="font-size:9px;letter-spacing:1.5px;font-weight:800;color:#64CBBB;">AUDIO RESEARCH</div>
            </div>
          </div>
          <div style="margin-top:13px;height:3px;border-radius:5px;background:linear-gradient(90deg,#13BCA8,#2878A8,transparent);"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-size:10px;font-weight:800;letter-spacing:2px;color:#7295A7;padding:3px 8px 0;">WORKSPACE MENU</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("NAVIGATION", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Model: Random Forest")
    st.caption("Input: 17 audio features")
    st.caption("Audio: 16 kHz · Mono")
    st.markdown("---")
    st.caption("Research prototype · Not a diagnostic device")


# ============================================================
# COMMON HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-ASSISTED AUDIO RESEARCH PLATFORM</div>
      <h1>CoughSense AI</h1>
      <p>Explore cough-audio patterns with machine learning, review research outputs,
      and access general nutrition and comfort information.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# OVERVIEW
# ============================================================
if page.endswith("Overview"):
    st.markdown("### Respiratory research dashboard")
    st.caption("A visual workspace for cough-audio analysis — not a live hospital monitoring system.")

    # Compact summary cards; values describe the app configuration, not patient measurements.
    metric_cols = st.columns(4)
    metric_data = [
        ("MODEL ENGINE", "Random Forest", "Trained classifier"),
        ("AUDIO INPUT", "16 kHz", "Mono WAV processing"),
        ("FEATURE SET", "17", "Acoustic features"),
        ("OUTPUT LABELS", "03", "Dataset categories"),
    ]
    for col, (label, value, sub) in zip(metric_cols, metric_data):
        with col:
            st.markdown(
                f'<div class="dashboard-panel" style="padding:16px;min-height:112px;">'
                f'<div class="dashboard-kicker">{label}</div>'
                f'<div class="dashboard-number">{value}</div>'
                f'<div class="dashboard-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown(
            """
            <div class="dashboard-panel">
              <div class="dashboard-kicker">RESPIRATORY OVERVIEW</div>
              <h3 style="margin-top:7px;">Cough audio intelligence</h3>
              <p class="small-note">An illustrative respiratory anatomy visual for the research interface.
              It does not represent a patient's scan or measured lung condition.</p>
              <div class="lung-stage">
                <svg viewBox="0 0 620 390" width="100%" role="img" aria-label="Illustration of human lungs and bronchial tree">
                  <defs>
                    <radialGradient id="lungGlow" cx="50%" cy="45%" r="65%">
                      <stop offset="0%" stop-color="#29D7D0" stop-opacity=".42"/>
                      <stop offset="100%" stop-color="#1675B5" stop-opacity=".10"/>
                    </radialGradient>
                    <linearGradient id="lungFill" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0%" stop-color="#39E4DB" stop-opacity=".72"/>
                      <stop offset="100%" stop-color="#1769B4" stop-opacity=".48"/>
                    </linearGradient>
                    <filter id="softGlow">
                      <feGaussianBlur stdDeviation="7" result="blur"/>
                      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                    </filter>
                  </defs>
                  <ellipse cx="310" cy="190" rx="230" ry="165" fill="url(#lungGlow)"/>
                  <path d="M298 45 C294 82 295 105 300 132 L300 174" fill="none" stroke="#B8F7F1" stroke-width="17" stroke-linecap="round" filter="url(#softGlow)"/>
                  <path d="M322 45 C326 82 325 105 320 132 L320 174" fill="none" stroke="#64D9E5" stroke-width="9" stroke-linecap="round"/>
                  <path d="M310 160 C284 174 264 190 247 214 M310 160 C337 174 355 190 373 214" fill="none" stroke="#B8F7F1" stroke-width="13" stroke-linecap="round"/>
                  <path d="M247 214 C224 230 210 249 198 272 M247 214 C249 243 243 264 231 290 M373 214 C396 230 410 249 422 272 M373 214 C371 243 377 264 389 290" fill="none" stroke="#69DDE1" stroke-width="8" stroke-linecap="round"/>
                  <path d="M284 130 C244 106 193 119 161 160 C127 204 121 275 145 321 C160 351 195 355 226 334 C263 309 277 262 282 221 C287 185 288 155 284 130Z" fill="url(#lungFill)" stroke="#64E5DF" stroke-width="4"/>
                  <path d="M336 130 C376 106 427 119 459 160 C493 204 499 275 475 321 C460 351 425 355 394 334 C357 309 343 262 338 221 C333 185 332 155 336 130Z" fill="url(#lungFill)" stroke="#64E5DF" stroke-width="4"/>
                  <path d="M280 152 C251 179 223 214 198 272 M280 152 C257 203 254 249 231 290 M340 152 C369 179 397 214 422 272 M340 152 C363 203 366 249 389 290" fill="none" stroke="#D1FFFA" stroke-opacity=".78" stroke-width="5" stroke-linecap="round"/>
                  <path d="M310 44 L310 15" stroke="#B8F7F1" stroke-width="4" stroke-linecap="round"/>
                  <circle cx="310" cy="15" r="5" fill="#35E0D1"/>
                </svg>
              </div>
              <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:14px;">
                <span class="dashboard-sub">● Audio feature extraction</span>
                <span class="dashboard-sub">● Machine-learning classification</span>
                <span class="dashboard-sub">● Research output</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="dashboard-panel">
              <div class="dashboard-kicker">ANALYSIS PIPELINE</div>
              <h3 style="margin-top:7px;">From audio to insight</h3>
              <div class="food-card"><b>01 · Upload recording</b><p class="small-note">WAV, MP3, M4A, WEBM, OGG, FLAC, AAC or MP4.</p></div>
              <div class="food-card"><b>02 · Audio preparation</b><p class="small-note">FFmpeg converts the recording to 16 kHz mono WAV.</p></div>
              <div class="food-card"><b>03 · Feature extraction</b><p class="small-note">The original 17 MFCC, RMS and ZCR features are calculated.</p></div>
              <div class="food-card"><b>04 · Model prediction</b><p class="small-note">The saved Random Forest model returns a dataset category and class probabilities.</p></div>
              <div class="food-card"><b>05 · Review & export</b><p class="small-note">View the output and download a CSV research report.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        st.markdown(
            '<div class="dashboard-panel"><div class="dashboard-kicker">SUPPORTED FORMATS</div>'
            '<h4>Audio compatibility</h4><p>WAV · MP3 · M4A · WEBM · OGG · FLAC · AAC · MP4</p>'
            '<p class="dashboard-sub">Automatic conversion is included; no manual WAV conversion is required.</p></div>',
            unsafe_allow_html=True,
        )
    with bottom_right:
        st.markdown(
            '<div class="dashboard-panel"><div class="dashboard-kicker">MODEL LABELS</div>'
            '<h4>Three research categories</h4><p>COVID-19 · healthy · symptomatic</p>'
            '<p class="dashboard-sub">These are labels learned from the dataset, not medical diagnoses.</p></div>',
            unsafe_allow_html=True,
        )

    if st.session_state["latest_result"]:
        st.success("A previous analysis is available. Open Prediction Results or Reports in the sidebar.")
    else:
        st.info("Start with **Patient Information**, then open **Cough Audio Analysis** to upload a recording.")

    st.warning(
        "CoughSense AI is an educational research prototype. It is not clinically validated "
        "and must not be used to diagnose, rule out, or treat any disease."
    )


# ============================================================
# PATIENT INFORMATION
# ============================================================
elif page.endswith("Patient Information"):
    st.markdown("### Participant information")
    st.caption("All fields are optional. These details are stored only in the current app session/report and are not model inputs.")

    current = st.session_state.get("participant_details", {})
    with st.form("participant_details_form"):
        st.markdown("#### Basic details")
        c1, c2, c3 = st.columns(3)
        with c1:
            participant_name = st.text_input(
                "Participant name",
                value=current.get("Participant name", ""),
                placeholder="Optional",
            )
            age = st.number_input(
                "Age (years)", min_value=0, max_value=120,
                value=int(current.get("Age (years)", 20)), step=1,
            )
            height = st.number_input(
                "Height (cm)", min_value=0.0, max_value=250.0,
                value=float(current.get("Height (cm)", 160.0)), step=1.0,
            )
        with c2:
            weight = st.number_input(
                "Weight (kg)", min_value=0.0, max_value=300.0,
                value=float(current.get("Weight (kg)", 55.0)), step=1.0,
            )
            temperature = st.number_input(
                "Body temperature (°C)", min_value=30.0, max_value=45.0,
                value=float(current.get("Body temperature (°C)", 36.5)), step=0.1,
            )
            blood_pressure = st.text_input(
                "Blood pressure",
                value=str(current.get("Blood pressure", "")) if current.get("Blood pressure") != "Not provided" else "",
                placeholder="e.g. 120/80 (optional)",
            )
        with c3:
            heart_rate = st.number_input(
                "Heart rate (BPM)", min_value=0, max_value=250,
                value=int(current.get("Heart rate (BPM)", 75)), step=1,
            )
            respiratory_rate = st.number_input(
                "Respiratory rate (breaths/min)", min_value=0, max_value=100,
                value=int(current.get("Respiratory rate (breaths/min)", 16)), step=1,
            )
            asthma_history = st.selectbox(
                "Asthma / bronchial history",
                ["Not reported", "Yes", "No"],
                index=["Not reported", "Yes", "No"].index(
                    current.get("Asthma / bronchial history", "Not reported")
                    if current.get("Asthma / bronchial history", "Not reported") in ["Not reported", "Yes", "No"]
                    else "Not reported"
                ),
            )

        symptoms = st.multiselect(
            "Reported symptoms",
            ["Cough", "Fever", "Breathlessness", "Wheezing", "Sore throat", "Chest discomfort", "Low appetite", "Nausea"],
            default=[
                item for item in str(current.get("Reported symptoms", "")).split(", ")
                if item in ["Cough", "Fever", "Breathlessness", "Wheezing", "Sore throat", "Chest discomfort", "Low appetite", "Nausea"]
            ],
        )

        st.markdown("#### Health context (optional — for cautious general guidance)")
        health_conditions = st.multiselect(
            "Select any relevant health conditions",
            [
                "Diabetes",
                "High blood pressure",
                "Kidney disease",
                "Heart disease",
                "High cholesterol",
                "Pregnancy",
                "Swallowing difficulty",
                "None / not reported",
            ],
            default=[
                item for item in str(current.get("Health conditions", "")).split(", ")
                if item in [
                    "Diabetes", "High blood pressure", "Kidney disease", "Heart disease",
                    "High cholesterol", "Pregnancy", "Swallowing difficulty", "None / not reported"
                ]
            ],
            help="This is optional. Select only conditions the participant has reported. The guide is educational, not a clinical diet prescription.",
        )

        st.markdown("#### Food preferences (for the general food guide only)")
        d1, d2 = st.columns(2)
        with d1:
            diet_preference = st.selectbox(
                "Diet preference",
                ["Not specified", "Vegetarian", "Non-vegetarian", "Vegan"],
                index=["Not specified", "Vegetarian", "Non-vegetarian", "Vegan"].index(
                    current.get("Diet preference", "Not specified")
                    if current.get("Diet preference", "Not specified") in ["Not specified", "Vegetarian", "Non-vegetarian", "Vegan"]
                    else "Not specified"
                ),
            )
            allergies = st.text_input(
                "Food allergies",
                value=current.get("Food allergies", ""),
                placeholder="e.g. peanut, milk (comma separated)",
            )
        with d2:
            foods_to_avoid = st.text_input(
                "Foods you prefer to avoid",
                value=current.get("Foods to avoid", ""),
                placeholder="e.g. spicy food, citrus (comma separated)",
            )
            st.caption("List ingredients/foods clearly. Always check food labels and cross-contact risks.")

        save_details = st.form_submit_button("Save participant information", use_container_width=True)

    if save_details:
        st.session_state["participant_details"] = {
            "Participant name": participant_name.strip() or "Not provided",
            "Age (years)": age,
            "Height (cm)": height,
            "Weight (kg)": weight,
            "BMI": bmi_value(height, weight) or "Not available",
            "Body temperature (°C)": temperature,
            "Blood pressure": blood_pressure.strip() or "Not provided",
            "Heart rate (BPM)": heart_rate,
            "Respiratory rate (breaths/min)": respiratory_rate,
            "Asthma / bronchial history": asthma_history,
            "Reported symptoms": ", ".join(symptoms) if symptoms else "Not reported",
            "Health conditions": ", ".join([x for x in health_conditions if x != "None / not reported"]) or "Not reported",
            "Diet preference": diet_preference,
            "Food allergies": allergies.strip(),
            "Foods to avoid": foods_to_avoid.strip(),
        }
        st.success("Participant information saved for this session.")

    if st.session_state["participant_details"]:
        st.markdown("#### Saved information")
        st.dataframe(
            pd.DataFrame(
                list(st.session_state["participant_details"].items()),
                columns=["Field", "Value"],
            ),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# COUGH AUDIO ANALYSIS
# ============================================================
elif page.endswith("Cough Audio Analysis"):
    st.markdown("### Upload and analyse cough audio")
    st.caption("Only the audio-derived 17 features are passed to the trained classifier. Participant details are not model inputs.")

    participant = st.session_state.get("participant_details", {})
    if participant:
        st.success("Participant information is saved for this session.")
    else:
        st.info("Participant information is optional. You can continue without entering it.")

    uploaded_audio = st.file_uploader(
        "Choose a cough-audio file",
        type=SUPPORTED_FORMATS,
        help="Supported: WAV, MP3, M4A, WEBM, OGG, FLAC, AAC and MP4.",
    )

    if uploaded_audio is not None:
        st.audio(uploaded_audio)
        st.caption(f"Selected file: {uploaded_audio.name} · {uploaded_audio.size / 1024:.1f} KB")

    analyze_clicked = st.button(
        "✨ Analyse cough audio",
        type="primary",
        use_container_width=True,
        disabled=uploaded_audio is None,
    )

    if analyze_clicked and uploaded_audio is not None:
        wav_path = None
        try:
            with st.spinner("Converting audio and running the research model..."):
                wav_path, duration, _ = convert_to_wav(uploaded_audio)
                audio_features = extract_audio_features(wav_path)
                input_frame = pd.DataFrame(
                    [[audio_features[name] for name in feature_names]],
                    columns=feature_names,
                )
                prediction = str(model.predict(input_frame)[0])
                probabilities = (
                    model.predict_proba(input_frame)[0]
                    if hasattr(model, "predict_proba")
                    else None
                )
                classes = list(model.classes_) if probabilities is not None else []

            st.session_state["latest_result"] = {
                "prediction": prediction,
                "probabilities": probabilities.tolist() if probabilities is not None else None,
                "classes": [str(item) for item in classes],
                "duration": duration,
                "filename": uploaded_audio.name,
                "analysis_time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "participant": st.session_state.get("participant_details", {}).copy(),
            }
            st.success("Audio analysis completed. Open **Prediction Results** to review the output.")

        except Exception as exc:
            st.error(
                "Audio processing failed. Please try a different recording and make sure "
                "the file contains playable audio."
            )
            with st.expander("Technical details"):
                st.exception(exc)
        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)

    st.markdown(
        '<div class="panel"><h4>Before you upload</h4>'
        '<p>Use a clear recording with audible cough sounds and minimal background noise. '
        'The model output is a research prediction, not a medical test.</p></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PREDICTION RESULTS
# ============================================================
elif page.endswith("Prediction Results"):
    st.markdown("### Prediction results")
    result = st.session_state.get("latest_result")

    if not result:
        st.info("No analysis is available yet. Open **Cough Audio Analysis** and upload a recording first.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Predicted dataset category</div>'
                f'<div class="metric-value">{result["prediction"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            highest = max(result["probabilities"]) * 100 if result["probabilities"] else None
            highest_text = f"{highest:.1f}%" if highest is not None else "Not available"
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Highest class probability</div>'
                f'<div class="metric-value">{highest_text}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Audio duration</div>'
                f'<div class="metric-value">{result["duration"]:.1f} sec</div></div>',
                unsafe_allow_html=True,
            )

        st.caption(f'File: {result["filename"]}  ·  Analysed: {result["analysis_time"]}')

        if result["probabilities"]:
            chart_frame = pd.DataFrame(
                {
                    "Category": result["classes"],
                    "Probability (%)": np.array(result["probabilities"]) * 100,
                }
            ).sort_values("Probability (%)", ascending=False)
            st.markdown("#### Class probability distribution")
            st.bar_chart(chart_frame.set_index("Category"))
            st.dataframe(
                chart_frame.round(2),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("This model does not provide class probabilities.")

        st.warning(
            "Research use only: this is a model prediction based on dataset labels. "
            "It is not a medical diagnosis and must not guide treatment decisions."
        )


# ============================================================
# NUTRITION & FOOD GUIDE
# ============================================================
elif page.endswith("Nutrition & Food Guide"):
    st.markdown("### Personalised nutrition & wellness guide")
    st.caption(
        "A visual guide to major food groups. Suggestions use participant-reported symptoms, "
        "health conditions, diet preference, allergies and foods to avoid — never the cough-model prediction."
    )

    participant = st.session_state.get("participant_details", {})
    symptoms_value = participant.get("Reported symptoms", "Not reported")
    symptoms = set() if symptoms_value == "Not reported" else set(symptoms_value.split(", "))
    conditions_value = participant.get("Health conditions", "Not reported")
    conditions = set() if conditions_value == "Not reported" else set(conditions_value.split(", "))
    preference = participant.get("Diet preference", "Not specified")
    allergies_text = participant.get("Food allergies", "")
    avoid_text = participant.get("Foods to avoid", "")

    allergy_terms = {x.strip().lower() for x in re.split(r"[,;\n]+", allergies_text) if x.strip()}
    avoid_terms = {x.strip().lower() for x in re.split(r"[,;\n]+", avoid_text) if x.strip()}
    symptoms_lower = {x.lower() for x in symptoms}
    conditions_lower = {x.lower() for x in conditions}

    if not participant:
        st.info("Add symptoms, health context, diet preference and allergies in Patient Information for more relevant guidance.")
    if allergies_text.strip():
        st.error(
            f"Reported food allergies: {allergies_text}. This app cannot verify ingredient safety "
            "or cross-contact. Always check labels and seek professional allergy advice."
        )
    if conditions:
        st.markdown("**Reported health context:** " + ", ".join(sorted(conditions)))
    if symptoms:
        st.markdown("**Reported symptoms:** " + ", ".join(sorted(symptoms)))

    # Context notes are deliberately cautious: they flag considerations,
    # rather than prescribe a therapeutic diet.
    clinical_notes = []
    if "Diabetes" in conditions:
        clinical_notes.append(("Diabetes", "Prefer whole fruit over juice and unsweetened drinks. Pair carbohydrate foods with suitable protein/fibre where possible. Portion sizes and meal timing must be individualised with the diabetes-care team."))
    if "High blood pressure" in conditions:
        clinical_notes.append(("High blood pressure", "When suitable, compare labels and choose lower-sodium options; limit very salty packaged foods. This guide does not replace blood-pressure treatment."))
    if "Heart disease" in conditions:
        clinical_notes.append(("Heart disease", "Vegetables, fruits, whole grains and unsaturated fats can fit a heart-healthy pattern. Fluid and sodium limits depend on diagnosis and medicines; follow the cardiology team's plan."))
    if "High cholesterol" in conditions:
        clinical_notes.append(("High cholesterol", "Oats, pulses, vegetables and fruit provide fibre and can fit a heart-healthy eating pattern. Keep saturated fat in mind and follow clinician advice."))
    if "Kidney disease" in conditions:
        clinical_notes.append(("Kidney disease", "Potassium, phosphorus, protein, sodium and fluid needs vary with kidney function and treatment. Do not follow generic food or fluid restrictions without a renal dietitian/clinician."))
    if "Pregnancy" in conditions:
        clinical_notes.append(("Pregnancy", "Pregnancy-specific food safety and nutrient needs apply. Follow antenatal clinician advice; avoid unsafe/unpasteurised foods and do not use herbs or supplements as treatment."))
    if "Swallowing difficulty" in conditions:
        clinical_notes.append(("Swallowing difficulty", "Do not assume thin liquids or soups are safe. A qualified clinician or swallowing specialist should assess safe food texture and drink thickness."))

    if clinical_notes:
        st.markdown("#### Health-context notes")
        for heading, note in clinical_notes:
            st.info(f"**{heading}:** {note}")

    if {"Breathlessness", "Chest discomfort"} & symptoms:
        st.error("Breathlessness or chest discomfort cannot be treated with food. Seek prompt medical assessment; severe, sudden or worsening symptoms need emergency care.")

    # A broad food-group gallery. Each tile includes examples and a reason.
    food_groups = [
        ("Whole grains & millets", "Oats, brown rice, whole-wheat chapati, ragi, jowar, bajra and millet dosa.", "Provide energy and fibre; whole-grain choices can make meals more filling.", "https://images.unsplash.com/photo-1574323347407-f5e1ad6d020b?auto=format&fit=crop&w=900&q=80"),
        ("Vegetables", "Carrot, beans, spinach, pumpkin, beetroot, tomato, gourds and seasonal vegetables.", "Add fibre, vitamins and minerals. Cook until soft if chewing or appetite is difficult.", "https://images.unsplash.com/photo-1540420773420-3366772f4999?auto=format&fit=crop&w=900&q=80"),
        ("Fresh fruits", "Guava, apple, papaya, banana, orange, watermelon and seasonal fruits.", "Provide fibre, fluids and micronutrients. Whole fruit is generally preferable to juice; choose what you tolerate.", "https://images.unsplash.com/photo-1490474418585-ba9bad8fd0ea?auto=format&fit=crop&w=900&q=80"),
        ("Pulses, beans & lentils", "Toor dal, moong dal, masoor dal, chickpeas, rajma, peas and other pulses.", "Provide plant protein and fibre. Potassium and portion needs may differ in kidney disease.", "https://images.unsplash.com/photo-1515543904379-3d757afe72e4?auto=format&fit=crop&w=900&q=80"),
        ("Protein foods", "Eggs, fish, chicken, tofu, soy foods, paneer and pulses, depending on preference.", "Protein supports normal body maintenance. Individual protein needs may be restricted in some kidney conditions.", "https://images.unsplash.com/photo-1547592180-85f173990554?auto=format&fit=crop&w=900&q=80"),
        ("Milk, curd & alternatives", "Milk, plain curd, yoghurt, fortified soy drink or suitable fortified alternatives.", "Can provide protein and calcium. Choose unsweetened options where suitable; kidney-related restrictions may apply.", "https://images.unsplash.com/photo-1563636619-e9143da7973b?auto=format&fit=crop&w=900&q=80"),
        ("Nuts & seeds", "Almonds, walnuts, flaxseed, chia, sesame and pumpkin seeds, only if safe.", "Provide unsaturated fats, fibre and some protein. Avoid completely if a relevant allergy is reported.", "https://images.unsplash.com/photo-1508061253366-f7da158b6d46?auto=format&fit=crop&w=900&q=80"),
        ("Healthy oils & fats", "Small amounts of groundnut, sesame, mustard or olive oil; avocado where available.", "Unsaturated fats can replace some saturated fats in a heart-healthier eating pattern.", "https://images.unsplash.com/photo-1474979266404-7eaacbcd87c5?auto=format&fit=crop&w=900&q=80"),
        ("Soups & soft meals", "Vegetable soup, dal soup, soft khichdi, kanji, idli and porridge.", "Soft textures may be easier when appetite is low or the throat is sore, if swallowing is safe.", "https://images.unsplash.com/photo-1547592180-85f173990554?auto=format&fit=crop&w=900&q=80"),
        ("Hydration", "Water and usual safe fluids. Use oral rehydration solution only when appropriate and as advised.", "Fluids replace everyday losses. Fluid limits may apply in some heart or kidney conditions.", "https://images.unsplash.com/photo-1548839140-29a749e1cf4d?auto=format&fit=crop&w=900&q=80"),
        ("Fermented foods", "Idli, dosa batter foods, plain curd and other safely prepared fermented foods.", "Add meal variety; choose hygienically prepared options and avoid personal triggers.", "https://images.unsplash.com/photo-1589302168068-964664d93dc0?auto=format&fit=crop&w=900&q=80"),
        ("Herbs & spices", "Ginger, coriander, cumin, turmeric, curry leaves and mild seasoning in normal cooking amounts.", "Add flavour. Warm ginger drinks may feel soothing for some people, but herbs do not cure respiratory disease.", "https://images.unsplash.com/photo-1532336414038-cf19250c5757?auto=format&fit=crop&w=900&q=80"),
    ]

    st.markdown("#### All major nutrition food groups")
    st.caption("This gallery covers broad food groups, not every possible food item. Each card explains what it contains and why it may be useful.")
    visible_groups = []
    for group, examples, reason, image_url in food_groups:
        # Simple exclusion filter only; not an allergy safety checker.
        search_text = f"{group} {examples}".lower()
        if any(term in search_text for term in allergy_terms if len(term) >= 3):
            continue
        if any(term in search_text for term in avoid_terms if len(term) >= 3):
            continue
        if preference == "Vegan":
            if group == "Milk, curd & alternatives":
                examples = "Fortified unsweetened soy drink, calcium-set tofu and other suitable fortified plant alternatives."
                reason = "May contribute calcium and other nutrients when fortified. Check labels and suitability."
            if group == "Protein foods":
                examples = "Tofu, soy foods, dal, chickpeas, beans and other pulses."
            if group == "Fermented foods":
                examples = "Idli/dosa batter foods and other safely prepared plant-based fermented foods; choose dairy-free options."
        elif preference == "Vegetarian":
            if group == "Protein foods":
                examples = "Tofu, soy foods, dal, chickpeas, beans, paneer and other vegetarian protein choices."
        visible_groups.append((group, examples, reason, image_url))

    for idx in range(0, len(visible_groups), 2):
        cols = st.columns(2)
        for col, item in zip(cols, visible_groups[idx:idx + 2]):
            group, examples, reason, image_url = item
            with col:
                st.image(image_url, use_container_width=True)
                st.markdown(
                    f'<div class="food-card"><h4>{group}</h4>'
                    f'<p><b>Food examples:</b> {examples}</p>'
                    f'<p><b>Why eat it:</b> {reason}</p></div>',
                    unsafe_allow_html=True,
                )

    if allergy_terms or avoid_terms:
        st.caption("Cards matching the typed allergy/avoid words may be hidden. This basic text filter can miss ingredients, synonyms and cross-contact; it is not a reliable allergy checker.")

    st.markdown("#### Why these foods may help with the reported symptoms")
    reasons = []
    if "Sore throat" in symptoms:
        reasons.append("Sore throat: soft foods such as porridge, idli or soft khichdi may be easier to eat if swallowing is otherwise safe.")
    if "Low appetite" in symptoms:
        reasons.append("Low appetite: smaller, more frequent meals with a suitable protein source may be easier than large meals.")
    if "Fever" in symptoms:
        reasons.append("Fever: maintain fluids as advised and choose easy-to-tolerate meals; seek medical advice for persistent or concerning fever.")
    if "Cough" in symptoms:
        reasons.append("Cough: warm, not very hot, drinks may feel soothing, but food does not treat the cause of a cough.")
    if "Nausea" in symptoms:
        reasons.append("Nausea: small portions and plain foods may suit some people; avoid personal triggers and seek advice if unable to keep fluids down.")
    if not reasons:
        reasons.append("No specific symptoms were selected, so the gallery shows general balanced-eating food groups rather than symptom-specific treatment.")
    for reason in reasons:
        st.markdown(f"- {reason}")

    st.markdown("#### Example balanced meal")
    st.markdown(
        '<div class="panel"><h4>Build a varied plate</h4>'
        '<p>Combine a suitable staple (rice, chapati or millet), vegetables and a protein food '
        '(dal, beans, tofu, egg, fish or chicken depending on preference). Add fruit or a suitable '
        'dairy/fortified alternative when appropriate.</p>'
        '<p class="small-note">This is a flexible example, not a prescribed portion plan. Medical conditions can change what is suitable.</p></div>',
        unsafe_allow_html=True,
    )

    st.warning(
        "Educational information only — not a personalised medical diet prescription. "
        "This app cannot calculate safe portions, nutrient targets, drug-food interactions or allergy cross-contact. "
        "People with diabetes, kidney disease, heart disease, pregnancy, swallowing problems, significant allergies "
        "or multiple conditions should get an individual plan from a qualified clinician or registered dietitian. "
        "No food cures COVID-19, cough or respiratory infection."
    )


# ============================================================
elif page.endswith("Reports"):
    st.markdown("### Analysis reports")
    result = st.session_state.get("latest_result")

    if not result:
        st.info("No report is available yet. Complete an audio analysis first.")
    else:
        report = {
            **result.get("participant", {}),
            "Audio file": result["filename"],
            "Audio duration (seconds)": round(result["duration"], 2),
            "Predicted dataset category": result["prediction"],
            "Analysis date": result["analysis_time"],
        }
        if result.get("probabilities"):
            for category, probability in zip(result["classes"], result["probabilities"]):
                report[f"Probability - {category} (%)"] = round(probability * 100, 2)

        report_frame = pd.DataFrame([report])
        st.dataframe(report_frame, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download analysis report (CSV)",
            data=report_frame.to_csv(index=False).encode("utf-8"),
            file_name="coughsense_analysis_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("The CSV contains participant details entered in this session and the audio model output.")
        st.warning("Keep exported reports private. They may contain personal or health-related information.")


# ============================================================
# ABOUT & DISCLAIMER
# ============================================================
else:
    st.markdown("### About CoughSense AI")
    st.markdown(
        """
        <div class="panel">
          <h3>Project overview</h3>
          <p>CoughSense AI is an educational machine-learning research prototype that extracts
          acoustic features from cough recordings and applies a supplied Random Forest classifier.</p>
          <p><b>Dataset:</b> COUGHVID V3 (as used in the supplied training workflow)</p>
          <p><b>Audio processing:</b> FFmpeg conversion to 16 kHz mono WAV</p>
          <p><b>Audio features:</b> 13 MFCC coefficients, global MFCC mean and standard deviation,
          RMS mean, and zero-crossing-rate mean.</p>
          <p><b>Model:</b> Supplied Random Forest classifier</p>
          <p><b>Output labels:</b> COVID-19, healthy, symptomatic</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Privacy and data handling")
    st.write(
        "This app processes the uploaded recording during the current analysis session. "
        "Participant details are kept in Streamlit session state and can be included in a downloaded CSV report. "
        "Do not upload recordings or personal information unless you have permission to use them."
    )

    st.markdown("#### Important medical disclaimer")
    st.warning(
        "This application is not clinically validated and is not a medical device. "
        "Predictions do not diagnose, rule in, or rule out COVID-19 or any other condition. "
        "Do not use the output to start, stop, or change treatment. Consult a qualified healthcare "
        "professional for health concerns. Seek urgent care for severe or sudden breathing difficulty "
        "or chest pain."
    )

    st.caption(
        "Participant information, vital signs, food preferences, and reported symptoms are not inputs "
        "to the audio classifier. Nutrition suggestions are general wellness information and are not "
        "generated from the model prediction."
    )
