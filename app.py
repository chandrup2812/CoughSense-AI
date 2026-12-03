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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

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
        font-family: 'DM Sans', 'Segoe UI', sans-serif;
        letter-spacing: .08px;
    }

    .stApp {
        color: var(--text);
        background: #061522;
        background-attachment: fixed;
        position: relative;
    }
    /* The animated DNA GIF is layered behind every page. */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background:
            linear-gradient(110deg, rgba(2, 11, 20, .88), rgba(4, 20, 32, .74) 52%, rgba(2, 11, 20, .86)),
            var(--coughsense-dna-background);
        background-size: cover, cover;
        background-position: center, center;
        background-attachment: fixed;
        opacity: 1;
    }
    .stApp > header, .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stHeader"] {
        background: transparent !important;
    }
    .stApp [data-testid="stAppViewContainer"] {
        position: relative;
        z-index: 1;
    }


    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(3, 13, 24, .94), rgba(3, 10, 20, .90)) !important;
        border-right: 1px solid rgba(55, 205, 190, .16) !important;
        box-shadow: 12px 0 36px rgba(0,0,0,.25);
        min-width: 205px !important;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.0rem !important;
    }
    section[data-testid="stSidebar"] * { color: #E8F2F7; }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 7px !important;
        padding: 8px 3px 12px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        position: relative !important;
        display: flex !important;
        align-items: center !important;
        min-height: 39px !important;
        padding: 8px 34px 8px 12px !important;
        margin: 0 !important;
        border-radius: 12px !important;
        border: 1px solid rgba(147, 171, 188, .15) !important;
        background: rgba(17, 27, 39, .82) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
        transition: all .2s ease !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(22, 49, 57, .96) !important;
        border-color: rgba(31, 219, 187, .5) !important;
        transform: translateX(2px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(100deg, #08A98F 0%, #13C9A8 58%, #21D9B8 100%) !important;
        border-color: rgba(109, 255, 225, .9) !important;
        box-shadow: 0 0 18px rgba(13, 218, 177, .28), inset 0 1px 0 rgba(255,255,255,.26) !important;
        transform: translateX(1px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before {
        content: "";
        position: absolute;
        left: -15px;
        top: 5px;
        bottom: 5px;
        width: 3px;
        border-radius: 4px;
        background: #20E5C0;
        box-shadow: 0 0 12px #20E5C0;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label::after {
        content: "→";
        position: absolute;
        right: 12px;
        top: 50%;
        transform: translateY(-50%);
        color: #C3D1DB;
        font-size: 15px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::after {
        color: #042A2B;
        font-weight: 800;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) * {
        color: #042A2B !important;
        font-weight: 800 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 19px !important;
        font-weight: 800 !important;
        letter-spacing: -.55px !important;
        margin: 0 0 2px 0 !important;
        color: #F4FAFC !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #8FA5B3 !important;
        font-size: 10px !important;
        letter-spacing: .65px !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(127, 159, 176, .13) !important;
        margin: 10px 0 !important;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }
    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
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
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 24px;
        font-weight: 800;
        margin-top: 8px;
        overflow-wrap: anywhere;
    }
    .small-note { color: #A9C0CD; font-size: 13px; }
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


    /* Premium navigation and interaction styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(5, 21, 34, .98), rgba(3, 13, 24, .98));
        border-right: 1px solid rgba(75, 190, 190, .28);
        box-shadow: 14px 0 40px rgba(0, 0, 0, .28);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 10px !important;
        padding: 10px 2px 14px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        position: relative !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        background: rgba(10, 35, 51, .72) !important;
        border: 1px solid rgba(135, 184, 198, .34) !important;
        border-radius: 14px !important;
        padding: 12px 38px 12px 15px !important;
        min-height: 48px !important;
        transition: all .22s ease !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label::after {
        content: "↗";
        position: absolute;
        right: 14px;
        top: 50%;
        transform: translateY(-50%);
        color: #8DB9C7;
        font-size: 17px;
        transition: .2s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        transform: translateX(3px);
        border-color: #35D8C2 !important;
        background: rgba(18, 69, 82, .92) !important;
        box-shadow: 0 7px 22px rgba(0,0,0,.22), 0 0 0 1px rgba(53,216,194,.10);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(105deg, #08A98F, #31D7BD) !important;
        border-color: #8AFFF0 !important;
        box-shadow: 0 8px 24px rgba(13,185,165,.25);
        transform: translateX(2px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::after {
        content: "→";
        color: #03252A;
        font-size: 20px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #03252A !important;
        font-weight: 800 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    /* Distinct, polished primary and secondary buttons */
    div.stButton > button, div.stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border: 1px solid rgba(124, 255, 232, .55) !important;
        border-radius: 13px !important;
        background: linear-gradient(110deg, #079B83 0%, #12C7A7 55%, #43E2C5 100%) !important;
        color: #03252A !important;
        font-weight: 700 !important;
        letter-spacing: .25px;
        min-height: 49px !important;
        padding: 0 24px !important;
        background-size: 180% 100% !important;
        box-shadow: 0 9px 24px rgba(139, 92, 246, .24), inset 0 1px 0 rgba(255,255,255,.28);
        text-transform: none !important;
        transition: transform .2s ease, box-shadow .2s ease, filter .2s ease !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-3px) scale(1.01) !important;
        background-position: 100% 0 !important;
        filter: brightness(1.10) saturate(1.08);
        box-shadow: 0 12px 28px rgba(18, 215, 180, .30) !important;
        border-color: #A2FFEA !important;
    }
    div.stButton > button:focus, div.stDownloadButton > button:focus {
        outline: 2px solid #72F5D7 !important;
        outline-offset: 3px !important;
    }
    div.stButton > button:disabled {
        opacity: .48 !important;
        transform: none !important;
        box-shadow: none !important;
    }

    /* Glass-style content panels and food photography */
    .hero, .panel, .metric-card, .food-card, .dashboard-panel {
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }
    .food-card {
        background: linear-gradient(145deg, rgba(13, 42, 58, .96), rgba(7, 25, 39, .96));
        border: 1px solid rgba(73, 154, 169, .38);
        border-radius: 17px;
        box-shadow: 0 10px 26px rgba(0,0,0,.18);
        transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
    }
    .food-card:hover {
        transform: translateY(-3px);
        border-color: rgba(63, 221, 198, .72);
        box-shadow: 0 15px 30px rgba(0,0,0,.25);
    }
    [data-testid="stImage"] img {
        border-radius: 16px !important;
        border: 1px solid rgba(91, 176, 187, .28);
        box-shadow: 0 10px 24px rgba(0,0,0,.22);
        object-fit: cover;
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(69, 210, 194, .65) !important;
        border-radius: 16px !important;
        background: rgba(8, 32, 47, .82) !important;
    }


    /* Refined type scale and button hierarchy */
    h1 { letter-spacing: -1.1px !important; font-weight: 800 !important; }
    h2, h3, h4 { letter-spacing: -.35px !important; font-weight: 700 !important; }
    .stButton button p, .stDownloadButton button p { font-weight: 700 !important; }
    div.stButton > button:active, div.stDownloadButton > button:active {
        transform: translateY(0) scale(.985) !important;
    }
    div[data-testid="stExpander"] {
        border: 1px solid rgba(167, 139, 250, .30) !important;
        border-radius: 14px !important;
        background: rgba(27, 18, 48, .82) !important;
    }
    .food-card h4 { color: #D8B4FE !important; margin-bottom: 10px !important; }
    .food-card p { line-height: 1.58 !important; }

    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem 1rem; }
        .hero { padding: 21px 18px; }
        .hero h1 { font-size: 29px; }
        .panel { padding: 16px; }
        .metric-value { font-size: 20px; }
    }

    /* =========================================================
       OBSIDIAN EMBER — distinctive CoughSense AI visual theme
       ========================================================= */
    :root {
        --navy: #090D16;
        --panel: #171923;
        --panel-soft: #22232D;
        --teal: #FF8A4C;
        --blue: #E7A35B;
        --text: #FFF4EA;
        --muted: #C5B4A8;
        --border: #514039;
        --ember: #FF8A4C;
        --copper: #D96B3B;
        --gold: #FFC078;
    }

    .stApp {
        color: #FFF4EA !important;
        background: #090D16 !important;
    }
    .stApp::before {
        background:
            linear-gradient(110deg, rgba(5, 8, 15, .78), rgba(17, 12, 18, .54) 52%, rgba(5, 8, 15, .78)),
            var(--coughsense-dna-background) !important;
        background-size: cover, cover !important;
        background-position: center, center !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 13, 22, .97), rgba(15, 14, 20, .94)) !important;
        border-right: 1px solid rgba(255, 138, 76, .23) !important;
        box-shadow: 14px 0 42px rgba(0,0,0,.34) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label,
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: linear-gradient(110deg, rgba(26, 29, 39, .94), rgba(25, 23, 29, .92)) !important;
        border: 1px solid rgba(205, 157, 126, .18) !important;
        color: #F8EDE5 !important;
        border-radius: 13px !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: linear-gradient(105deg, rgba(92, 48, 34, .92), rgba(48, 35, 35, .96)) !important;
        border-color: rgba(255, 154, 92, .65) !important;
        box-shadow: 0 7px 22px rgba(0,0,0,.25), 0 0 18px rgba(255,138,76,.09) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(105deg, #B94F2C 0%, #F0783F 54%, #FFAA67 100%) !important;
        border-color: #FFD0A5 !important;
        box-shadow: 0 8px 25px rgba(226, 102, 52, .27), inset 0 1px 0 rgba(255,255,255,.25) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::before {
        background: #FFC078 !important;
        box-shadow: 0 0 13px #FF8A4C !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::after {
        color: #26130D !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #26130D !important;
        font-weight: 800 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        color: #FFF4EA !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #BDA99B !important;
    }

    h1, h2, h3, h4 {
        color: #FFF1E6 !important;
    }
    p, label, span {
        color: #E5D6CC;
    }
    .hero {
        background: linear-gradient(120deg, rgba(73, 37, 30, .94), rgba(28, 25, 34, .96)) !important;
        border: 1px solid rgba(255, 154, 92, .36) !important;
        box-shadow: 0 18px 48px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.035) !important;
    }
    .eyebrow {
        color: #FFB47C !important;
    }
    .hero p, .small-note {
        color: #D2C0B4 !important;
    }
    .panel, [data-testid="stForm"] {
        background: rgba(22, 24, 33, .94) !important;
        border: 1px solid rgba(191, 135, 104, .27) !important;
        box-shadow: 0 12px 32px rgba(0,0,0,.18) !important;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(48, 34, 34, .97), rgba(25, 26, 35, .98)) !important;
        border: 1px solid rgba(255, 154, 92, .29) !important;
    }
    .metric-label {
        color: #D6A98D !important;
    }
    .metric-value {
        color: #FFF4EA !important;
    }
    .food-card {
        background: linear-gradient(145deg, rgba(34, 29, 34, .97), rgba(21, 24, 33, .97)) !important;
        border: 1px solid rgba(205, 139, 102, .27) !important;
        box-shadow: 0 8px 24px rgba(0,0,0,.16) !important;
    }
    .food-card:hover {
        border-color: rgba(255, 154, 92, .72) !important;
        box-shadow: 0 15px 32px rgba(0,0,0,.28), 0 0 18px rgba(255,138,76,.08) !important;
    }
    .food-card h4 {
        color: #FFB47C !important;
    }
    [data-testid="stImage"] img {
        border: 1px solid rgba(255, 154, 92, .28) !important;
    }

    div.stButton > button, div.stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(110deg, #B94F2C 0%, #E8753D 52%, #FFAA67 100%) !important;
        color: #24120D !important;
        border: 1px solid rgba(255, 207, 165, .58) !important;
        border-radius: 12px !important;
        box-shadow: 0 9px 24px rgba(213, 93, 49, .22), inset 0 1px 0 rgba(255,255,255,.22) !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(110deg, #D76537, #FFB477) !important;
        color: #21110D !important;
        box-shadow: 0 12px 28px rgba(238, 111, 58, .30) !important;
        filter: brightness(1.06);
    }

    [data-testid="stFileUploader"] {
        background: rgba(23, 24, 33, .90) !important;
        border: 1px dashed rgba(255, 154, 92, .58) !important;
    }
    [data-testid="stExpander"] {
        background: rgba(25, 24, 32, .88) !important;
        border: 1px solid rgba(255, 154, 92, .25) !important;
    }
    input, textarea, [data-baseweb="select"] > div {
        background-color: rgba(17, 20, 29, .96) !important;
        border-color: rgba(195, 145, 117, .34) !important;
        color: #FFF4EA !important;
    }
    input:focus, textarea:focus {
        border-color: #FF9A5C !important;
        box-shadow: 0 0 0 1px rgba(255,154,92,.35) !important;
    }
    a {
        color: #FFB47C !important;
    }
    .stAlert {
        border: 1px solid rgba(255, 154, 92, .24) !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)



# Animated DNA background: read the GIF from the project folder and embed it.
# Keep coughsense_dna_motion.gif in the same GitHub folder as app.py.
DNA_GIF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coughsense_dna_motion.gif")
if os.path.exists(DNA_GIF_PATH):
    with open(DNA_GIF_PATH, "rb") as gif_file:
        dna_gif_base64 = base64.b64encode(gif_file.read()).decode("ascii")
    st.markdown(
        f"""
        <style>
        :root {{
            --coughsense-dna-background: url("data:image/gif;base64,{dna_gif_base64}");
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<style>:root { --coughsense-dna-background: linear-gradient(135deg,#061522,#09283A); }</style>',
        unsafe_allow_html=True,
    )
    st.warning("Animated background asset not found. Add coughsense_dna_motion.gif beside app.py in GitHub.")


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
        <div style="display:flex;align-items:center;gap:10px;padding:3px 2px 12px 2px;">
          <div style="font-size:30px;line-height:1;">🫁</div>
          <div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:18px;font-weight:800;letter-spacing:-.6px;color:#F4FAFC;">CoughSense <span style="color:#FF9A5C;">AI</span></div>
            <div style="font-size:9px;letter-spacing:.35px;color:#91A6B4;">Respiratory Audio Research</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("NAVIGATION", PAGES, label_visibility="collapsed")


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
    st.markdown("### Welcome to your audio analysis workspace")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Model type</div>'
            '<div class="metric-value">Random Forest</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Audio features</div>'
            '<div class="metric-value">17 features</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Output groups</div>'
            '<div class="metric-value">3 categories</div></div>',
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            """
            <div class="panel">
              <h3>How CoughSense AI works</h3>
              <p>01 · Enter optional participant information</p>
              <p>02 · Upload a cough-audio recording</p>
              <p>03 · Audio is converted to 16 kHz mono WAV</p>
              <p>04 · The original 17-feature pipeline prepares model input</p>
              <p>05 · Review the predicted dataset category and class probabilities</p>
              <p>06 · Export a CSV report or view general nutrition guidance</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="panel">
              <h3>Supported audio formats</h3>
              <p>WAV · MP3 · M4A · WEBM</p>
              <p>OGG · FLAC · AAC · MP4</p>
              <p style="color:#65E2CF">Automatic audio conversion included.</p>
              <hr>
              <h3>Research scope</h3>
              <p>Dataset categories: COVID-19, healthy, symptomatic.</p>
              <p class="small-note">These are learned dataset labels, not clinical diagnoses.</p>
            </div>
            """,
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

    # Context-aware food ideas: general education only, not a prescribed diet.
    st.markdown("#### Recommendations based on the saved health context")
    st.caption("These are cautious food ideas based on the participant's selected details. They do not diagnose, treat, or replace advice from a doctor or dietitian.")

    tailored_ideas = []
    if "Diabetes" in conditions:
        tailored_ideas.append(("Diabetes-friendly pattern", "Choose whole fruit rather than juice, unsweetened drinks, and fibre-rich options such as vegetables, pulses and whole grains. Individual carbohydrate portions and meal timing should follow the diabetes-care plan."))
    if "High blood pressure" in conditions:
        tailored_ideas.append(("Lower-sodium choices", "Try home-cooked meals, unsalted or lightly salted foods, fresh vegetables and herbs/spices for flavour. Follow the clinician's sodium advice."))
    if "Heart disease" in conditions:
        tailored_ideas.append(("Heart-healthier choices", "When suitable, include vegetables, fruit, pulses, whole grains and unsaturated-fat sources. Do not change fluid or salt limits without the cardiology team's advice."))
    if "High cholesterol" in conditions:
        tailored_ideas.append(("Fibre-rich choices", "Oats, beans, lentils, vegetables and whole fruit can contribute soluble and other dietary fibre. Keep saturated fat in mind and follow the clinician's plan."))
    if "Kidney disease" in conditions:
        tailored_ideas.append(("Kidney-care caution", "There is no safe generic kidney food list: potassium, phosphorus, protein, sodium and fluid needs depend on kidney function and treatment. Use only the renal team's food list; do not apply general food recommendations as restrictions."))
    if "Pregnancy" in conditions:
        tailored_ideas.append(("Pregnancy food-safety focus", "Choose hygienically prepared, well-cooked foods and pasteurised dairy where applicable. Follow antenatal guidance for food safety and nutrient needs; avoid using herbs or supplements as treatment."))
    if "Swallowing difficulty" in conditions:
        tailored_ideas.append(("Swallowing-safety first", "Do not assume soups, water or thin liquids are safe. Food texture and drink thickness must be set by a qualified swallowing professional."))
    if "Sore throat" in symptoms:
        tailored_ideas.append(("Sore-throat comfort", "If swallowing is safe, try soft options such as idli, porridge, soft khichdi or warm (not hot) drinks according to personal tolerance."))
    if "Low appetite" in symptoms:
        tailored_ideas.append(("Low-appetite meal ideas", "Smaller, more frequent meals may be easier. Consider a suitable protein food with a familiar staple, based on allergies and health restrictions."))
    if "Nausea" in symptoms:
        tailored_ideas.append(("When feeling nauseated", "Small portions and plain, familiar foods may suit some people. Avoid personal triggers and seek medical advice if fluids cannot be kept down."))
    if "Fever" in symptoms:
        tailored_ideas.append(("During fever", "Choose easy-to-tolerate meals and maintain fluids only within any clinician-set fluid limit. Seek medical advice for persistent or concerning fever."))
    if not tailored_ideas:
        tailored_ideas.append(("Balanced everyday choices", "Build meals from a suitable staple, vegetables and a protein food, with fruit and dairy or a fortified alternative if appropriate."))

    for title, detail in tailored_ideas:
        st.markdown(
            f'<div class="food-card"><h4>{title}</h4><p>{detail}</p></div>',
            unsafe_allow_html=True,
        )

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
        ("Vitamin-C-rich choices", "Amla, guava, sweet lime, orange, capsicum and seasonal berries.", "These foods provide vitamin C as part of a varied diet. They are foods, not a treatment or a guarantee against infection.", "https://images.unsplash.com/photo-1547514701-42782101795e?auto=format&fit=crop&w=900&q=80"),
        ("Iron-containing foods", "Lentils, beans, chickpeas, spinach, sesame and lean meat where suitable.", "Provide dietary iron. Pair plant sources with vitamin-C-containing foods when suitable; diagnosed anaemia needs clinical advice.", "https://images.unsplash.com/photo-1512621776951-a57141f2eefd?auto=format&fit=crop&w=900&q=80"),
        ("Omega-3 food sources", "Fatty fish, walnuts, chia seeds and ground flaxseed, if suitable and allergy-safe.", "Provide omega-3 fats that can be part of a balanced eating pattern. Supplements are not automatically needed.", "https://images.unsplash.com/photo-1519708227418-c8fd9a32b7a2?auto=format&fit=crop&w=900&q=80"),
        ("Healthy snack options", "Roasted chana, fruit, unsalted makhana, plain yoghurt or suitable nuts.", "Convenient snack ideas; choose portions and ingredients that fit the person's health needs and allergies.", "https://images.unsplash.com/photo-1505576399274-565b52d4ac71?auto=format&fit=crop&w=900&q=80"),
        ("Breakfast ideas", "Idli with sambar, oats, vegetable upma, dosa with dal-based sides or eggs if preferred.", "A practical way to combine staple foods with protein and vegetables. Adapt texture and ingredients to tolerance.", "https://images.unsplash.com/photo-1533089860892-a7c6f0a88666?auto=format&fit=crop&w=900&q=80"),
        ("Calcium-containing foods", "Milk, curd, fortified plant drinks, calcium-set tofu and selected greens.", "Can contribute calcium. Kidney conditions and some medicines may change what is appropriate; seek individual advice.", "https://images.unsplash.com/photo-1488477181946-6428a0291777?auto=format&fit=crop&w=900&q=80"),
        ("Low-salt flavour boosters", "Lemon, coriander, curry leaves, garlic, pepper and spices in normal cooking amounts.", "Can add flavour while helping reduce reliance on added salt for people advised to limit sodium.", "https://images.unsplash.com/photo-1509358271058-acd22cc93898?auto=format&fit=crop&w=900&q=80"),
        ("Easy-to-eat meal ideas", "Soft pongal, vegetable khichdi, idli, oats porridge and mashed vegetables, if swallowing is safe.", "May be easier when appetite is low or the throat is uncomfortable. Swallowing difficulty needs professional texture guidance.", "https://images.unsplash.com/photo-1547592180-85f173990554?auto=format&fit=crop&w=900&q=80"),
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
