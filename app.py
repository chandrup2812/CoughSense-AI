import os
import tempfile
import subprocess
from datetime import datetime

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import imageio_ffmpeg

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="CoughSense AI | Audio Research",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: radial-gradient(circle at 85% 0%, #173b50 0%, #0b1725 38%, #08121e 100%); color: #e8f1f7; }
section[data-testid="stSidebar"] { background: #0b1d2b; border-right: 1px solid #1c3b4c; }
section[data-testid="stSidebar"] * { color: #d9e8ef !important; }
/* Sidebar navigation: rounded button-style tabs */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 9px !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #102b3c !important;
    border: 1px solid #25495b !important;
    border-radius: 12px !important;
    padding: 11px 13px !important;
    min-height: 44px !important;
    transition: all .18s ease-in-out;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #173d50 !important;
    border-color: #3a8b91 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #1ab9ad, #62dfc9) !important;
    border-color: #62dfc9 !important;
    box-shadow: 0 5px 16px rgba(26,185,173,.18);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #06232c !important;
    font-weight: 800 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
    color: #06232c !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
h1,h2,h3 { font-family: 'Manrope', sans-serif !important; color: #f3f8fb !important; }
p, label, span { color: #c6d7e1; }
.hero {
 background: linear-gradient(120deg, rgba(17,66,83,.96), rgba(15,39,58,.94));
 border: 1px solid #286074; border-radius: 22px; padding: 28px 30px; margin-bottom: 22px;
 box-shadow: 0 16px 45px rgba(0,0,0,.18);
}
.eyebrow { color:#5fe0ce; font-weight:700; letter-spacing:2px; font-size:11px; }
.hero h1 { margin:8px 0 6px 0; font-size:38px; }
.hero p { margin:0; color:#c4dbe5; font-size:15px; }
.panel {
 background: rgba(15,35,50,.88); border:1px solid #234456; border-radius:18px;
 padding:20px 22px; margin: 8px 0 18px 0;
}
.metric-card {
 background:linear-gradient(145deg,#123246,#102637); border:1px solid #285268;
 border-radius:16px; padding:18px; min-height:112px;
}
.metric-label { color:#91b4c4; font-size:12px; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#f1fbff; font-family:'Manrope'; font-size:25px; font-weight:800; margin-top:8px; }
div.stButton > button, div.stDownloadButton > button {
 background:linear-gradient(90deg,#17b9ad,#35d0b8); color:#06202a; border:0;
 border-radius:11px; font-weight:800; min-height:46px; padding:0 22px;
}
div.stButton > button:hover, div.stDownloadButton > button:hover { background:#69e5d2; color:#06202a; }
[data-testid="stForm"] { background:#102638; border:1px solid #24475a; border-radius:16px; padding:20px; }
[data-testid="stFileUploader"] { background:#102638; border:1px dashed #3c8793; border-radius:15px; padding:12px; }
.stAlert { border-radius:12px; }
small { color:#94afbd !important; }
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL LOADING --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cough_status_model_final.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "cough_feature_names.pkl")

@st.cache_resource
def load_model_assets():
    model = joblib.load(MODEL_PATH)
    feature_names = list(joblib.load(FEATURE_PATH))
    return model, feature_names

try:
    model, feature_names = load_model_assets()
except Exception as exc:
    st.error("Could not load the trained model files.")
    st.write("Keep cough_status_model_final.pkl and cough_feature_names.pkl in the same folder as app.py.")
    st.exception(exc)
    st.stop()

EXPECTED_FEATURES = [
    "mfcc_mean", "mfcc_std", "rms_mean", "zcr_mean",
    *[f"mfcc_{i}" for i in range(1, 14)]
]
if len(feature_names) != 17 or set(feature_names) != set(EXPECTED_FEATURES):
    st.error("The uploaded feature-name file does not match the expected 17-feature training setup.")
    st.stop()

# -------------------- AUDIO CONVERSION --------------------
SUPPORTED_FORMATS = ["wav", "mp3", "m4a", "webm", "ogg", "flac", "aac", "mp4"]

def convert_to_wav(uploaded_file):
    """Decode the uploaded format with FFmpeg and produce 16 kHz mono PCM WAV."""
    raw_suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".audio"
    source_path = None
    wav_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=raw_suffix) as src:
            src.write(uploaded_file.getvalue())
            source_path = src.name
        wav_handle = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        wav_path = wav_handle.name
        wav_handle.close()

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", source_path, "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", wav_path
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1200:]
            raise ValueError(detail or "FFmpeg could not decode this audio file.")

        audio, sr = librosa.load(wav_path, sr=16000, mono=True)
        if audio.size == 0:
            raise ValueError("The uploaded audio contains no readable sound.")
        return wav_path, float(len(audio) / sr), sr
    except Exception:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
        raise
    finally:
        if source_path and os.path.exists(source_path):
            os.remove(source_path)

# -------------------- FEATURE EXTRACTION --------------------
def extract_audio_features(audio_path):
    # Exactly mirrors the training notebook: librosa.load(sr=16000, mono=True),
    # 13 MFCCs, global MFCC mean/std, RMS mean, ZCR mean and 13 MFCC means.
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
    for i in range(13):
        values[f"mfcc_{i+1}"] = float(np.mean(mfcc[i]))
    return values

def bmi_value(height_cm, weight_kg):
    if height_cm and weight_kg and height_cm > 0 and weight_kg > 0:
        return round(weight_kg / ((height_cm / 100) ** 2), 1)
    return None

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🎙️ CoughSense AI")
    st.caption("RESPIRATORY AUDIO RESEARCH")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["🏠  Overview", "🎙️  New Analysis", "ℹ️  About & Disclaimer"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("Model: Random Forest")
    st.caption("Input: 17 audio features")
    st.caption("Audio processing: 16 kHz · Mono")
    st.markdown("---")
    st.caption("Research prototype · Not a diagnostic device")

# -------------------- HEADER --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-ASSISTED AUDIO RESEARCH PLATFORM</div>
  <h1>CoughSense AI</h1>
  <p>Explore cough-audio patterns with machine learning. Upload a recording, review the model output, and export a structured research report.</p>
</div>
""", unsafe_allow_html=True)

if page.endswith("Overview"):
    st.markdown("### Welcome to your audio analysis workspace")
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="metric-card"><div class="metric-label">Model type</div><div class="metric-value">Random Forest</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="metric-card"><div class="metric-label">Audio features</div><div class="metric-value">17 features</div></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="metric-card"><div class="metric-label">Output groups</div><div class="metric-value">3 categories</div></div>', unsafe_allow_html=True)
    st.markdown("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel"><h3>How it works</h3><p>01 · Enter optional participant details</p><p>02 · Upload an audio recording in a supported format</p><p>03 · Audio is automatically decoded and resampled to 16 kHz mono</p><p>04 · The saved model returns a predicted dataset category and class probabilities</p><p>05 · Download a CSV summary for your records</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><h3>Supported audio</h3><p>WAV · MP3 · M4A · WEBM</p><p>OGG · FLAC · AAC · MP4</p><p style="color:#62ddce">No manual WAV conversion required.</p></div>', unsafe_allow_html=True)
    st.info("Select **New Analysis** from the sidebar to upload a recording.")
    st.caption("The model output reflects labels learned from the COUGHVID V3 research dataset. It is not a confirmed diagnosis.")

elif page.endswith("New Analysis"):
    st.markdown("### New cough-audio analysis")
    st.caption("Participant information is optional. Only the audio-derived 17 features are sent to the trained model.")
    with st.form("participant_form"):
        st.markdown("#### Participant information")
        c1, c2, c3 = st.columns(3)
        with c1:
            participant_name = st.text_input("Participant name", placeholder="Optional")
            age = st.number_input("Age (years)", min_value=0, max_value=120, value=20)
            height = st.number_input("Height (cm)", min_value=0.0, max_value=250.0, value=160.0, step=1.0)
        with c2:
            weight = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0, value=55.0, step=1.0)
            temperature = st.number_input("Body temperature (°C)", min_value=30.0, max_value=45.0, value=36.5, step=0.1)
            blood_pressure = st.text_input("Blood pressure", placeholder="e.g. 120/80")
        with c3:
            heart_rate = st.number_input("Heart rate (BPM)", min_value=0, max_value=250, value=75)
            respiratory_rate = st.number_input("Respiratory rate (breaths/min)", min_value=0, max_value=100, value=16)
            asthma_history = st.selectbox("Asthma / bronchial history", ["Not reported", "Yes", "No"])
        symptoms = st.multiselect(
            "Reported symptoms",
            ["Cough", "Fever", "Breathlessness", "Wheezing", "Sore throat", "Chest discomfort", "No symptoms reported"]
        )
        submitted = st.form_submit_button("Save participant details", use_container_width=True)

    if submitted:
        st.session_state["participant_details"] = {
            "Participant name": participant_name or "Not provided",
            "Age (years)": age,
            "Height (cm)": height,
            "Weight (kg)": weight,
            "BMI": bmi_value(height, weight) or "Not available",
            "Body temperature (°C)": temperature,
            "Blood pressure": blood_pressure or "Not provided",
            "Heart rate (BPM)": heart_rate,
            "Respiratory rate (breaths/min)": respiratory_rate,
            "Asthma / bronchial history": asthma_history,
            "Reported symptoms": ", ".join(symptoms) if symptoms else "Not reported",
        }
        st.success("Participant details saved for this session.")

    st.markdown("#### Upload cough recording")
    uploaded_audio = st.file_uploader(
        "Choose an audio file",
        type=SUPPORTED_FORMATS,
        help="Upload MP3, M4A, WAV, WEBM, OGG, FLAC, AAC or MP4. The app converts it automatically."
    )

    if uploaded_audio is not None:
        st.audio(uploaded_audio)
        st.caption(f"Selected file: {uploaded_audio.name} · {uploaded_audio.size / 1024:.1f} KB")

    if st.button("✨ Analyze cough audio", type="primary", use_container_width=True, disabled=uploaded_audio is None):
        wav_path = None
        try:
            with st.spinner("Preparing audio and running the model..."):
                wav_path, duration, sample_rate = convert_to_wav(uploaded_audio)
                audio_features = extract_audio_features(wav_path)
                input_df = pd.DataFrame(
                    [[audio_features[name] for name in feature_names]],
                    columns=feature_names
                )
                prediction = str(model.predict(input_df)[0])
                probabilities = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None
                classes = list(model.classes_) if probabilities is not None else []
            st.session_state["latest_result"] = {
                "prediction": prediction,
                "probabilities": probabilities.tolist() if probabilities is not None else None,
                "classes": [str(x) for x in classes],
                "duration": duration,
                "filename": uploaded_audio.name,
                "analysis_time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "participant": st.session_state.get("participant_details", {}),
            }
        except Exception as exc:
            st.error("Audio processing failed. Please try another recording or check that the file contains playable audio.")
            st.exception(exc)
        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)

    result = st.session_state.get("latest_result")
    if result:
        st.markdown("---")
        st.markdown("### Analysis result")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Predicted dataset category</div><div class="metric-value">{result["prediction"]}</div></div>', unsafe_allow_html=True)
        with r2:
            best = max(result["probabilities"]) * 100 if result["probabilities"] else None
            val = f"{best:.1f}%" if best is not None else "Not available"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Highest class probability</div><div class="metric-value">{val}</div></div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Audio duration</div><div class="metric-value">{result["duration"]:.1f}s</div></div>', unsafe_allow_html=True)

        if result["probabilities"]:
            chart_df = pd.DataFrame({
                "Category": result["classes"],
                "Probability (%)": np.array(result["probabilities"]) * 100
            }).sort_values("Probability (%)", ascending=False)
            st.markdown("#### Class probability distribution")
            st.bar_chart(chart_df.set_index("Category"))
            st.dataframe(chart_df.round(2), use_container_width=True, hide_index=True)

        report = {
            **result["participant"],
            "Audio file": result["filename"],
            "Audio duration (seconds)": round(result["duration"], 2),
            "Predicted dataset category": result["prediction"],
            "Analysis date": result["analysis_time"],
        }
        if result["probabilities"]:
            for category, probability in zip(result["classes"], result["probabilities"]):
                report[f"Probability - {category} (%)"] = round(probability * 100, 2)
        report_df = pd.DataFrame([report])
        st.download_button(
            "⬇️ Download analysis report (CSV)",
            data=report_df.to_csv(index=False).encode("utf-8"),
            file_name="coughsense_analysis_report.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.warning("Research use only: this output is a model prediction based on dataset labels. It is not a medical diagnosis and must not guide treatment decisions.")

else:
    st.markdown("### About this project")
    st.markdown("""
    <div class="panel">
    <h3>Project overview</h3>
    <p>CoughSense AI is an educational machine-learning research prototype that analyzes audio features from cough recordings.</p>
    <p><b>Dataset:</b> COUGHVID V3 (as used in the supplied training notebook)</p>
    <p><b>Audio features:</b> 13 MFCC coefficients, global MFCC mean and standard deviation, RMS mean, and zero-crossing-rate mean.</p>
    <p><b>Model:</b> Supplied Random Forest classifier.</p>
    <p><b>Output labels:</b> COVID-19, healthy, symptomatic.</p>
    </div>
    """, unsafe_allow_html=True)
    st.warning("This application is not clinically validated. Predictions are not diagnoses, do not rule in or rule out any disease, and must not replace medical advice. Seek a qualified healthcare professional for health concerns.")
    st.caption("Participant information and vital signs are collected for the report only; they are not inputs to the audio classifier.")
