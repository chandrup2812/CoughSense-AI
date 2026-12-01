# CoughSense AI upgrade

## Local run (Windows)
1. Extract this folder.
2. Open CMD inside this folder.
3. Install packages:
   `python -m pip install -r requirements.txt`
4. Start:
   `python -m streamlit run app.py`

The app uses imageio-ffmpeg to decode supported audio formats automatically. It converts uploaded audio to 16 kHz mono WAV internally before extracting the same 17 features used in the supplied training notebook.

## Streamlit Community Cloud deployment
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `cough_status_model_final.pkl`, and `cough_feature_names.pkl`.
3. In Streamlit Community Cloud, create an app from that repository and choose `app.py` as the main file.
4. Deploy.

Privacy: participant details entered in the app are held in Streamlit session state and included in the downloaded CSV report. Do not enter identifiable or sensitive health information into a public demo. This is a research prototype, not a diagnostic tool.
