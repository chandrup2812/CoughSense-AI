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
