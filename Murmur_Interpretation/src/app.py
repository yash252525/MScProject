import json
import pandas as pd
import streamlit as st
from pathlib import Path
from pcg_infer import infer_one_audio




CKPT = r"C:\Users\yashz\Desktop\YashPractice\MSc Project\YXZ1586\Murmur_Interpretation\runs\murmur_crnn\best.pt"
THRESH = r"C:\Users\yashz\Desktop\YashPractice\MSc Project\YXZ1586\Murmur_Interpretation\runs\murmur_crnn\tuned_threshold.txt"


st.set_page_config(page_title="Heart Sound Analyzer", layout="centered")
st.title("Heart Sound Analyzer")

st.caption("Rules: trims first/last 5 s. Refuses if original duration < 15 s. Please record ~40 s in a quiet room.")
file = st.file_uploader("Upload heart sound (WAV/M4A/MP3)", type=["wav","m4a","mp3"])

if file:
    audio_bytes = file.read()
    try:
        result = infer_one_audio(audio_bytes, CKPT, THRESH, filename_hint=file.name)

        st.audio(audio_bytes)
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", result["pred"])
        c2.metric("Confidence", f"{round(result['confidence']*100)}%")
        c3.metric("Murmur ≥ t", "Yes" if result["murmur_flag"] else "No")

        st.caption(
            f"Used segment: {result['quality']['duration_after_trim_s']} s "
            f"(original {result['quality']['duration_original_s']} s; trimmed 5 s head + 5 s tail). "
            f"Averaged over {result['preproc']['num_crops']} crops; band-pass {result['preproc']['bandpass_used_hz'][0]:.0f}–{result['preproc']['bandpass_used_hz'][1]:.0f} Hz."
        )

        probs_df = pd.DataFrame(
            {"class": list(result["probs"].keys()),
             "probability": [float(v) for v in result["probs"].values()]}
        ).sort_values("probability", ascending=False).set_index("class")
        st.bar_chart(probs_df)

        with st.expander("Raw result"):
            st.code(json.dumps(result, indent=2), language="json")

    except ValueError as ve:
        st.error(str(ve))
    except Exception as e:
        st.error(f"Inference failed: {e}\nIf M4A/MP3 decoding fails, ensure ffmpeg is on PATH.")
