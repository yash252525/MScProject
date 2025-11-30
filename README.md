
# Multi-Modal AI: Medical Report Analyzer (OCR+RAG) + Heart Murmur Detector (PCG)

Single repository with two modules:
- **Medical Report Analyzer**: OCR → structured summary → RAG Q&A → PDF export in Streamlit. :contentReference[oaicite:0]{index=0}  
- **Heart Murmur Detector**: DSP → log-mel features → CRNN-BiLSTM training → tuned threshold inference with Streamlit UI. 

---

## Features

- **OCR**: PDF images at 400 DPI, Otsu binarization, Tesseract `--psm 4`. PNG/JPG path uses sharpen+denoise.   
- **Summary**: DeepSeek via OpenRouter with streaming to UI and PDF export.   
- **RAG**: Token chunking (size 300, overlap 50), BGE embeddings, Chroma persistent store, retrieval inside chat.   
- **PCG DSP**: Peak-normalise, 5th-order Butterworth band-pass 20–400 Hz, optional wavelet denoise, length normalise.   
- **PCG Features**: 44.1 k log-mel specs per YAML; writes `.npy` + `features_meta.csv`.   
- **PCG Model**: CRNN-BiLSTM, SpecAugment, Focal Loss, early stopping, AdamW+ReduceLROnPlateau. Saves `best.pt`, tunes murmur threshold, writes reports.   
- **PCG Inference**: Enforces ≥15 s, trims 5 s head/tail, multi-crop top-K mean, threshold with second-best fallback, confidence via normalized entropy. 

---

## Quickstart

### Prerequisites
- Python ≥ 3.12, `pip`, virtualenv.
- System deps: **Tesseract** (for OCR) and **ffmpeg** (for MP3/M4A decode). The PCG UI warns if decode fails. 
- Optional CUDA GPU.

### Install
```bash
pip install -r requirements.txt
# streamlit, openai, pdf2image, pytesseract, opencv-python,
# chromadb, sentence-transformers, torch, librosa, scipy,
# pywavelets, pyyaml, scikit-learn, tqdm, pandas
````

### Environment

```bash
Rename env file to .env

Then proceed for next steps as follows:

For API key please e-mail yxz1586@student.bham.ac.uk 
# Windows
set OPEN_ROUTER_KEY=...

# Linux / macOS
export OPEN_ROUTER_KEY=...
```

The app uses OpenRouter + DeepSeek (`deepseek/deepseek-r1:free`).&#x20;

---

## Repository Structure (key files)

```
app.py                    # Streamlit: OCR + summary + RAG chat         (Report Analyzer)
ocr_utils.py              # PDF/JPG/PNG OCR helpers                     (400 DPI, --psm 4)
chunk_text_for_rag.py     # Token chunking (size=300, overlap=50)
Embedding_Model.py        # BGE embeddings → Chroma persistent store

make_features.py          # WAV → log-mel .npy + features_meta.csv      (PCG)
train.yaml                # PCG config: sr, n_mels, hop, bandpass, etc.
train.py                  # CRNN-BiLSTM training + SpecAug/Focal/EarlyStop + threshold tuning
pcg_infer.py              # Inference: trimming, band-pass, multi-crop, thresholding
test_app.py               # Streamlit UI for PCG inference
audio_utils.py            # DSP helpers (peak norm, band-pass, wavelet denoise)
```



---

## Module A — Medical Report Analyzer (OCR + RAG)

### Run

```bash
streamlit run app.py
```

### OCR

* Upload types: PDF, PNG, JPG, TXT. Cached by file hash.&#x20;
* PDF path: `pdf2image` at 400 DPI → grayscale → Otsu → Tesseract `--psm 4`.&#x20;
* Image path: median blur → unsharp kernel → Otsu → Tesseract `--psm 4`.&#x20;

### Summarizer

* System+user prompt builds a structured clinical summary; streamed to UI. PDF export via `summary_to_pdf`.&#x20;

### RAG

* Retrieval uses `BAAI/bge-base-en-v1.5` and a Chroma collection at `rag_pipeline/chroma_store` → `rag_medical_docs`.&#x20;
* **Prepare data**:

  1. Chunk: `chunk_text_for_rag.py` reads two CSVs, token-chunks with `cl100k_base`, writes `rag_chunks_token_based_v3.csv`.&#x20;
  2. Embed: `Embedding_Model.py` encodes with **BGE-large**, writes to `chroma_store / rag_medical_docs` using `rag_chunks_token_based_v3_lower.csv`. Align your filenames/paths.&#x20;
* Optionally re-embed into the path/collection the UI expects, or update `app.py` to point to your store/collection.&#x20;

---

## Module B — Heart Murmur Detector (PCG)

### Configure

Edit `train.yaml`:

* `sr: 44100`, `target_len_sec: 9`, `band_low/high: 20/400`, `n_mels: 80`, `n_fft: 4096`, `hop_length: 256`, `fmin: 20`, `fmax: 1200`, `power: 2.0`, `peak_norm: 0.891`.
* Splits, epochs, optimizer params, SpecAugment, early stop, `out_dir`.
* Inference helpers: `stride_sec: 1.0`, `topk_windows: 5`.&#x20;

### Build features

```bash
python make_features.py --config train.yaml
# outputs: features/<label>/*.npy and features/features_meta.csv
```

Pipeline: load WAV → peak-normalise → band-pass → center pad/crop → log-mel with config parameters.&#x20;

### Train

```bash
python train.py --config train.yaml
# saves: runs/murmur_crnn/best.pt, tuned_threshold.txt, test_report_thresholded.txt
```

Training stack: CRNN-BiLSTM forward, SpecAugment, class-weighted Focal Loss, AdamW, ReduceLROnPlateau, early stopping. Then threshold tuning for “Murmur” and report export.

### Inference

**Streamlit UI**

```bash
# edit test_app.py paths:
CKPT="runs/murmur_crnn/best.pt"
THRESH="runs/murmur_crnn/tuned_threshold.txt"
streamlit run test_app.py
```

UI displays prediction, confidence, “Murmur ≥ t”, class-prob bar chart, and raw JSON; warns about ffmpeg for compressed inputs.&#x20;


```python
from pcg_infer import infer_one_audio
res = infer_one_audio("example.wav", "runs/murmur_crnn/best.pt", "runs/murmur_crnn/tuned_threshold.txt")
```

Policy: refuse recordings <15 s, trim 5 s head/tail, band-pass 30–400 Hz min, multi-crop top-K mean, second-best fallback if murmur < t, confidence by normalized entropy.&#x20;

---

## Troubleshooting

* **OCR empty/garbled**: ensure Tesseract installed and on PATH; PDFs are rasterized at 400 DPI in code.&#x20;
* **RAG returns no context**: verify Chroma store path and collection match the embed step vs UI defaults.&#x20;
* **PCG decode errors**: install `ffmpeg` and expose on PATH; UI emits a hint on failure.&#x20;

---

## Inspector Reviews

* Inputs are discussed in Project Planning (Point 12) 

---
## License and Disclaimer

Academic/research use. No clinical diagnosis or medical decision-making. The UI shows a clear disclaimer in the summary flow.&#x20;


