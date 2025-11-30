# Project Title: Multi-Modal AI Framework for Medical Reports and Cardiac Sound Interpretation
*Supervisor: **Hyung Chang***  
*Date: 29-08-2025*

---

## 1. Introduction/Background

In today’s rapidly evolving healthcare landscape, the ability to extract actionable insights from routine medical data is more important than ever. Every year, millions of patients undergo diagnostic tests blood work, imaging, and more generating a huge volume of medical reports. Yet, for many patients and even healthcare providers, much of the valuable information locked within these documents remains underutilized.

At the same time, advances in AI, ML, and NLP are opening up new possibilities for turning unstructured health data into meaningful knowledge. Imagine a system that can automatically read a medical report whether scanned, photographed, or digital accurately extract critical health metrics, and offer personalized insights in simple language. Such a tool could empower patients to better understand their health, assist clinicians in making faster decisions, and support early intervention in cases where abnormal patterns are detected.

My motivation for undertaking this project stems from real life experiences within my own family. Like many people, I’ve watched my loved ones struggle to interpret their medical reports facing confusing terminology, unclear values, and the anxiety of waiting for follow-up appointments to understand what it all means. These challenges are especially daunting for patients without a medical background, and can lead to unnecessary stress or even missed warning signs. Witnessing this gap inspired me to leverage my technical skills in AI and software development to create tools that make healthcare information more transparent and accessible. Through this project, I hope to help bridge the divide between complex medical data and everyday understanding, empowering both patients and clinicians with timely, meaningful insights.

---

## 2. Project Objectives

- Extract text from reports, summarize, and answer questions with RAG inside a Streamlit app. Uses Tesseract OCR, BGE embeddings, ChromaDB, and DeepSeek via OpenRouter. 
- Train and serve a PCG murmur classifier. CRNN-BiLSTM on log-mel features, SpecAugment, Focal Loss, early stopping, and post-hoc murmur-threshold tuning. Streamlit UI for inference. 

---

## 3. Scope

### In Scope

- OCR for PDF and images with OpenCV preprocessing and Tesseract `--psm 4`. 
- Report summarization with ChatCompletion streaming and PDF export. 
- RAG: token-based chunking (size 300, overlap 50, `cl100k_base`), embeddings (BGE-base at runtime, BGE-large for indexing), Chroma persistent store. 
- PCG pipeline: preprocessing, log-mel features, CRNN-BiLSTM training, tuned murmur threshold, JSON inference API, Streamlit UI. 

### Out of Scope

- Clinical diagnosis or medical decision support. The UI shows an advisory disclaimer. 
- Handwriting-heavy or highly unstructured documents. 
- Mobile app capture for heart murmurs can be part future work. 

---

## 4. Requirements

### Functional Requirements

- Upload reports: PDF, PNG, JPG, JPEG, TXT. Cache OCR by file hash; handle errors. 
- Extract text: `extract_text_from_pdf_bytes` and `extract_text_from_image_bytes`. 
- Summarize reports with structured sections and stream output. Download summary as PDF. 
- RAG: embed user question with BGE-base, query Chroma, and answer with retrieved context. 
- Upload heart sounds: WAV/M4A/MP3. Inference refuses <15 s, trims 5 s head/tail, averages multi-crops, shows class probabilities and confidence, warns if uncertain. 
- Store trained PCG artefacts: `best.pt`, `tuned_threshold.txt`, `test_report_thresholded.txt`. 

### Non-Functional Requirements

- Simple Streamlit UI with wide/centered layouts; charts for probabilities. 
- Robust audio decoding guidance if ffmpeg missing. 
- Config-driven pipelines via YAML; deterministic feature generation. 
- GPU use when available for embedding/training; CPU fallback. 
- Clear disclaimer that outputs are informational only. 

---

## 5. High-Level Architecture

- **Report Analyzer (Streamlit):** Upload → OCR (pdf2image+OpenCV+Tesseract) → Summary via DeepSeek → RAG retrieval (SentenceTransformers BGE-base + ChromaDB) → Answer → PDF export & chatbot with summarization, knowledge base referencing, and Retrieval-Augmented Generation (RAG) for enhanced responses. 
- **PCG Murmur (Train):** CSV metadata → waveform → peak-norm + band-pass → log-mel → SpecAugment → CRNN-BiLSTM → Focal Loss → early stop → checkpoint + tuned threshold. 
- **PCG Murmur (Infer/UI):** Load `best.pt` + `tuned_threshold.txt` → decode audio → normalize + band-pass → multi-crop log-mel → CRNN → softmax → threshold + uncertainty → JSON, Graph for Confidence on detection (Output). 

---

## 6. Technologies & Tools

| Task | Tools |
|---|---|
| OCR | pdf2image, OpenCV, Tesseract (`--psm 4`) 
| Summarization | OpenRouter + DeepSeek ChatCompletion (stream) 
| RAG | SentenceTransformers BGE-base (runtime), BGE-large (indexing), ChromaDB PersistentClient  |
| Chunking | `tiktoken` `cl100k_base` with size 300, overlap 50  |
| PCG DSP/Features | librosa, SciPy, PyWavelets; log-mel spec per YAML  |
| ML | PyTorch, SpecAugment, Focal Loss, scikit-learn metrics  |
| UI | Streamlit (report analyzer and PCG viewer)  |
| Storage | CSV/JSON, Chroma persistent stores   |

---

## 7. Data Sources

- RAG corpora from CSVs: `Preprocessed_RAG__NHS_Dataset_v2.csv`, `rag_train_data.csv`; chunked to `rag_chunks_token_based_v3*.csv`. 
- PCG training metadata: `metadata_processed.csv` with `path` to original WAV; features written to `features/` with `features_meta.csv`. 

---

## 8. Milestones & Timeline

- Ingest and chunk RAG sources; build Chroma collection with embeddings. Output: `rag_chunks_*`, Chroma store. 
- Ship report summarizer UI with streaming and PDF export. 
- Generate PCG features; train CRNN; save `best.pt`. 
- Tune murmur threshold; save `tuned_threshold.txt` and test report. 
- Release PCG inference UI; validate on held-out split. 

---

## 9. Risks & Mitigation

- **Audio quality/length:** short or noisy recordings harm inference; app enforces ≥15 s and suggests ~40 s, trims ends.   
  *Mitigation:* band-pass filter, multi-crop averaging, uncertainty flag. 
- **OCR variance:** low-quality scans reduce accuracy.   
  *Mitigation:* Otsu thresholding, sharpen/denoise.
- **Model generalization:** dataset bias in PCG/RAG.  
  *Mitigation:* stratified splits, threshold tuning, clear disclaimer. 
- **Runtime dependencies:** ffmpeg for MP3/M4A.  
  *Mitigation:* UI error guidance. 

---

## 10. References

- Internal modules: `app.py` (Report Analyzer), `ocr_utils.py`, `chunk_text_for_rag.py`, `Embedding_Model.py`, `make_features.py`, `train.yaml`, `train.py`, `pcg_infer.py`, `app.py` (PCG UI). 

---

## 11. Appendices

- Key config (PCG): `sr=44100`, `target_len_sec=9`, `band_low/high=20/400`, `n_mels=80`, `n_fft=4096`, `hop_length=256`, `power=2.0`, `peak_norm=0.891`, `stride_sec=1.0`, `topk_windows=5`. :contentReference[oaicite:44]{index=44}
- Training artefacts: `runs/murmur_crnn/best.pt`, `tuned_threshold.txt`, `test_report_thresholded.txt`. 
- Inference policy: min 15 s, trim 5 s head/tail, band-pass ~30–400 Hz, entropy-based confidence. 

---

## 12. Inspector Inputs 

- I have incorporated generation evaluation metrics such as faithfulness, correctness, completeness, identified issues, as well as retrieval metrics including precision@k and recall@k. As per the instructor’s guidance, I also integrated the BGE-large model; however, it did not significantly change the outcomes. Overall, the evaluation results remain strong    
- For real-patient heart murmur analysis, I plan to train on more data to improve accuracy and then evaluate on unseen patients. The model still needs additional training and enhancements to approach clinical reliability. For testing and validation, I have used some murmured audio samples downloaded from the internet, including recordings that contain both artifacts and murmurs, where the model has performed well in detecting them. Given time and hardware limits, I’ll continue training on Google Colab soon.





