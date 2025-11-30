import pandas as pd
import re
from pathlib import Path

df = pd.read_csv("Preprocessed_RAG_Documents_v2.csv")


junk_phrases = [
    "Home", "Health A to Z", "Live Well", "Mental health", "Care and support",
     "NHS services",  "NHS App", "Find my NHS number",
    "View your GP health record", "View your TutorialScripts results", "About the NHS",
    "Healthcare abroad", "Other NHS websites", "Profile editor login", "About us",
    "Give us feedback", "Accessibility statement", "Our policies", "Cookies",
    "Back toConditions A to Z","Back toVaccinations", "Back toTests and treatments A to Z",
    "Back toSymptoms A to Z"
]


# Function to clean text
def clean_text(text):
    # Remove unwanted phrases
    for phrase in junk_phrases:
        text = text.replace(phrase, "")

    # Remove all URLs (http:// or https://)
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("\u00A0", " ")  ## chatgpt enhancement for space code
    # Strip extra whitespace
    return text.strip()



df["text"] = df["text"].apply(clean_text)


df = df[df["text"].str.strip().str.len() > 30]

df.to_csv("Preprocessed_RAG__NHS_Dataset_v2.csv", index=False)
#######
import pandas as pd


df = pd.read_csv("rag_chunks_token_based_v3.csv")


df["text"] = df["text"].str.lower()
df["title"] = df["title"].str.lower()

df.to_csv("rag_chunks_token_based_v3_lower.csv", index=False)

