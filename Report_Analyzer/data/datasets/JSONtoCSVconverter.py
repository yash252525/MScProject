import json
import pandas as pd
import argparse
from pathlib import Path


def load_json(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def clean_text_fields(data):
    df = pd.DataFrame(data)
    if 'question' in df.columns:
        df['question'] = df['question'].astype(str).str.strip()
    if 'answer' in df.columns:
        df['answer'] = df['answer'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    return df


def save_to_csv(df, output_path):
    df.to_csv(output_path, index=False)
    print(f"cleaned dataset")


def convert_json_to_dataset(input_json_path, output_csv_path=None):
    data = load_json(input_json_path)
    df = clean_text_fields(data)

    if output_csv_path:
        save_to_csv(df, output_csv_path)
    return df


if __name__ == "__main__":

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=False)

    args = parser.parse_args()
    convert_json_to_dataset(args.input, args.output)
