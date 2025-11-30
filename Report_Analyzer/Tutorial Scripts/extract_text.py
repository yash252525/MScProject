import os
import re
# import json
from PIL import Image
import pytesseract
import cv2
from pdf2image import convert_from_path
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "data", "reports")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_texts")

def preprocess_image_for_ocr(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)
    _, thresh = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def extract_text_from_image(image_path):
    processed_img = preprocess_image_for_ocr(image_path)
    text = pytesseract.image_to_string(processed_img, config="--oem 3 --psm 4")
    return text

def extract_from_pdf(pdf_path):
    images = convert_from_path(pdf_path,dpi=400)
    text = ''
    for page in images:
        page_np = np.array(page)
        gray = cv2.cvtColor(page_np, cv2.COLOR_RGB2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text += pytesseract.image_to_string(thresh, config="--oem 3 --psm 4")
    return text

def clean_ocr_text(text):
    lines = text.splitlines()
    cleaned_lines = []

    fixes = {
        'alculate': 'Calculated',
        'H D L': 'HDL',
        'Trlgyceride': 'Triglyceride',
        'Cholestero': 'Cholesterol',
    }

    for line in lines:
        line = re.sub(r'[^\x00-\x7F]+', '', line)
        for wrong, correct in fixes.items():
            line = line.replace(wrong, correct)
        line = re.sub(r'\s{2,}', ' ', line).strip()
        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)

def extract_test_results(text):
    results = []
    lines = text.splitlines()
    pattern = re.compile(
        r'^([A-Za-z \-/()%]+?)\s+([0-9.]+)\s*([a-zA-Z/%]+)?\s+([\d<>.= \-]+)?$', re.IGNORECASE
    )

    # for line in lines:
    #     match = pattern.match(line)
    #     if match:
    #         test_name = match.group(1).strip()
    #         value = float(match.group(2))
    #         unit = match.group(3).strip() if match.group(3) else ""
    #         ref_range = match.group(4).strip() if match.group(4) else ""
    #         results.append({
    #             "TutorialScripts": test_name,
    #             "value": value,
    #             "unit": unit,
    #             "ref_range": ref_range
    #         })

    # return results

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for file in os.listdir(INPUT_DIR):
        input_path = os.path.join(INPUT_DIR, file)
        filename_wo_ext = os.path.splitext(file)[0]
        text_path = os.path.join(OUTPUT_DIR, f"{filename_wo_ext}.txt")
        json_path = os.path.join(OUTPUT_DIR, f"{filename_wo_ext}_structured.json")

        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            print(f"Processing image: {file}")
            text = extract_text_from_image(input_path)
        elif file.lower().endswith(".pdf"):
            print(f"Processing PDF: {file}")
            text = extract_from_pdf(input_path)
        else:
            print(f"Unsupported file format: {file}")
            continue

        cleaned_text = clean_ocr_text(text)

        # Save cleaned text
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)
            print(f"Saved cleaned text to: {text_path}")

        # Save structured data
        # extracted = extract_test_results(cleaned_text)
        # with open(json_path, "w", encoding="utf-8") as f:
        #     json.dump(extracted, f, indent=2)
        #     print(f"Saved structured data to: {json_path}")

if __name__ == "__main__":
    main()


#######
# import os
# import re
# import json
# import pytesseract
# import cv2
# import numpy as np
# from pdf2image import convert_from_path
# from PIL import Image
#
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# INPUT_DIR = os.path.join(BASE_DIR, "data", "reports")
# OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_texts")
#
# def preprocess_image(image_path):
#     img = cv2.imread(image_path)
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     gray = cv2.medianBlur(gray, 3)
#     sharp = cv2.filter2D(gray, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
#     _, thresh = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     return thresh
#
# def extract_text_from_image(image_path):
#     image = preprocess_image(image_path)
#     return pytesseract.image_to_string(image, config="--oem 3 --psm 4")
#
# def extract_text_from_pdf(pdf_path):
#     images = convert_from_path(pdf_path, dpi=400)
#     text = ""
#     for image in images:
#         gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
#         thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
#         text += pytesseract.image_to_string(thresh, config="--oem 3 --psm 4") + "\n"
#     return text
#
# def clean_lines(text):
#     lines = text.splitlines()
#     cleaned = []
#     for line in lines:
#         line = re.sub(r"[^\x00-\x7F]+", "", line)  # remove non-ASCII
#         line = re.sub(r"\s{2,}", " ", line).strip()
#         if line:
#             cleaned.append(line)
#     return cleaned
#
#
# def extract_tests(lines):
#     test_data = []
#
#     flexible_pattern = re.compile(
#         r"^([A-Za-z0-9 \-/().,%]+?)\s{1,5}([<>]?[0-9.,]+|Positive|Negative|Present|Absent)\s*([a-zA-Z/%^µ\d\[\]()]+)?\s*([<>=.\d\s/\\-]*)?$"
#     )
#
#     for line in lines:
#         match = flexible_pattern.match(line)
#         if match:
#             test_name = match.group(1).strip()
#             value_raw = match.group(2).strip()
#             unit = match.group(3).strip() if match.group(3) else ""
#             ref = match.group(4).strip() if match.group(4) else ""
#
#             # Normalize value
#             if value_raw.lower() in ["positive", "negative", "present", "absent"]:
#                 value = value_raw
#             else:
#                 try:
#                     value = float(value_raw.replace("<", "").replace(">", ""))
#                 except ValueError:
#                     continue  # skip if it's malformed numeric
#
#             test_data.append({
#                 "TutorialScripts": test_name,
#                 "value": value,
#                 "unit": unit,
#                 "ref_range": ref
#             })
#
#     return test_data if test_data else None
#
#
#
# def main():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#
#     for file in os.listdir(INPUT_DIR):
#         input_path = os.path.join(INPUT_DIR, file)
#         filename = os.path.splitext(file)[0]
#         text_path = os.path.join(OUTPUT_DIR, f"{filename}.txt")
#         json_path = os.path.join(OUTPUT_DIR, f"{filename}_structured.json")
#
#         # OCR Step
#         if file.lower().endswith(".pdf"):
#             print(f"[PDF] {file}")
#             raw_text = extract_text_from_pdf(input_path)
#         elif file.lower().endswith((".png", ".jpg", ".jpeg")):
#             print(f"[IMG] {file}")
#             raw_text = extract_text_from_image(input_path)
#         else:
#             print(f"[SKIP] Unsupported format: {file}")
#             continue
#
#         # Parse
#         lines = clean_lines(raw_text)
#         test_results = extract_tests(lines)
#
#         # Save .txt
#         with open(text_path, "w", encoding="utf-8") as f:
#             f.write("\n".join(lines))
#
#         # Save .json
#         with open(json_path, "w", encoding="utf-8") as f:
#             json.dump({
#                 "tests": test_results
#             }, f, indent=2)
#
#         print(f"Saved to: {json_path}")
#
# if __name__ == "__main__":
#     main()
