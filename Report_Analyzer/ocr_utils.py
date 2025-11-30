from pdf2image import convert_from_bytes
import pytesseract, cv2, numpy as np
import tempfile
from PIL import Image
import re

def extract_text_from_pdf_bytes(file_bytes):
    images = convert_from_bytes(file_bytes, dpi=400)
    full_text = ""
    for image in images:
        img_np = np.array(image)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text = pytesseract.image_to_string(thresh, config="--oem 3 --psm 4")
        full_text += text
    return full_text


def extract_text_from_image_bytes(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        img = cv2.imread(tmp.name)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 3)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharp = cv2.filter2D(gray, -1, kernel)
        _, thresh = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return pytesseract.image_to_string(thresh, config="--oem 3 --psm 4")