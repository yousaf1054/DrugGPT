import pytesseract
import cv2
import re
import os

class DrugImageAnalyzerAgent:
    """
    OCR-based drug name extractor.
    Returns ranked entities:
    - Active ingredient first
    - Brand second
    - Manufacturer last
    """

    def __init__(self, tesseract_cmd=None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def analyze(self, image_path: str) -> list[str]:
        print("[DEBUG] OCR analyzer received image:", image_path)

        if not os.path.exists(image_path):
            print("[DEBUG] Image file does NOT exist")
            return []

        try:
            image = cv2.imread(image_path)
            if image is None:
                print("[DEBUG] Failed to load image")
                return []

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )[1]

            text = pytesseract.image_to_string(gray)

            print("[DEBUG] OCR raw text:")
            print(text.strip())

            drugs = self._extract_drug_candidates(text)

            print("[DEBUG] OCR detected drug candidates:", drugs)
            return drugs

        except Exception as e:
            print("[DEBUG] OCR analyzer ERROR:", e)
            return []

    def _extract_drug_candidates(self, text: str) -> list[str]:
        tokens = re.findall(r"[A-Za-z]{4,}", text.lower())

        # Words that are NEVER drug names
        blacklist = {
            "tablet", "tablets", "capsule", "capsules",
            "mg", "ml", "strip", "ip", "usp",
            "manufactured", "expiry", "batch",
            "ltd", "pvt", "company"
        }

        # Common manufacturer indicators
        manufacturers = {
            "biotech", "pharma", "laboratories", "labs", "healthcare",
            "stelon"
        }

        candidates = []
        for t in tokens:
            if t not in blacklist:
                candidates.append(t)

        # Rank entities
        primary = []
        secondary = []
        tertiary = []

        for c in candidates:
            if c in manufacturers:
                tertiary.append(c)
            elif c.endswith("ol") or c.endswith("ine") or c.endswith("ide"):
                primary.append(c)     # likely active ingredient
            else:
                secondary.append(c)   # brand name

        # Deduplicate while preserving order
        def dedupe(seq):
            seen = set()
            out = []
            for x in seq:
                if x not in seen:
                    seen.add(x)
                    out.append(x)
            return out

        return dedupe(primary + secondary + tertiary)
