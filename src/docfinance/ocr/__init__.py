"""Moteurs d'OCR interchangeables : chacun renvoie une liste de `Word` (texte, confiance, boîte, ligne)."""

from functools import partial

ENGINES = ["tesseract", "tesseract_prep", "rapidocr"]


def get_engine(name: str):
    """Renvoie une fonction image -> list[Word]."""
    if name == "tesseract":
        from docfinance.ocr.tesseract_ocr import run_ocr
        return partial(run_ocr, use_preprocess=False)
    if name == "tesseract_prep":
        from docfinance.ocr.tesseract_ocr import run_ocr
        return partial(run_ocr, use_preprocess=True)
    if name == "rapidocr":
        from docfinance.ocr.rapid_ocr import run_ocr
        return run_ocr
    raise ValueError(f"Moteur inconnu : {name} (choix : {ENGINES})")
