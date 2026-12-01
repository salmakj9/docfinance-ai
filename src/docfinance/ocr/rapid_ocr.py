"""OCR par deep learning : modèles PP-OCRv3 de PaddleOCR (détection + reconnaissance),
exécutés avec ONNX Runtime via RapidOCR. Pas de GPU ni de PyTorch nécessaires.

Installation : pip install rapidocr_onnxruntime
"""

from functools import lru_cache

import numpy as np
from PIL import Image

from docfinance.ocr.tesseract_ocr import Word


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()  # les modèles sont inclus dans le paquet : chargés une seule fois


def run_ocr(image: Image.Image, **_) -> list[Word]:
    """Renvoie les mots lus. RapidOCR lit des lignes : chaque mot hérite de la boîte de sa ligne."""
    result, _ = _engine()(np.array(image.convert("RGB")))
    words = []
    for line_id, (quad, text, score) in enumerate(result or []):
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        box = (int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys)))
        for token in text.split():
            words.append(Word(text=token, conf=float(score) * 100, box=box, line=line_id))
    return words
