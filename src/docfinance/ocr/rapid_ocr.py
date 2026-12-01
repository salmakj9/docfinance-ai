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


def run_lines(image: Image.Image) -> list[dict]:
    """Segments de texte lus par RapidOCR : {text, box: [x, y, largeur, hauteur], conf}."""
    result, _ = _engine()(np.array(image.convert("RGB")))
    lines = []
    for quad, text, score in result or []:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        lines.append({"text": text,
                      "box": [int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))],
                      "conf": round(float(score), 4)})
    return lines


def run_ocr(image: Image.Image, **_) -> list[Word]:
    """Renvoie les mots lus. RapidOCR lit des lignes : chaque mot hérite de la boîte de sa ligne."""
    words = []
    for line_id, line in enumerate(run_lines(image)):
        for token in line["text"].split():
            words.append(Word(text=token, conf=line["conf"] * 100, box=tuple(line["box"]), line=line_id))
    return words
