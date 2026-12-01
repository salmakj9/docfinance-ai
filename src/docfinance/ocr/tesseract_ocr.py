"""OCR avec Tesseract : texte, position et confiance de chaque mot.

Installation (une fois) :
    macOS   : brew install tesseract
    Windows : installeur « Tesseract at UB Mannheim », puis ajouter son dossier au PATH
"""

from dataclasses import dataclass

import pytesseract
from PIL import Image

from docfinance.ocr.preprocess import preprocess

# psm 6 = un bloc de texte uniforme : adapté à un ticket de caisse en une colonne
DEFAULT_CONFIG = "--oem 1 --psm 6"


@dataclass
class Word:
    text: str
    conf: float            # confiance Tesseract, de 0 à 100
    box: tuple[int, int, int, int]  # x, y, largeur, hauteur (dans l'image d'origine)
    line: int              # numéro de ligne dans l'ordre de lecture


def run_ocr(image: Image.Image, use_preprocess: bool = True, lang: str = "eng",
            config: str = DEFAULT_CONFIG) -> list[Word]:
    """Renvoie les mots lus, dans l'ordre de lecture, avec leurs boîtes dans l'image d'origine."""
    work = preprocess(image) if use_preprocess else image.convert("RGB")
    scale_x = image.width / work.width
    scale_y = image.height / work.height

    data = pytesseract.image_to_data(work, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    words, line_ids = [], {}
    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        line_ids.setdefault(key, len(line_ids))
        box = (int(data["left"][i] * scale_x), int(data["top"][i] * scale_y),
               int(data["width"][i] * scale_x), int(data["height"][i] * scale_y))
        words.append(Word(text=text, conf=conf, box=box, line=line_ids[key]))
    return words


def words_to_text(words: list[Word]) -> str:
    """Texte brut ligne par ligne, tel qu'il sera donné à l'extraction."""
    lines: dict[int, list[str]] = {}
    for w in words:
        lines.setdefault(w.line, []).append(w.text)
    return "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
