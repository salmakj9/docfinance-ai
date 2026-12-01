"""Prétraitement des photos de reçus avant l'OCR (fonctionnalité F1 du cahier des charges).

Étapes : niveaux de gris, agrandissement des petites images, correction de contraste.
Chaque étape est simple et mesurable : l'évaluation compare l'OCR avec et sans prétraitement.
"""

import cv2
import numpy as np
from PIL import Image

MIN_WIDTH = 1000  # Tesseract lit mal les caractères de moins de ~20 pixels de haut


def to_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def sharpness(image: Image.Image) -> float:
    """Netteté (variance du Laplacien) : une valeur basse signale une photo floue."""
    gray = cv2.cvtColor(to_array(image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def preprocess(image: Image.Image) -> Image.Image:
    gray = cv2.cvtColor(to_array(image), cv2.COLOR_RGB2GRAY)

    # 1. Agrandir les petites images (interpolation cubique)
    h, w = gray.shape
    if w < MIN_WIDTH:
        scale = MIN_WIDTH / w
        gray = cv2.resize(gray, (MIN_WIDTH, int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # 2. Contraste local adaptatif (CLAHE) : utile pour les tickets thermiques pâles
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return Image.fromarray(gray)
