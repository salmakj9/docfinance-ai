"""Extraction par modèle vision-langage (2e méthode) : qwen2.5vl lit directement la photo.

Pas d'OCR ni de règles : on envoie l'image au modèle (en local, via Ollama) et on lui demande
les montants au format JSON. Aucun entraînement : le modèle est utilisé tel quel (zero-shot),
avec un prompt écrit une fois, sans réglage sur le test.

Modèle : OLLAMA_VLM_MODEL dans .env (qwen2.5vl:7b par défaut).
"""

import base64
import io
import os

from PIL import Image

from docfinance.agent.llm import OllamaLLM, parse_json
from docfinance.extraction.rules import FIELDS

MAX_SIDE = 1024  # image réduite : plus rapide, et suffisant pour lire un ticket

PROMPT_FIELDS = """Voici la photo d'un ticket de caisse. Lis-le et réponds UNIQUEMENT en JSON avec ces clés :
{
  "total_price": montant total à payer,
  "subtotal_price": sous-total avant taxe,
  "tax_price": montant de la taxe,
  "cashprice": somme donnée en espèces,
  "changeprice": monnaie rendue"""

PROMPT_ITEMS = """,
  "items": liste des articles, chacun {"name": nom, "quantity": quantité, "price": prix de la ligne}"""

PROMPT_END = """
}
Recopie chaque montant EXACTEMENT comme il est imprimé (ex. "45,500" ou "Rp.56.000").
Mets null si le montant n'apparaît pas sur le ticket. N'invente rien."""


def build_prompt(with_items: bool) -> str:
    return PROMPT_FIELDS + (PROMPT_ITEMS if with_items else "") + PROMPT_END


def vlm_model() -> OllamaLLM:
    return OllamaLLM(model=os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:7b"), timeout=600)


def encode_image(image: Image.Image) -> str:
    img = image.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _as_text(value) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = str(value).strip()
    return None if text.lower() in ("", "null", "none", "n/a", "-") else text


def extract_vlm(image: Image.Image, llm=None, with_items: bool = False) -> dict:
    """{champ: montant lu ou None} ; avec with_items, ajoute 'items' (liste de dicts)."""
    llm = llm or vlm_model()
    message = {"role": "user", "content": build_prompt(with_items), "images": [encode_image(image)]}
    raw = llm.chat([message],
                   json_mode=True)
    try:
        data = parse_json(raw)
    except ValueError:
        data = {}
    result = {f: _as_text(data.get(f)) for f in FIELDS}
    if with_items:
        items = data.get("items") if isinstance(data.get("items"), list) else []
        result["items"] = [{"name": _as_text(it.get("name")), "quantity": _as_text(it.get("quantity")),
                            "price": _as_text(it.get("price"))}
                           for it in items if isinstance(it, dict) and _as_text(it.get("name"))]
    return result
