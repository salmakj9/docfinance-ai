"""Extraction par règles (baseline) : total, sous-total, taxe, espèces, monnaie rendue.

Entrée : les segments lus par l'OCR, avec leur boîte. Sur un ticket, l'étiquette (« Total »)
et le montant (« 45,500 ») sont souvent deux segments séparés sur la même ligne.

Méthode :
1. repérer les segments « étiquette » par mots-clés (anglais et indonésien) ;
2. repérer les segments « montant » (chiffres, éventuellement précédés de « Rp ») ;
3. estimer le décalage vertical dû à l'inclinaison du ticket ;
4. associer chaque étiquette au montant situé à sa droite le plus proche en hauteur,
   chaque montant ne servant qu'une fois.
"""

import re

FIELDS = ["total_price", "subtotal_price", "tax_price", "cashprice", "changeprice"]

# L'ordre compte : « SUBTOTAL » doit être reconnu avant « TOTAL »
# Les étiquettes sont souvent déformées par l'OCR (« 1Total », « OTAL », « 3TOTHL », « PBI »,
# « Chnge », « TUNAT ») : on ne demande pas de frontière de mot avant, seulement après.
KEYWORDS = [
    ("subtotal_price", r"SUB\s*-?\s*TOTAL|SUBTTL"),
    ("changeprice", r"CHANGE|CHNGE|KEMBAL"),            # « Total Kembalian » = monnaie rendue
    ("total_price", r"GRAND\s*TOTAL|T?[O0]TAL(?![A-Z])|TOTHL|JUMLAH"),
    ("tax_price", r"TAX|PB\s*[1I](?![A-Z])|PPN|PAJAK|P\.\s*REST"),
    ("cashprice", r"CASH|TUNA[IT]"),
]
# Lignes contenant « TOTAL » mais qui ne sont pas le montant à payer
NOT_TOTAL = r"\bTOTAL\s*(QTY|ITEM|ITEMS|DISC|DISCOUNT|QUANTITY)\b|\bQTY\b|\bITEMS?\b"

# Montant : chiffres et séparateurs, y compris les séparateurs mal lus par l'OCR
# (« 8-000 », « 60. 000 », « 16,.500 »)
AMOUNT = re.compile(r"^[.?*:]?-?(?:RP\.?\s*)?-?\s*\d[\d.,\s-]*$")
TRAILING_AMOUNT = re.compile(r"(?:RP\.?\s*)?(\d{1,3}(?:[.,]\d{3})+|\d+)\s*$")


def digits(value: str | None) -> str | None:
    """Forme comparable d'un montant : uniquement les chiffres ('Rp.45,500' -> '45500')."""
    if value is None:
        return None
    d = re.sub(r"\D", "", value)
    return d or None


def classify(text: str) -> str | None:
    """Champ correspondant à une étiquette, ou None."""
    upper = text.upper().replace("T0TAL", "TOTAL")  # confusion OCR fréquente entre O et 0
    for field, pattern in KEYWORDS:
        if re.search(pattern, upper):
            if field == "total_price" and re.search(NOT_TOTAL, upper):
                return None
            return field
    return None


def is_amount(text: str) -> bool:
    return bool(AMOUNT.match(text.upper().strip()))


def _center_y(seg: dict) -> float:
    return seg["box"][1] + seg["box"][3] / 2


def _best_offset(labels: list[dict], amounts: list[dict]) -> float:
    """Décalage vertical (inclinaison) qui aligne le mieux les étiquettes avec les montants.

    Le décalage est limité à une hauteur de ligne, et pénalisé : avec une seule étiquette,
    n'importe quel décalage « aligne » parfaitement, il faut donc préférer rester à 0.
    """
    h = sorted(max(lab["box"][3], 1) for lab in labels)[len(labels) // 2]
    candidates = [0.0] + [_center_y(a) - _center_y(lab) for lab in labels for a in amounts
                          if a["box"][0] > lab["box"][0]
                          and abs(_center_y(a) - _center_y(lab)) < h]

    def cost(offset):
        total = 0.5 * len(labels) * abs(offset) / h
        for lab in labels:
            hl = max(lab["box"][3], 1)
            ds = [abs(_center_y(a) - _center_y(lab) - offset) / hl for a in amounts
                  if a["box"][0] > lab["box"][0]]
            total += min(min(ds, default=1.0), 1.0)
        return total

    return min(candidates, key=cost)


def extract(lines: list[dict]) -> dict[str, str | None]:
    """Renvoie {champ: montant lu ou None}."""
    result: dict[str, str | None] = {f: None for f in FIELDS}
    labels, amounts = [], []
    for seg in lines:
        text = seg["text"].strip()
        field = classify(text)
        if field:
            # Étiquette et montant dans le même segment (« Total: 23.000 »)
            inline = TRAILING_AMOUNT.search(text.upper())
            if inline and any(c.isdigit() for c in inline.group(1)) and len(digits(inline.group(1))) >= 3:
                if result[field] is None:
                    result[field] = inline.group(1)
                continue
            labels.append({**seg, "field": field})
        elif is_amount(text):
            amounts.append(seg)

    if not labels or not amounts:
        return result

    offset = _best_offset(labels, amounts)
    pairs = []
    for i, lab in enumerate(labels):
        h = max(lab["box"][3], 1)
        for j, a in enumerate(amounts):
            if a["box"][0] <= lab["box"][0]:
                continue  # le montant est à droite de l'étiquette
            d = abs(_center_y(a) - _center_y(lab) - offset) / h
            if d < 1.0:
                pairs.append((d, i, j))

    used_labels, used_amounts, matches = set(), set(), {}
    for d, i, j in sorted(pairs):
        if i in used_labels or j in used_amounts:
            continue
        used_labels.add(i)
        used_amounts.add(j)
        matches.setdefault(labels[i]["field"], []).append((_center_y(labels[i]), amounts[j]["text"]))

    for field, found in matches.items():
        if result[field] is not None:
            continue
        # Plusieurs totaux (« Net Total » puis « TOTAL ») : le total à payer est le plus bas.
        # Pour les autres champs, on garde le premier rencontré.
        result[field] = max(found)[1] if field == "total_price" else min(found)[1]
    return result
