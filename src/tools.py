import re
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


class Passage(TypedDict):
    id: str
    source: str
    location: str
    role: str
    text: str


def load_passages(path: Path, role: str) -> list[Passage]:
    """Read selectable PDF text or a UTF-8 TXT file, preserving its location."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        sections = [
            (f"página {number}", page.extract_text() or "")
            for number, page in enumerate(PdfReader(path).pages, 1)
        ]
    elif suffix == ".txt":
        paragraphs = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig"))
        sections = [(f"párrafo {number}", text) for number, text in enumerate(paragraphs, 1)]
    else:
        raise ValueError(f"Formato no admitido: {path.name}. Usa PDF con texto o TXT.")

    passages: list[Passage] = []
    for location, text in sections:
        words = text.split()
        for start in range(0, len(words), 180):
            passages.append({
                "id": f"{role}-{len(passages) + 1}",
                "source": path.name,
                "location": location,
                "role": role,
                "text": " ".join(words[start : start + 200]),
            })
    if not passages:
        raise ValueError(f"{path.name} no contiene texto extraíble.")
    return passages


def retrieve_passages(query: str, passages: list[Passage], limit: int = 4) -> list[Passage]:
    """Select relevant excerpts using normalized TF-IDF vectors."""
    if not passages or not query.strip():
        return []
    vectorizer = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([passage["text"] for passage in passages])
    except ValueError:
        return []
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    return [passages[index] for index in ranked[:limit] if scores[index] > 0]


ALLOWED_TYPES = {
    "review": {"contradiccion", "sin_respaldo", "debilidad", "repeticion", "claridad", "omision"},
    "compare": {"corregido", "pendiente", "parcial", "nuevo"},
    "mock_defense": {"pregunta"},
}


def citation_errors(items: list[dict], passages: list[Passage], route: str) -> list[dict]:
    """Validate every citation against the passages provided for this turn."""
    by_id = {passage["id"]: passage for passage in passages}
    rejected = []
    for index, item in enumerate(items):
        errors = []
        kind = item["tipo"]
        if route in ALLOWED_TYPES and kind not in ALLOWED_TYPES[route]:
            errors.append(f"El tipo {kind} no corresponde a la ruta {route}.")
        if route == "mock_defense":
            if not item["observacion"].rstrip().endswith("?"):
                errors.append("La observación debe formular una pregunta directa.")
            if index > 0:
                errors.append("La simulación devuelve una sola pregunta.")
        citations = item["citas"]
        roles = set()
        cited_ids = set()
        if not citations:
            errors.append("Falta una cita.")
        for citation in citations:
            passage = by_id.get(citation["chunk_id"])
            quote = " ".join(citation["texto"].split())
            if passage is None or not quote or quote not in passage["text"]:
                errors.append(f"Cita inválida: {citation['chunk_id']}.")
                continue
            roles.add(passage["role"])
            cited_ids.add(passage["id"])
        if item["tipo"] == "repeticion" and (roles != {"guion"} or len(cited_ids) < 2):
            # A single excerpt may contain both repeats if the model quotes them separately.
            distinct_quotes = {citation["texto"] for citation in citations}
            if roles != {"guion"} or len(distinct_quotes) < 2:
                errors.append("La repetición requiere dos fragmentos distintos del guion.")
        if route == "compare" and item["tipo"] in {"corregido", "pendiente", "parcial"}:
            if not {"guion", "guion_anterior"}.issubset(roles):
                errors.append("La comparación requiere citas de ambas versiones.")
        if route == "compare" and kind == "nuevo" and "guion" not in roles:
            errors.append("Un cambio nuevo debe citar el guion actual.")
        if errors:
            rejected.append({"item": item, "errores": errors})
    return rejected
