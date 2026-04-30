"""
Layer 2c: NLP Text Classification
CPU-bound — uses parallel processing. Requires Layer 1a.
"""
import json
import re
from collections import Counter
from functools import partial
from core.utils import discover_images, get_output_path, is_cached, run_parallel, log

LAYER = "layer_2c_nlp"

TOPIC_KEYWORDS = {
    "academic_achievements": ["logros", "premios", "reconocimiento", "excelencia", "galardón", "distinguido"],
    "academic_offer": ["oferta educativa", "licenciatura", "carrera", "plan de estudios", "programa académico"],
    "research": ["investigación", "publicación", "sni", "conacyt", "conahcyt", "artículo científico"],
    "accreditation": ["acreditación", "acreditada", "ciees", "copaes", "cacei", "rvoe", "aacsb", "abet", "equis"],
    "prestige": ["ranking", "qs", "times higher", "mejores universidades", "empleadores", "anuies", "fimpes"],
    "affordability": ["colegiatura", "beca", "apoyo económico", "descuento", "financiamiento"],
    "employability": ["bolsa de trabajo", "feria de empleo", "prácticas profesionales", "servicio social", "empleabilidad"],
    "student_life": ["deporte", "cultura", "arte", "club", "taller", "extracurricular", "intercambio", "biblioteca", "tutoría"],
    "inclusiveness": ["inclusión", "diversidad", "equidad", "igualdad", "discriminación", "género", "discapacidad"],
    "international": ["intercambio", "movilidad internacional", "convenio internacional", "doble titulación"],
}

INCLUSIVE_RE = [r"\btodxs\b", r"\btodes\b", r"\btod@s\b", r"\blas y los\b", r"\blos y las\b", r"\balumnxs\b", r"\balumnes\b"]
MASCULINE_RE = [r"\btodos los alumnos\b", r"\blos alumnos\b", r"\blos profesores\b", r"\blos egresados\b",
                r"\bbienvenidos\b", r"\bnuestros alumnos\b", r"\bnuestros estudiantes\b"]


def _segment(full_text: str) -> list[str]:
    words = full_text.split()
    chunks = [" ".join(words[i:i+60]) for i in range(0, len(words), 60)]
    return [c for c in chunks if c.strip()] or [full_text]


def _classify_topics(text: str) -> list[str]:
    t = text.lower()
    return [topic for topic, kws in TOPIC_KEYWORDS.items() if any(kw in t for kw in kws)]


def _gendered_language(text: str) -> dict:
    t = text.lower()
    inclusive = sum(len(re.findall(p, t)) for p in INCLUSIVE_RE)
    masculine = sum(len(re.findall(p, t)) for p in MASCULINE_RE)
    total = inclusive + masculine
    return {"inclusive_markers": inclusive, "masculine_generic": masculine,
            "inclusive_ratio": round(inclusive / total, 3) if total > 0 else None}


def process_image(img_info: dict, output_dir: str = "") -> dict:
    ocr_path = get_output_path(output_dir, "layer_1a_ocr", img_info["record_id"])
    with open(ocr_path) as f:
        ocr_data = json.load(f)
    full_text = ocr_data.get("full_text", "")
    paragraphs = _segment(full_text)
    para_results = []
    topic_counter = Counter()
    for para in paragraphs:
        topics = _classify_topics(para)
        para_results.append({"text": para[:300], "topics": topics})
        for t in topics:
            topic_counter[t] += 1
    return {"paragraphs": para_results, "topic_counts": dict(topic_counter),
            "gendered_language": _gendered_language(full_text)}


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = [img for img in images
               if not is_cached(config["output_dir"], LAYER, img["record_id"])
               and is_cached(config["output_dir"], "layer_1a_ocr", img["record_id"])]
    log.info(f"[{LAYER}] {len(pending)} to process")
    fn = partial(process_image, output_dir=config["output_dir"])
    run_parallel(fn, pending, config["output_dir"], LAYER,
                 num_workers=config.get("num_workers", 4), desc=LAYER)


if __name__ == "__main__":
    from core import load_config
    run(load_config())
