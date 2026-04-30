"""
Layer 3: Measure Extraction
Reads all cached layer outputs → final CSV (one row per university-year-program-level).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from core.utils import discover_images, get_output_path, log

LAYER = "layer_3_measures"


def _load(output_dir, layer, record_id):
    p = get_output_path(output_dir, layer, record_id)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def _has_any(text, keywords):
    t = text.lower()
    return any(kw in t for kw in keywords)


# ── All keyword lists ──────────────────────────────────────────────────
KW = {
    "gender_women_stem": ["mujer", "mujeres en stem", "mujeres en ciencia", "mujeres en ingeniería", "equidad de género en"],
    "gender_violence": ["violencia de género", "hostigamiento", "acoso sexual", "acoso", "protocolo de género"],
    "disability": ["discapacidad", "accesibilidad", "necesidades especiales", "braille", "lengua de señas"],
    "inclusive_terms": ["inclusión", "diversidad", "equidad", "igualdad", "no discriminación"],
    "academic_achievements": ["logros", "premios", "reconocimiento", "excelencia", "galardón", "distinguido"],
    "academic_offer": ["oferta educativa", "licenciatura", "carrera", "plan de estudios", "programa académico"],
    "research": ["investigación", "publicaciones", "sni", "conacyt", "conahcyt", "laboratorio de investigación"],
    "accreditation": ["acreditación", "acreditada", "ciees", "copaes", "cacei", "certificación"],
    "rvoe": ["rvoe", "reconocimiento de validez oficial", "sep"],
    "intl_accreditation": ["aacsb", "abet", "equis", "amba", "acreditación internacional"],
    "strengths": ["por qué elegirnos", "ventajas", "nuestra fortaleza", "nos distingue", "lo mejor de"],
    "high_demand": ["ingeniería", "tecnología", "medicina", "enfermería", "derecho", "administración", "contaduría", "sistemas computacionales"],
    "postgraduate": ["maestría", "doctorado", "posgrado", "especialidad"],
    "intl_partnerships": ["intercambio", "movilidad", "convenio internacional", "doble titulación", "exchange"],
    "employer_status": ["empleadores", "empresas", "vinculación empresarial", "sector productivo"],
    "network": ["red universitaria", "anuies", "fimpes", "consorcio", "alianza"],
    "alumni": ["egresados", "alumni", "ex alumnos", "historias de éxito", "casos de éxito"],
    "rankings": ["ranking", "qs", "times higher", "mejores universidades"],
    "tuition": ["colegiatura", "costo", "inscripción", "matrícula", "precio", "cuota", "inversión"],
    "scholarships": ["beca", "becas", "apoyo económico", "apoyo financiero", "descuento"],
    "underprivileged": ["primera generación", "comunidades", "indígena", "vulnerabilidad", "apoyo socioeconómico"],
    "employability": ["tasa de empleo", "empleabilidad", "inserción laboral", "campo laboral"],
    "employ_initiatives": ["bolsa de trabajo", "feria de empleo", "prácticas profesionales", "servicio social", "pasantía"],
    "extracurricular": ["deportes", "cultura", "arte", "voluntariado", "servicio comunitario", "club", "talleres", "actividades extracurriculares"],
    "exchange_programs": ["intercambio estudiantil", "movilidad internacional", "semestre en el extranjero"],
    "competitions": ["competencia", "concurso", "olimpiada", "torneo", "certamen", "hackathon"],
    "facilities": ["biblioteca", "laboratorio", "cancha", "gimnasio", "auditorio", "residencia", "cafetería", "sala de cómputo"],
    "student_support": ["tutoría", "asesoría", "orientación", "apoyo psicológico", "consejería", "acompañamiento"],
    "public_institution": ["gobierno", "autónoma", "estado", "pública", "federal", "estatal"],
    "religious": ["jesuita", "lasallista", "marista", "salesiano", "dominico", "opus dei", "legionarios", "católica", "cristiana"],
    "video": ["youtube", "video", "vimeo"],
    "chatbot": ["chat", "asistente virtual", "chatbot"],
}

FACILITY_SCENES = {"library", "laboratory", "classroom", "gymnasium", "auditorium", "computer_room"}
ACTIVITY_SCENES = {"stadium", "field", "gym", "stage", "concert_hall", "playground"}


def extract_measures(output_dir: str, img_info: dict) -> dict:
    rid = img_info["record_id"]
    ocr = _load(output_dir, "layer_1a_ocr", rid)
    det = _load(output_dir, "layer_1b_person_detection", rid)
    scene = _load(output_dir, "layer_1c_scene_detection", rid)
    layout = _load(output_dir, "layer_1d_layout", rid)
    faces = _load(output_dir, "layer_2a_face_analysis", rid)
    context = _load(output_dir, "layer_2b_person_context", rid)
    nlp = _load(output_dir, "layer_2c_nlp", rid)

    text = ocr.get("full_text", "")
    gc = faces.get("gender_counts", {})
    n_men, n_women = gc.get("Man", 0), gc.get("Woman", 0)
    n_people = n_men + n_women

    ctx_list = context.get("persons_context", [])
    authority_persons = [p for p in ctx_list if p.get("role_estimate") == "authority"]
    face_gender_map = {f["crop_id"]: f.get("gender") for f in faces.get("faces", [])}
    authority_women = sum(1 for p in authority_persons if face_gender_map.get(p["crop_id"]) == "Woman")
    n_authority = len(authority_persons)

    obj_counts = scene.get("object_counts", {})
    scene_labels = [s["label"] for s in scene.get("scene_labels", [])]

    ita_values = [f["skin_tone_ita"] for f in faces.get("faces", []) if f.get("skin_tone_ita") is not None]
    skin_tone_std = round(float(np.std(ita_values)), 1) if len(ita_values) >= 2 else None

    ages = [f["age"] for f in faces.get("faces", []) if f.get("age") is not None]
    ag = {"under_20": 0, "20_30": 0, "30_50": 0, "over_50": 0}
    for a in ages:
        if a < 20: ag["under_20"] += 1
        elif a < 30: ag["20_30"] += 1
        elif a < 50: ag["30_50"] += 1
        else: ag["over_50"] += 1

    gl = nlp.get("gendered_language", {})
    vc = layout.get("visual_complexity", {})

    row = {
        "university": img_info["university"],
        "year": img_info["year"],
        "program": img_info["program"],
        "level": img_info["level"],
        "record_id": rid,
        # Inclusiveness: Gender
        "women_present": n_women > 0,
        "pct_women": round(n_women / n_people, 3) if n_people > 0 else None,
        "age_under_20": ag["under_20"], "age_20_30": ag["20_30"],
        "age_30_50": ag["30_50"], "age_over_50": ag["over_50"],
        "women_in_authority": authority_women > 0,
        "pct_authority_women": round(authority_women / n_authority, 3) if n_authority > 0 else None,
        "mean_age_women": faces.get("mean_age_women"),
        # Inclusiveness: Ethnicity
        "skin_tone_diverse": skin_tone_std is not None and skin_tone_std > 10,
        "skin_tone_std": skin_tone_std,
        # Inclusiveness: Disabilities
        "mentions_disability": _has_any(text, KW["disability"]),
        "has_accessibility_objects": obj_counts.get("wheelchair", 0) > 0,
        # Inclusiveness: Policies
        "mentions_women_stem": _has_any(text, KW["gender_women_stem"]),
        "mentions_gender_violence": _has_any(text, KW["gender_violence"]),
        # Inclusiveness: Language
        "inclusive_language_count": gl.get("inclusive_markers", 0),
        "masculine_generic_count": gl.get("masculine_generic", 0),
        "inclusive_language_ratio": gl.get("inclusive_ratio"),
        "mentions_inclusiveness_terms": _has_any(text, KW["inclusive_terms"]),
        # Academic
        "mentions_academic_achievements": _has_any(text, KW["academic_achievements"]),
        "mentions_academic_offer": _has_any(text, KW["academic_offer"]),
        "mentions_research": _has_any(text, KW["research"]),
        "mentions_accreditation": _has_any(text, KW["accreditation"]),
        "mentions_rvoe": _has_any(text, KW["rvoe"]),
        "mentions_intl_accreditation": _has_any(text, KW["intl_accreditation"]),
        "mentions_strengths": _has_any(text, KW["strengths"]),
        "mentions_high_demand_fields": _has_any(text, KW["high_demand"]),
        "mentions_postgraduate": _has_any(text, KW["postgraduate"]),
        "mentions_intl_partnerships": _has_any(text, KW["intl_partnerships"]),
        # Prestige
        "mentions_employer_status": _has_any(text, KW["employer_status"]),
        "mentions_network": _has_any(text, KW["network"]),
        "mentions_alumni": _has_any(text, KW["alumni"]),
        "mentions_rankings": _has_any(text, KW["rankings"]),
        # Affordability
        "mentions_tuition": _has_any(text, KW["tuition"]),
        "mentions_scholarships": _has_any(text, KW["scholarships"]),
        "mentions_underprivileged_support": _has_any(text, KW["underprivileged"]),
        # Employability
        "mentions_employability_record": _has_any(text, KW["employability"]),
        "mentions_employment_initiatives": _has_any(text, KW["employ_initiatives"]),
        # Student life
        "mentions_extracurricular": _has_any(text, KW["extracurricular"]),
        "has_extracurricular_images": any(s in ACTIVITY_SCENES for s in scene_labels) or obj_counts.get("sports ball", 0) > 0,
        "mentions_exchange_programs": _has_any(text, KW["exchange_programs"]),
        "mentions_competitions": _has_any(text, KW["competitions"]),
        "mentions_facilities": _has_any(text, KW["facilities"]),
        "has_facility_images": any(s in FACILITY_SCENES for s in scene_labels),
        "mentions_student_support": _has_any(text, KW["student_support"]),
        # Website design
        "edge_density": vc.get("edge_density"),
        "pixel_entropy": vc.get("entropy"),
        "unique_colors": vc.get("unique_colors_sample"),
        "page_height_px": layout.get("page_height_px"),
        "page_width_px": layout.get("page_width_px"),
        "section_count": layout.get("section_count_estimate"),
        "has_video_indicator": layout.get("has_video_indicator", False) or _has_any(text, KW["video"]),
        "has_social_media_icons": layout.get("social_media_icon_region", False),
        "mentions_chatbot": _has_any(text, KW["chatbot"]),
        # Institutional identity
        "mentions_public_institution": _has_any(text, KW["public_institution"]),
        "mentions_religious_order": _has_any(text, KW["religious"]),
        "has_religious_imagery": any(s in {"church", "abbey", "chapel"} for s in scene_labels),
        # Metadata
        "person_count": det.get("person_count", 0),
        "face_count": faces.get("face_count", 0),
        "mean_age_all": faces.get("mean_age"),
        "ocr_word_count": len(text.split()),
        **{f"topic_{k}": v for k, v in nlp.get("topic_counts", {}).items()},
    }
    return row


def run(config: dict):
    images = discover_images(config["data_dir"])
    log.info(f"[{LAYER}] Assembling measures for {len(images)} images")

    rows = []
    seen = set()
    for img in tqdm(images, desc=LAYER):
        if img["record_id"] in seen:
            continue
        seen.add(img["record_id"])
        try:
            rows.append(extract_measures(config["output_dir"], img))
        except Exception as e:
            log.error(f"[{LAYER}] Failed {img['record_id']}: {e}")

    df = pd.DataFrame(rows)
    out_dir = Path(config["output_dir"])
    df.to_csv(out_dir / "university_signals.csv", index=False)
    df.to_parquet(out_dir / "university_signals.parquet", index=False)
    log.info(f"[{LAYER}] Saved {len(df)} rows")


if __name__ == "__main__":
    from core import load_config
    run(load_config())
