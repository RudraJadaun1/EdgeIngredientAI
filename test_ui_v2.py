"""
EdgeIngredientAI v2 — Local Mobile UI Tester (Real 13.4 MB INT8 ONNX Runtime)

Setup (once):
    pip install onnxruntime "tokenizers<1" rapidfuzz

Run:
    python test_ui.py

Then open http://127.0.0.1:8765 in your browser (auto-opens).
Place this file inside Desktop\\EdgeIngredientAI\\ next to the unzipped
EdgeIngredientAI_v2_Export\\ folder.
"""

import json
import re
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from rapidfuzz import fuzz, process
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Locate exported v2 ONNX model + tokenizer + knowledge base
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
CANDIDATE_DIRS = [
    SCRIPT_DIR / "EdgeIngredientAI_v2_Export",
    SCRIPT_DIR,
    Path.home() / "Desktop" / "EdgeIngredientAI" / "EdgeIngredientAI_v2_Export",
    Path.home() / "Downloads" / "EdgeIngredientAI_v2_Export",
]

MODEL_DIR = next((d for d in CANDIDATE_DIRS if (d / "model_quantized.onnx").exists()), None)
if MODEL_DIR is None:
    raise FileNotFoundError(
        "Could not find model_quantized.onnx. Unzip EdgeIngredientAI_v2_Export into "
        f"{SCRIPT_DIR / 'EdgeIngredientAI_v2_Export'} and run again."
    )

ONNX_PATH = MODEL_DIR / "model_quantized.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
CONFIG_PATH = MODEL_DIR / "config.json"
KB_PATH = (
    MODEL_DIR / "ingredient_knowledge_base.json"
    if (MODEL_DIR / "ingredient_knowledge_base.json").exists()
    else SCRIPT_DIR / "ingredient_knowledge_base.json"
)

print(f"Loading INT8 ONNX model from: {ONNX_PATH} ({ONNX_PATH.stat().st_size / (1024*1024):.2f} MB)")
sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 2
SESSION = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])
INPUT_NAMES = {inp.name for inp in SESSION.get_inputs()}

TOKENIZER = Tokenizer.from_file(str(TOKENIZER_PATH))
if not hasattr(TOKENIZER, "enable_truncation"):
    raise RuntimeError(
        "Incompatible tokenizers>=1.0 detected (offsets API removed). "
        'Run: pip install "tokenizers<1" and re-run python test_ui.py'
    )
TOKENIZER.enable_truncation(max_length=256)

CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
ID2LABEL = {int(k): v for k, v in CONFIG["id2label"].items()}
KB: Dict[str, dict] = json.loads(KB_PATH.read_text(encoding="utf-8"))

# Build exact & INS lookup tables
EXACT_MAP: Dict[str, str] = {}
INS_MAP: Dict[str, str] = {}

for _ck, _en in KB.items():
    EXACT_MAP[_ck] = _ck
    for _al in _en.get("aliases", []):
        _nal = _al.strip().lower()
        EXACT_MAP[_nal] = _ck
        _m = re.search(r"\b(?:ins|e)\s*[-]?\s*(\d{3,4}[a-z]?(?:\([ivx]+\))?)\b", _nal)
        if _m:
            _code = re.sub(r"[\s()]", "", _m.group(1)).lower()
            INS_MAP[_code] = _ck
            _base = re.match(r"\d{3,4}[a-z]?", _code)
            if _base and _base.group(0) not in INS_MAP:
                INS_MAP[_base.group(0)] = _ck

FUZZY_CHOICES = list(EXACT_MAP.keys())
FUZZY_CHOICES_COMPACT = [c.replace(" ", "") for c in FUZZY_CHOICES]

# ---------------------------------------------------------------------------
# Strict INS / E-code & FSSAI functional-class regexes
# ---------------------------------------------------------------------------
INS_SPAN_RE = re.compile(
    r"\b(?:ins|1n5|in5|1ns|n5|e)\s*[-]?\s*(\d{3,4}[a-z]?(?:\([ivx]+\))?)\b",
    re.IGNORECASE,
)

FSSAI_CLASS_KEYWORDS = (
    r"colou?r(?:ing)?s?|"
    r"flavou?r\s+enhancers?|"
    r"acidity\s+regulators?|"
    r"preservatives?|"
    r"emulsifiers?|"
    r"stabili[sz]ers?|"
    r"thickeners?|"
    r"antioxidants?|"
    r"raising\s+agents?|"
    r"humectants?|"
    r"anti[-\s]?caking\s+agents?|"
    r"sweeteners?|"
    r"sequestrants?|"
    r"glazing\s+agents?|"
    r"firming\s+agents?|"
    r"flour\s+treatment\s+agents?"
)

# Catches e.g. "Colour (150d)", "Colour 1150d1", "Acidity regulator 13301", "Flavour enhancer (635)"
FSSAI_CLASS_CODE_RE = re.compile(
    rf"\b(?:{FSSAI_CLASS_KEYWORDS})\s*[:\-]?\s*([(\[1lI|]?\s*\d{{3,4}}[a-z]?(?:\([ivx]+\))?\s*[)\]1lI|]?)",
    re.IGNORECASE,
)

# Standalone nutrition-table / packaging tokens that must never be matched as ingredients
NON_INGREDIENT_TERMS = {
    "protein", "proteins", "carbohydrate", "carbohydrates", "carbs",
    "total sugars", "total sugar", "added sugars", "added sugar", "mded sugars",
    "total fat", "saturated fat", "sat fat", "trans fat", "trans", "fat",
    "dietary fiber", "dietary fibre", "fiber", "fibre", "energy", "calories", "kcal",
    "sodium", "cholesterol", "iron", "calcium", "serving", "serve", "serves",
    "portion", "rda", "gda", "md", "atta", "mineral", "minerals", "keg",
}

# Section headers / line markers that indicate non-ingredient packaging copy
NON_INGREDIENT_LINE_RE = re.compile(
    r"(?:"
    r"nutriti(?:on|onal)\s*\.?\s*information|"
    r"know\s+your\s+portion|"
    r"pack\s+contains\s+\d+\s+serves?|"
    r"contribution\s+to\s+rda|"
    r"guideline\s+daily\s+amounts?|"
    r"per\s+serve|per\s+100\s*g|%gda|%rda|icmr|"
    r"storage\s+advice|stor?e?\s+in\s+a\s+cool|hygienic\s+p|"
    r"brand\s+owner|registered\s+trademark|societe\s+des\s+produits|switzerland|vevey|"
    r"consumer\s+care|let'?s\s+talk|p\.?o\.?\s*bag|new\s+delhi|wecare|1800\s*\d+|"
    r"lic\.?\s*n[o0]?|fssai\s+regulat|net\s+weight|best\s+before|mfg\.?\s*date|"
    r"marketed\s+by|manufactured\s+by|creative\s+visualization|suggested\s+garnishing|"
    r"energy\s*\(?kcal|carbohydrate|total\s+sugars?|added\s+sugars?|mded\s+sugars?|"
    r"total\s+fat|saturated\s+fat|trans\s+fat|sodium\s*\(?mg|if\s+a\s+serve\s+is|"
    r"taste\s+you\s+love|masala\s+taste|masata\s+taste"
    r")",
    re.IGNORECASE,
)

INGREDIENT_HEADER_RE = re.compile(r"\bingred[i1l]ents?\s*[:\-]", re.IGNORECASE)
SECTION_STOP_RE = re.compile(
    r"\b(?:nutriti(?:on|onal)\s*\.?\s*information|nutrition\s+per\s+100\s*g|"
    r"know\s+your\s+portion|storage\s+advice|stor?e?\s+in\s+a\s+cool|"
    r"brand\s+owner|consumer\s+care|let'?s\s+talk|lic\.?\s*no|best\s+before|net\s+weight)\b",
    re.IGNORECASE,
)


def parse_nutrition_per_100g(raw_text: str) -> Dict[str, Optional[float]]:
    t = raw_text.lower()
    patterns = {
        "added_sugar_g": r"(?:added|mded)\s+sugars?[^0-9]{0,12}(\d+(?:\.\d+)?)\s*g",
        "total_sugar_g": r"(?:total\s+)?sugars?[^0-9]{0,12}(\d+(?:\.\d+)?)\s*g",
        "saturated_fat_g": r"saturated\s+fat(?:ty\s+acids)?[^0-9]{0,12}(\d+(?:\.\d+)?)\s*g",
        "sodium_mg": r"sodium[^0-9]{0,12}(\d+(?:\.\d+)?)\s*mg",
        "fiber_g": r"(?:dietary\s+)?fib(?:re|er)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*g",
        "protein_g": r"protein[^0-9]{0,12}(\d+(?:\.\d+)?)\s*g",
    }
    return {k: (float(m.group(1)) if (m := re.search(pat, t)) else None) for k, pat in patterns.items()}


def extract_ingredient_region(raw_text: str) -> str:
    """Strip nutrition tables, RDA blurbs, addresses, storage & trademark blocks."""
    # Case 1: Explicit "Ingredients:" header is present -> slice cleanly up to next section
    hdr = INGREDIENT_HEADER_RE.search(raw_text)
    if hdr:
        after = raw_text[hdr.end():]
        stop = SECTION_STOP_RE.search(after)
        return (after[:stop.start()] if stop else after).strip()

    # Case 2: No explicit header (e.g., partial/folded pack photo) -> line-by-line filter
    kept_lines: List[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if NON_INGREDIENT_LINE_RE.search(s):
            continue
        # Drop lines that are mostly numeric / table debris (e.g. "91 8.5 0.15 11118 6.7")
        alpha = sum(ch.isalpha() for ch in s)
        if alpha < 3 or (alpha / max(len(s), 1)) < 0.35:
            continue
        kept_lines.append(s)

    return "\n".join(kept_lines)


def lookup_ins_code(raw_code_token: str) -> Tuple[Optional[str], float]:
    """Strictly resolve an INS/E-code (including OCR-mangled parens like 1150d1 -> 150d)."""
    cleaned = re.sub(r"[\s()\[\]|]", "", raw_code_token).lower()
    candidates = [cleaned]

    # Unwrap OCR-mangled parentheses: e.g. "(150d)" -> "1150d1", "(330)" -> "13301"
    m_wrap = re.match(r"^[1li](\d{3}[a-z]?)[1li]$", cleaned)
    if m_wrap:
        candidates.insert(0, m_wrap.group(1))
    elif re.match(r"^[1li](\d{3}[a-z]?)$", cleaned):
        candidates.append(cleaned[1:])
    elif re.match(r"^(\d{3}[a-z]?)[1li]$", cleaned):
        candidates.append(cleaned[:-1])

    for cand in candidates:
        if cand in INS_MAP:
            return INS_MAP[cand], 0.99
        base = re.match(r"\d{3,4}[a-z]?", cand)
        if base and base.group(0) in INS_MAP:
            return INS_MAP[base.group(0)], 0.96
    return None, 0.0


def expand_fssai_grouped_codes(text: str) -> List[str]:
    """Extract both parenthesized code lists and FSSAI class-prefixed codes."""
    expanded: List[str] = []

    # 1. Parenthesized groups like "Emulsifiers (322(i), 471, 472e)"
    for m in re.finditer(r"\(([^()]{2,90})\)", text):
        inside = m.group(1)
        # Skip percentage-only parens like "(0.3%)"
        if "%" in inside and not re.search(r"\d{3,4}", inside):
            continue
        codes = re.findall(r"(?:(?:ins|1n5|in5|n5|e)\s*[-]?)?(\d{3,4}[a-z]?(?:\([ivx]+\))?)", inside, re.IGNORECASE)
        for c in codes:
            expanded.append(f"INS {c}")

    # 2. FSSAI class prefixes with bare or OCR-mangled codes like "Colour 1150d1"
    for m in FSSAI_CLASS_CODE_RE.finditer(text):
        kb_key, _ = lookup_ins_code(m.group(1))
        if kb_key is not None:
            expanded.append(m.group(0).strip())

    return expanded


def normalize_ocr_text(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"^(?:ingred[i1l]ents?)[:\s-]*", "", t)
    # Strip percentages like "49%" or "(0.3%)"
    t = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?", " ", t)
    if INS_SPAN_RE.search(t) or FSSAI_CLASS_CODE_RE.search(t):
        return t
    t = t.replace("0", "o").replace("1", "i").replace("5", "s").replace("8", "b").replace("3", "e")
    t = re.sub(r"[^a-z0-9\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def match_span_to_kb(raw_span: str) -> Tuple[Optional[str], float]:
    # 1. Strict INS / E-code matching (NEVER fuzzy-match numeric INS codes!)
    ins_m = INS_SPAN_RE.search(raw_span)
    if ins_m:
        return lookup_ins_code(ins_m.group(1))

    # 2. Strict FSSAI class-prefixed code matching (e.g., "Colour 1150d1" -> INS 150d)
    cls_m = FSSAI_CLASS_CODE_RE.search(raw_span)
    if cls_m:
        return lookup_ins_code(cls_m.group(1))

    norm = normalize_ocr_text(raw_span)
    words = norm.split()

    # Guard against long non-ingredient sentences, empty/numeric noise, or nutrition headers
    if not norm or norm.isdigit() or len(norm) > 45 or len(words) > 6:
        return None, 0.0
    if norm in NON_INGREDIENT_TERMS:
        return None, 0.0
    if NON_INGREDIENT_LINE_RE.search(norm):
        return None, 0.0

    # 3. Exact canonical / alias lookup
    if norm in EXACT_MAP:
        return EXACT_MAP[norm], 0.99

    # Never fuzzy-match ultra-short fragments like "md" or "eg"
    if len(norm) < 4:
        return None, 0.0

    # 4. Safe full-string fuzzy match (NO WRatio partial-substring trap!)
    best = process.extractOne(norm, FUZZY_CHOICES, scorer=fuzz.token_sort_ratio, score_cutoff=83)
    best_c = process.extractOne(norm.replace(" ", ""), FUZZY_CHOICES_COMPACT, scorer=fuzz.ratio, score_cutoff=87)

    key, sc = None, 0.0
    if best:
        matched_str, score_val = best[0], best[1] / 100.0
        len_ratio = len(norm) / max(len(matched_str), 1)
        if 0.65 <= len_ratio <= 1.55:
            key, sc = EXACT_MAP[matched_str], score_val

    if best_c:
        matched_str_c = FUZZY_CHOICES[best_c[2]]
        score_val_c = best_c[1] / 100.0
        len_ratio_c = len(norm.replace(" ", "")) / max(len(matched_str_c.replace(" ", "")), 1)
        if 0.70 <= len_ratio_c <= 1.45 and score_val_c > sc:
            key, sc = EXACT_MAP[matched_str_c], score_val_c

    return key, sc


def run_onnx_ner(text: str) -> Tuple[List[Tuple[str, float]], float]:
    t0 = time.perf_counter()
    if not text.strip():
        return [], 0.0

    enc = TOKENIZER.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    type_ids = np.array([enc.type_ids], dtype=np.int64)

    ort_in = {}
    if "input_ids" in INPUT_NAMES:
        ort_in["input_ids"] = ids
    if "attention_mask" in INPUT_NAMES:
        ort_in["attention_mask"] = mask
    if "token_type_ids" in INPUT_NAMES:
        ort_in["token_type_ids"] = type_ids

    logits = SESSION.run(None, ort_in)[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    e_x = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = e_x / np.sum(e_x, axis=-1, keepdims=True)
    pred_ids = np.argmax(probs, axis=-1)
    pred_scores = np.max(probs, axis=-1)

    spans: List[Tuple[str, float]] = []
    cs = ce = cent = None
    csc: List[float] = []

    for pid, sc, (st, en) in zip(pred_ids, pred_scores, enc.offsets):
        if st == en:
            continue
        lbl = ID2LABEL[int(pid)]
        if lbl.startswith("B-"):
            if cs is not None:
                spans.append((text[cs:ce].strip(), float(np.mean(csc))))
            cs, ce, cent, csc = int(st), int(en), lbl[2:], [float(sc)]
        elif lbl.startswith("I-") and cent == lbl[2:] and cs is not None:
            ce = int(en)
            csc.append(float(sc))
        else:
            if cs is not None:
                spans.append((text[cs:ce].strip(), float(np.mean(csc))))
                cs = ce = cent = None
                csc = []
    if cs is not None:
        spans.append((text[cs:ce].strip(), float(np.mean(csc))))

    return spans, round(latency_ms, 2)


def extract_short_clauses(ingredient_text: str) -> List[Tuple[str, float]]:
    """Fallback split strictly capped to short ingredient phrases (<= 45 chars, <= 5 words)."""
    clauses: List[Tuple[str, float]] = []
    for chunk in re.split(r"[,;\n]|\band\b", ingredient_text, flags=re.IGNORECASE):
        s = chunk.strip(" .:-•*")
        if not s:
            continue
        if len(s) > 45 or len(s.split()) > 5:
            continue
        if NON_INGREDIENT_LINE_RE.search(s):
            continue
        clauses.append((s, 0.85))
    return clauses


def analyze_label(raw_ocr_text: str, user_preferences: dict) -> dict:
    # 1. Extract nutrition facts from the FULL text before filtering
    nutr = parse_nutrition_per_100g(raw_ocr_text)

    # 2. Filter out non-ingredient sections (nutrition table, portion blurb, address, storage)
    ingredient_text = extract_ingredient_region(raw_ocr_text)

    # 3. Run ONNX NER + capped short clauses + FSSAI code expansion on cleaned ingredient text
    ner_spans, latency_ms = run_onnx_ner(ingredient_text)
    clause_spans = extract_short_clauses(ingredient_text)
    ins_spans = [(code, 0.96) for code in expand_fssai_grouped_codes(ingredient_text)]

    seen = set()
    ingredients_out = []
    user_alerts = []
    pref_map = {
        "avoid_added_sugar": "ADDED_SUGAR",
        "avoid_starch": "STARCH",
        "avoid_harmful_additives": "HARMFUL_ADDITIVE",
        "avoid_preservatives": "PRESERVATIVE",
        "avoid_refined_oil": "REFINED_OIL",
        "avoid_artificial_sweeteners": "ARTIFICIAL_SWEETENER",
    }
    allergens = [a.strip().lower() for a in user_preferences.get("allergens_to_avoid", []) if a.strip()]
    custom_avoid = [c.strip().lower() for c in user_preferences.get("custom_avoid_ingredients", []) if c.strip()]

    score = 100.0
    pos = 0

    for raw_span, m_conf in ner_spans + clause_spans + ins_spans:
        kb_key, f_conf = match_span_to_kb(raw_span)
        if kb_key is None or kb_key in seen:
            continue
        seen.add(kb_key)
        pos += 1
        pos_weight = 1.5 if pos <= 3 else (1.0 if pos <= 8 else 0.45)

        entry = KB[kb_key]
        tags, gi, risk, cname = entry["category_tags"], entry["glycemic_impact"], entry["risk_level"], entry["canonical_name"]
        blob = " ".join([kb_key] + entry.get("aliases", []) + [entry["explanation"].lower()])

        reasons = []
        for pk, tn in pref_map.items():
            if user_preferences.get(pk, False) and tn in tags:
                reasons.append(f"Matches {pk}")
        if user_preferences.get("avoid_high_glycemic", False) and gi == "HIGH":
            reasons.append("High glycemic impact")
        for al in allergens:
            if al in blob:
                reasons.append(f"Allergen conflict: {al}")
        for ci in custom_avoid:
            if ci in blob:
                reasons.append(f"Custom avoid: {ci}")

        violates = len(reasons) > 0
        if violates:
            user_alerts.append({
                "ingredient": cname,
                "reason": "; ".join(reasons),
                "severity": "HIGH" if (risk == "AVOID" or any("Allergen" in r for r in reasons)) else "MEDIUM",
            })

        ui_color = "RED" if (violates or risk == "AVOID") else ("YELLOW" if (risk == "CAUTION" or gi == "HIGH") else "GREEN")

        if violates:
            score -= 18 * pos_weight
        elif risk == "AVOID":
            score -= 12 * pos_weight
        elif risk == "CAUTION":
            score -= 4 * pos_weight
        if gi == "HIGH":
            score -= 3 * pos_weight

        ingredients_out.append({
            "position": pos,
            "position_weight": pos_weight,
            "raw_ocr_text": raw_span,
            "canonical_name": cname,
            "confidence": round(float(0.5 * m_conf + 0.5 * f_conf), 4),
            "ui_color": ui_color,
            "violates_user_preference": violates,
            "category_tags": tags,
            "glycemic_impact": gi,
            "risk_level": risk,
            "explanation": entry["explanation"],
        })

    if nutr["added_sugar_g"] is not None:
        score -= 15 if nutr["added_sugar_g"] > 15 else (7 if nutr["added_sugar_g"] > 5 else 0)
    elif nutr["total_sugar_g"] is not None and nutr["total_sugar_g"] > 22.5:
        score -= 12
    if nutr["saturated_fat_g"] is not None and nutr["saturated_fat_g"] > 10:
        score -= 10
    if nutr["sodium_mg"] is not None and nutr["sodium_mg"] > 600:
        score -= 10
    if nutr["fiber_g"] is not None and nutr["fiber_g"] >= 6:
        score += 6
    if nutr["protein_g"] is not None and nutr["protein_g"] >= 12:
        score += 5

    final_score = max(0, min(100, int(round(score))))
    verdict = "AVOID" if (final_score < 50 or len(user_alerts) >= 2) else ("CAUTION" if (final_score < 80 or len(user_alerts) == 1) else "SAFE")

    return {
        "scan_summary": {
            "overall_verdict": verdict,
            "compatibility_score": final_score,
            "matched_user_alerts_count": len(user_alerts),
            "total_ingredients_detected": len(ingredients_out),
            "onnx_latency_ms": latency_ms,
            "model_file_mb": round(ONNX_PATH.stat().st_size / (1024 * 1024), 2),
        },
        "filtered_ingredient_text": ingredient_text,
        "nutrition_facts": nutr,
        "user_alerts": user_alerts,
        "ingredients": ingredients_out,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EdgeIngredientAI v2 — Live ONNX Tester</title>
<style>
  * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #0f1117; color: #e6edf3; min-height: 100vh; }
  header { padding: 16px 24px; border-bottom: 1px solid #262c36; display: flex; justify-content: space-between; align-items: center; background: #161b22; }
  header h1 { margin: 0; font-size: 18px; font-weight: 700; }
  .pill { background: #1f2937; color: #7ee787; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid #2ea04355; }
  main { display: grid; grid-template-columns: 1fr 1.15fr; gap: 20px; padding: 20px 24px; max-width: 1400px; margin: 0 auto; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .panel { background: #161b22; border: 1px solid #262c36; border-radius: 14px; padding: 18px; }
  h2 { margin: 0 0 12px; font-size: 15px; color: #c9d1d9; }
  textarea { width: 100%; min-height: 170px; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 10px; padding: 12px; font-size: 13.5px; line-height: 1.5; resize: vertical; }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .presets button { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
  .presets button:hover { background: #30363d; }
  .prefs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 14px 0; font-size: 13px; }
  .prefs label { display: flex; align-items: center; gap: 8px; background: #0d1117; padding: 8px 10px; border-radius: 8px; border: 1px solid #262c36; cursor: pointer; }
  input[type="text"] { width: 100%; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 9px 11px; font-size: 13px; margin-bottom: 14px; }
  .run-btn { width: 100%; background: #238636; color: #fff; border: none; border-radius: 10px; padding: 12px; font-size: 15px; font-weight: 700; cursor: pointer; }
  .run-btn:hover { background: #2ea043; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab { padding: 7px 14px; border-radius: 8px; border: 1px solid #30363d; background: #0d1117; color: #8b949e; cursor: pointer; font-size: 13px; font-weight: 600; }
  .tab.active { background: #1f6feb; color: #fff; border-color: #1f6feb; }
  .score-box { display: flex; align-items: center; justify-content: space-between; background: #0d1117; border: 1px solid #262c36; border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }
  .score-num { font-size: 36px; font-weight: 800; line-height: 1; }
  .verdict { font-size: 13px; font-weight: 700; padding: 5px 12px; border-radius: 999px; }
  .v-AVOID { background: #da363333; color: #ff7b72; border: 1px solid #da3633; }
  .v-CAUTION { background: #d2992233; color: #f2cc60; border: 1px solid #d29922; }
  .v-SAFE { background: #23863633; color: #7ee787; border: 1px solid #2ea043; }
  .alerts { background: #da36331a; border: 1px solid #da363366; border-radius: 10px; padding: 10px 12px; margin-bottom: 14px; font-size: 12.5px; }
  .alerts li { margin: 4px 0; color: #ffa198; }
  .card { border-radius: 10px; padding: 11px 13px; margin-bottom: 9px; border-left: 4px solid; background: #0d1117; }
  .c-RED { border-color: #f85149; }
  .c-YELLOW { border-color: #e3b341; }
  .c-GREEN { border-color: #3fb950; }
  .card-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .cname { font-weight: 700; font-size: 14px; }
  .meta { font-size: 11.5px; color: #8b949e; margin-top: 3px; }
  .tag { display: inline-block; font-size: 10.5px; padding: 2px 7px; border-radius: 999px; background: #21262d; color: #c9d1d9; margin-right: 4px; margin-top: 5px; }
  .exp { font-size: 12.5px; color: #b1bac4; margin-top: 6px; line-height: 1.4; }
  pre { background: #0d1117; border: 1px solid #262c36; border-radius: 10px; padding: 14px; overflow: auto; max-height: 620px; font-size: 12px; color: #a5d6ff; margin: 0; }
</style>
</head>
<body>
<header>
  <h1>EdgeIngredientAI v2 — Local Mobile ONNX Tester</h1>
  <span class="pill">13.4 MB INT8 ONNX · Local CPU</span>
</header>
<main>
  <section class="panel">
    <h2>1. Paste Raw / Noisy Label Text</h2>
    <div class="presets">
      <button onclick="setPreset('noisy')">Noisy OCR Biscuit</button>
      <button onclick="setPreset('nutrichoice')">Digestive Biscuit + Nutrition</button>
      <button onclick="setPreset('maggi')">Noisy Maggi Back-of-Pack</button>
      <button onclick="setPreset('clean')">Clean Roasted Makhana</button>
    </div>
    <textarea id="ocrInput">Ingred1ents: Ref1ned Wheat FI0ur (Ma1da), Pa1m0lein 0i1, 5ugar, 1nvert 5yrup, M a1t0dextrin, 1N5 500(ii), 1N5 211, S0y Lec1thin (1N5 322), Artific1al Flav0urs, 1N5 102, Iod1zed 5a1t</textarea>

    <h2 style="margin-top:14px;">2. Dietary Guardrails</h2>
    <div class="prefs">
      <label><input type="checkbox" id="avoid_added_sugar" checked /> Avoid Added Sugar</label>
      <label><input type="checkbox" id="avoid_refined_oil" checked /> Avoid Refined Oil</label>
      <label><input type="checkbox" id="avoid_preservatives" checked /> Avoid Preservatives</label>
      <label><input type="checkbox" id="avoid_harmful_additives" checked /> Avoid Harmful Additives</label>
      <label><input type="checkbox" id="avoid_artificial_sweeteners" /> Avoid Artificial Sweeteners</label>
      <label><input type="checkbox" id="avoid_high_glycemic" checked /> Avoid High Glycemic</label>
    </div>
    <input type="text" id="allergens" placeholder="Allergens to avoid (comma-separated, e.g., soy, milk, wheat, peanuts)" value="soy" />
    <button class="run-btn" onclick="analyze()">Analyze Label with ONNX Model</button>
  </section>

  <section class="panel">
    <div class="tabs">
      <button class="tab active" id="tabUi" onclick="showTab('ui')">Mobile UI Preview</button>
      <button class="tab" id="tabJson" onclick="showTab('json')">Raw JSON Output</button>
    </div>
    <div id="uiView"><p style="color:#8b949e;font-size:13px;">Click <b>Analyze Label</b> to run your local 13.4 MB INT8 ONNX model.</p></div>
    <pre id="jsonView" style="display:none;"></pre>
  </section>
</main>
<script>
const PRESETS = {
  noisy: "Ingred1ents: Ref1ned Wheat FI0ur (Ma1da), Pa1m0lein 0i1, 5ugar, 1nvert 5yrup, M a1t0dextrin, 1N5 500(ii), 1N5 211, S0y Lec1thin (1N5 322), Artific1al Flav0urs, 1N5 102, Iod1zed 5a1t",
  nutrichoice: "Ingredients: Whole Wheat Flour (Atta) 49%, Edible Vegetable Oil (Palmolein), Refined Wheat Flour (Maida), Sugar, Invert Syrup, Maltodextrin, Raising Agents (500(ii), 503(ii)), Emulsifiers (322(i), 471, 472e), Iodized Salt, Nature-Identical Flavouring Substances. Nutrition per 100g: Protein 7.5g, Total Sugars 18.2g, Added Sugars 16.5g, Saturated Fat 9.8g, Dietary Fibre 6.1g, Sodium 420mg",
  maggi: "is Wheat ftour tkttal along with )er FSS: requkat,on\\nottesa ims With your Fat, c 'Le MAW Masata Taste, detivf is t taste you Love, with Atta.\\nIf a serve is 72.5 g NUTRITION. INFORMATION Energikcail -Protein [_g Carbohydrate [I] -Total Sugars ig) -Mded Sugars (g -Fiber igi Total Fat igI -Sat igillcititye Ts Fit !%: more thal Sodium*\\n91 8,5 0.15 11118 6.7 Q111 821.8 10% 31%\\nKNOW YOUR PORTION\\n+Pack contains 4 serves. I serve 725 g. Per serve contribution to RDA - 12% energy, E 2% added sugar, 10% total fat, 28% saturated fat, 5% trans fat and 41% sodium.\\nNESTLE COtinetAI a P.O. BAG NO. 2., Lic.N-8710-120-1-1000 NEW DELHI-110001 WECARECN.NESTLE1C0 1800 103 1947\\nSTO E IN A COOL, DRY & HYGIENIC P\\nBrand Owner: ®Registeryi Tratipmark ^.;. or Societe Des Produits Nestie\\n(Onion (0.3%), Corn oil), Colour 1150d1, Wheat gluten and keg",
  clean: "Ingredients: Popped Lotus Seeds (Makhana) 78%, Extra Virgin Olive Oil, Rock Salt, Black Pepper, Turmeric Powder, Cumin, Mint Leaves. Nutrition per 100g: Protein 9.5g, Dietary Fibre 7.2g, Total Sugars 0.8g, Sodium 290mg"
};
function setPreset(k) { document.getElementById('ocrInput').value = PRESETS[k]; analyze(); }
function showTab(t) {
  document.getElementById('uiView').style.display = t === 'ui' ? 'block' : 'none';
  document.getElementById('jsonView').style.display = t === 'json' ? 'block' : 'none';
  document.getElementById('tabUi').classList.toggle('active', t === 'ui');
  document.getElementById('tabJson').classList.toggle('active', t === 'json');
}
async function analyze() {
  const payload = {
    raw_ocr_text: document.getElementById('ocrInput').value,
    user_preferences: {
      avoid_added_sugar: document.getElementById('avoid_added_sugar').checked,
      avoid_refined_oil: document.getElementById('avoid_refined_oil').checked,
      avoid_preservatives: document.getElementById('avoid_preservatives').checked,
      avoid_harmful_additives: document.getElementById('avoid_harmful_additives').checked,
      avoid_artificial_sweeteners: document.getElementById('avoid_artificial_sweeteners').checked,
      avoid_high_glycemic: document.getElementById('avoid_high_glycemic').checked,
      allergens_to_avoid: document.getElementById('allergens').value.split(',').map(s => s.trim()).filter(Boolean),
      custom_avoid_ingredients: []
    }
  };
  const res = await fetch('/analyze', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  const data = await res.json();
  document.getElementById('jsonView').textContent = JSON.stringify(data, null, 2);

  const s = data.scan_summary;
  let html = `<div class="score-box">
    <div><div class="score-num">${s.compatibility_score}<span style="font-size:15px;color:#8b949e">/100</span></div>
    <div class="meta">${s.total_ingredients_detected} ingredients · ${s.matched_user_alerts_count} alerts · <b>${s.onnx_latency_ms} ms</b> on CPU</div></div>
    <span class="verdict v-${s.overall_verdict}">${s.overall_verdict}</span></div>`;

  if (data.user_alerts.length) {
    html += `<div class="alerts"><b>Dietary Conflicts (${data.user_alerts.length})</b><ul style="margin:6px 0 0 18px;padding:0;">` +
      data.user_alerts.map(a => `<li><b>${a.ingredient}</b>: ${a.reason}</li>`).join('') + `</ul></div>`;
  }
  html += data.ingredients.map(ing => `<div class="card c-${ing.ui_color}">
    <div class="card-top"><span class="cname">#${ing.position} ${ing.canonical_name}</span>
    <span class="meta">conf ${(ing.confidence*100).toFixed(1)}% · GI: ${ing.glycemic_impact} · ${ing.risk_level}</span></div>
    <div class="meta">OCR: <code>${ing.raw_ocr_text}</code></div>
    <div>${ing.category_tags.map(t => `<span class="tag">${t}</span>`).join('')}</div>
    <div class="exp">${ing.explanation}</div></div>`).join('');
  document.getElementById('uiView').innerHTML = html;
}
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path != "/analyze":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        result = analyze_label(body.get("raw_ocr_text", ""), body.get("user_preferences", {}))
        out = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    url = "http://127.0.0.1:8765"
    print(f"EdgeIngredientAI v2 Local UI running at {url}  (Press Ctrl+C to stop)")
    webbrowser.open(url)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()