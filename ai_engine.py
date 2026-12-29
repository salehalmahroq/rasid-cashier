"""
محرك الذكاء الاصطناعي المجاني (اختياري) لتطبيق راصد الكاشير الذكي
- يعتمد على MobileNetV3-Small (PyTorch/TorchVision) — مجاني 100% بدون أي مفتاح API أو اشتراك.
- يعمل محليًا على الكمبيوتر أو على خادم مجاني (مثل Hugging Face Spaces أو Render).
- إذا لم تكن مكتبات torch/torchvision مثبتة، يتحول تلقائيًا إلى محرك OpenCV المطوّر (cv_engine.py).
"""
from __future__ import annotations
import io
import math
from typing import Any

from PIL import Image
import numpy as np

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as T
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

import cv_engine

_MODEL = None
_TRANSFORM = None


def is_deep_ai_available() -> bool:
    return _HAS_TORCH


def _load_mobilenet():
    global _MODEL, _TRANSFORM
    if not _HAS_TORCH:
        return None, None
    if _MODEL is None:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        base = models.mobilenet_v3_small(weights=weights)
        # إزالة طبقة التصنيف لاستخدام متجه الخصائص البصرية (576 بُعد)
        base.classifier = torch.nn.Identity()
        base.eval()
        _MODEL = base
        _TRANSFORM = weights.transforms()
    return _MODEL, _TRANSFORM


def extract_ai_embedding(raw_bytes: bytes) -> dict[str, Any]:
    """استخراج متجه ذكاء اصطناعي عميق + خصائص OpenCV الاحتياطية."""
    cv_feat = cv_engine.extract_features_from_bytes(raw_bytes)
    model, transform = _load_mobilenet()
    if model is None:
        return {"engine": "opencv_fg", "embedding": None, "cv": cv_feat}

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    vec = (vec / norm).tolist()
    return {"engine": "mobilenet_v3_small", "embedding": [round(x, 6) for x in vec], "cv": cv_feat}


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(0.0, min(1.0, dot / (na * nb)))


def compare_ai_features(query: dict[str, Any], ref: dict[str, Any]) -> float:
    """دمج ذكاء MobileNetV3 العميق مع عزل الخلفية والألوان في OpenCV."""
    cv_score = cv_engine.compare_features(query["cv"], ref["cv"])
    if isinstance(cv_score, dict):
        cv_score = float(cv_score.get("score", 0.0))

    emb_q = query.get("embedding")
    emb_r = ref.get("embedding")
    if emb_q and emb_r:
        ai_sim = cosine_sim(emb_q, emb_r)
        return round(ai_sim * 0.65 + cv_score * 0.35, 4)
    return round(cv_score, 4)


def _unwrap(blob_or_dict: Any) -> dict[str, Any]:
    """يدعم الميزات القديمة (OpenCV فقط) والجديدة (MobileNetV3 + OpenCV) بسلاسة."""
    if isinstance(blob_or_dict, str):
        data = cv_engine.deserialize_features(blob_or_dict)
    else:
        data = blob_or_dict or {}
    if isinstance(data, dict) and "cv" in data:
        return data
    return {"engine": "opencv_fg", "embedding": None, "cv": data}


def recognize_with_ai(
    query_features: dict[str, Any],
    candidates: list[dict[str, Any]],
    min_confidence: float = 0.62,
    high_confidence: float = 0.78,
    ambiguity_margin: float = 0.08,
) -> dict[str, Any]:
    """
    تشغيل المطابقة المباشرة بدمج MobileNetV3 (عند توفر torch) مع عزل الخلفية في OpenCV.
    يدعم هيكل مرشحي Database.get_recognition_candidates (منتج -> صور متعددة).
    """
    q_wrap = _unwrap(query_features)
    q_cv = q_wrap["cv"]
    q_emb = q_wrap.get("embedding")

    # في حالة عدم توفر torch، نستخدم cv_engine.recognize_product مباشرة بعد فك غلاف الميزات
    used_deep_ai = False
    if not q_emb:
        unwrapped_cands = []
        for prod in candidates:
            new_imgs = []
            for im in (prod.get("images") or []):
                raw_f = im.get("features") or im.get("feature_blob") or "{}"
                u = _unwrap(raw_f)
                new_imgs.append({
                    **im,
                    "features": u["cv"],
                    "feature_blob": cv_engine.serialize_features(u["cv"]),
                })
            unwrapped_cands.append({**prod, "images": new_imgs})
        res = cv_engine.recognize_product(
            q_cv,
            unwrapped_cands,
            min_confidence=min_confidence,
            high_confidence=high_confidence,
            ambiguity_margin=ambiguity_margin,
        )
        res["engine"] = "opencv_fg"
        return res

    # عند تفعيل MobileNetV3: ندمج 65% ذكاء اصطناعي عميق + 35% عزل الخلفية والألوان في OpenCV
    ranked = []
    for prod in candidates:
        imgs = prod.get("images") or []
        if not imgs:
            continue
        best_score = -1.0
        best_meta = None
        for im in imgs:
            raw_f = im.get("features") or im.get("feature_blob") or "{}"
            r_wrap = _unwrap(raw_f)
            cv_res = cv_engine.compare_features(q_cv, r_wrap["cv"])
            cv_score = float(cv_res.get("score", 0.0)) if isinstance(cv_res, dict) else float(cv_res)
            r_emb = r_wrap.get("embedding")
            if r_emb:
                ai_sim = cosine_sim(q_emb, r_emb)
                score = ai_sim * 0.65 + cv_score * 0.35
                used_deep_ai = True
                scores_out = {
                    "ai_embedding": round(ai_sim * 100.0, 1),
                    "cv_combined": round(cv_score * 100.0, 1),
                }
            else:
                score = cv_score
                scores_out = {"cv_combined": round(cv_score * 100.0, 1)}
            if score > best_score:
                best_score = score
                best_meta = (im, scores_out)

        if best_meta:
            im, scores_out = best_meta
            ranked.append({
                "product_id": int(prod["id"]),
                "sku": prod.get("sku", ""),
                "barcode": prod.get("barcode", ""),
                "name": prod.get("name", ""),
                "price": float(prod.get("price", 0.0)),
                "category_name": prod.get("category_name", "غير مصنف"),
                "confidence": round(best_score, 4),
                "confidence_pct": round(best_score * 100.0, 1),
                "matched_angle": im.get("angle_label", "أمامي"),
                "matched_image_url": f"/api/images/{im['filename']}" if im.get("filename") else "",
                "scores": scores_out,
                "angles_compared": len(imgs),
            })

    ranked.sort(key=lambda x: x["confidence"], reverse=True)
    best = ranked[0] if ranked else None
    second = ranked[1] if len(ranked) > 1 else None
    conf = best["confidence"] if best else 0.0
    margin = (conf - second["confidence"]) if (best and second) else (conf if best else 0.0)

    if not best or conf < min_confidence:
        decision, auto_ok, best_out = "unknown", False, None
        msg = "لم يتم العثور على تطابق موثوق. ممنوع تسجيل سعر صنف دون تأكيد."
    elif conf >= high_confidence and margin >= ambiguity_margin:
        decision, auto_ok, best_out = "matched", True, best
        msg = "تطابق موثوق — يمكن تأكيد الصنف."
    else:
        decision, auto_ok, best_out = "ambiguous", False, best
        msg = "يوجد أكثر من صنف متشابه بدرجة قريبة جدًا. يرجى من الكاشير التحقق البصري واختيار الصنف الصحيح أو رفض المطابقة."

    return {
        "decision": decision,
        "auto_accept_allowed": auto_ok,
        "message": msg,
        "confidence": round(conf, 4),
        "confidence_pct": round(conf * 100.0, 1),
        "margin": round(margin, 4),
        "best_match": best_out,
        "top_matches": ranked[:5],
        "engine": "mobilenet_v3_small+opencv_fg" if used_deep_ai else "opencv_fg",
        "thresholds": {
            "min_confidence": min_confidence,
            "high_confidence": high_confidence,
            "ambiguity_margin": ambiguity_margin,
        },
    }
