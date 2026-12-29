"""محرك التعرف البصري على المنتجات (Computer Vision) لتطبيق راصد الكاشير الذكي.

يعتمد على OpenCV + NumPy ويعمل دون إنترنت 100%:
1. تطبيع الإضاءة (CLAHE في فضاء LAB) لتقليل أثر اختلاف الإضاءة والظلال.
2. قناع تركيز وسطي/حوافي لتخفيف أثر اختلاف خلفية الكاشير.
3. استخراج بصمات بصرية متعددة:
   - نقاط ORB المحلية (ثابتة ضد الدوران وتغيّر زاوية التصوير والحجم).
   - توزيع الألوان HSV (مع وزن أعلى للصبغة والتشبع لتقليل أثر الإضاءة) + إحصاءات LAB.
   - بصمة الحواف والتدرجات (Gradient Orientation / Aspect-aware edge profile).
   - معاملات الشكل (Hu Moments) والصلابة الهندسية ونسب الأبعاد.
4. قاعدة صارمة لمنع التخمين:
   - إذا كانت الثقة أقل من الحد الأدنى المعتمد → قرار "unknown" (غير مسجل).
   - إذا كان الفارق بين الأول والثاني أقل من هامش الغموض → قرار "ambiguous" (يتطلب تأكيد العامل).
   - لا يتم اختراع أي اسم أو سعر غير موجود فعليًا في قاعدة البيانات.
"""

from __future__ import annotations

import base64
import json
from typing import Any

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False
import numpy as np
from PIL import Image as _PILImage
import io as _io

PROCESS_SIZE = 320
ORB_FEATURES = 500


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """فك ترميز بايتات الصورة إلى مصفوفة OpenCV BGR."""
    if not raw_bytes:
        raise ValueError("ملف الصورة فارغ")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("تعذر قراءة الصورة — تأكد من أن الصيغة JPG أو PNG أو WebP")
    return img


def decode_base64_image(data_url_or_b64: str) -> bytes:
    """تحويل سلسلة Base64 أو Data URL إلى بايتات خام."""
    if not data_url_or_b64:
        raise ValueError("بيانات الصورة مفقودة")
    raw = data_url_or_b64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


def _resize_keep_aspect(img: np.ndarray, max_side: int = PROCESS_SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (max(int(w * scale), 16), max(int(h * scale), 16)), interpolation=cv2.INTER_AREA)
    return img


def _normalize_lighting(img_bgr: np.ndarray) -> np.ndarray:
    """تطبيع الإضاءة عبر CLAHE على قناة الإضاءة L في فضاء LAB."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    merged = cv2.merge((l_norm, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _foreground_center_mask(img_bgr: np.ndarray) -> np.ndarray:
    """عزل المنتج عن خلفية الطاولة باستخدام فرق اللون الإدراكي CIELAB + عتبة MAD تكيفية + إنقاذ الحواف المعدنية اللامعة."""
    h, w = img_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    ry, rx = h * 0.46, w * 0.46
    ellipse = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
    mask_ellipse = (ellipse.astype(np.uint8) * 255)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(4, int(min(h, w) * 0.07))
    border_samples = np.concatenate([
        lab[0:b, :].reshape(-1, 3),
        lab[-b:, :].reshape(-1, 3),
        lab[:, 0:b].reshape(-1, 3),
        lab[:, -b:].reshape(-1, 3),
    ], axis=0)
    bg_median = np.median(border_samples, axis=0)
    bg_border_dist = np.linalg.norm(border_samples - bg_median, axis=1)
    bg_mad = float(np.median(bg_border_dist))

    if bg_mad < 22.0:
        d_bg = np.linalg.norm(lab - bg_median, axis=2)
        thr = max(13.0, min(28.0, bg_mad * 2.8 + 8.0))
        fg_color = (d_bg > thr)

        # إنقاذ حواف الأواني والسكاكين اللامعة التي تعكس لون الطاولة
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        # إنقاذ حواف الأواني والسكاكين المعدنية الملاصقة للجسم فقط (دون تسريب حواف الخلفية)
        k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        fg_near = cv2.dilate((fg_color.astype(np.uint8)) * 255, k_near) > 0
        fg_edge = (gmag > 34.0) & fg_near

        fg_mask = ((fg_color | fg_edge).astype(np.uint8)) * 255
        # إزالة الضوضاء من الحواف الخارجية فقط
        fg_mask[:2, :] = 0; fg_mask[-2:, :] = 0; fg_mask[:, :2] = 0; fg_mask[:, -2:] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        fg_ratio = float(np.count_nonzero(fg_mask)) / float(h * w)
        if 0.025 <= fg_ratio <= 0.90:
            # الاحتفاظ بالأجزاء داخل الإطار الوسطي الموسّع أو كامل الجسم إذا كان رفيعًا مثل السكين
            combined = cv2.bitwise_and(fg_mask, mask_ellipse)
            if np.count_nonzero(combined) > (h * w * 0.02):
                return combined
            return fg_mask

    return mask_ellipse


def _extract_color_hist(img_bgr: np.ndarray, mask: np.ndarray) -> list[float]:
    """استخراج هيستوجرام لوني HSV (12×6×3) يركّز على الصبغة والتشبع لتقليل أثر الإضاءة."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [12, 6, 3], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1).flatten()
    return [round(float(x), 6) for x in hist]


def _extract_edge_orientation_hist(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    """استخراج توزيع اتجاهات الحواف (16 اتجاهًا) لتمييز الأشكال الهندسية للأواني."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang_folded = np.mod(ang, 180.0)
    weights = mag * (mask.astype(np.float32) / 255.0)
    hist, _ = np.histogram(ang_folded, bins=16, range=(0.0, 180.0), weights=weights)
    s = float(np.sum(hist))
    if s > 1e-6:
        hist = hist / s
    return [round(float(x), 6) for x in hist]


def _extract_shape_signature(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    """استخراج بصمة الشكل الهندسي (Hu Moments لوغاريتمية + نسب أبعاد)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [0.0] * 10
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < 50.0:
        return [0.0] * 10

    x, y, bw, bh = cv2.boundingRect(largest)
    aspect_ratio = float(bw) / max(float(bh), 1.0)
    extent = area / max(float(bw * bh), 1.0)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / max(hull_area, 1.0)

    moments = cv2.moments(largest)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = []
    for val in hu:
        if abs(val) > 1e-12:
            hu_log.append(float(-np.sign(val) * np.log10(abs(val))))
        else:
            hu_log.append(0.0)

    return [round(x, 5) for x in (hu_log + [aspect_ratio, extent, solidity])]


def _extract_orb(gray: np.ndarray, mask: np.ndarray) -> tuple[list[list[int]], int]:
    """استخراج واصفات ORB المحلية المقاومة للدوران وتغيّر الحجم."""
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES, scaleFactor=1.2, nlevels=8)
    kps, desc = orb.detectAndCompute(gray, mask)
    if desc is None or len(desc) == 0:
        kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(desc) == 0:
        return [], 0
    return desc.tolist(), len(kps)


def _extract_color_stats(img_bgr: np.ndarray, mask: np.ndarray) -> list[float]:
    """استخراج متوسط وانحراف الألوان في فضاء LAB داخل المنتج."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    mean, std = cv2.meanStdDev(lab, mask=mask)
    return [round(float(x), 4) for x in list(mean.flatten()) + list(std.flatten())]


def _extract_radial_profile(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    """ملف توزيع الكثافة/الحواف الشعاعي لتمييز الصحون والأكواب والقدور."""
    edges = cv2.Canny(gray, 50, 140)
    h, w = gray.shape[:2]
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.indices((h, w))
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = max(float(np.max(r[mask > 0])) if np.any(mask > 0) else min(h, w) / 2.0, 1.0)
    r_norm = np.clip(r / r_max, 0.0, 0.999)
    hist, _ = np.histogram(r_norm, bins=10, range=(0.0, 1.0), weights=(edges.astype(np.float32) * (mask > 0)))
    s = float(np.sum(hist))
    if s > 1e-6:
        hist = hist / s
    return [round(float(x), 6) for x in hist]


def extract_features_from_image(img_bgr: np.ndarray) -> dict[str, Any]:
    """استخراج البصمة البصرية الكاملة من صورة منتج."""
    resized = _resize_keep_aspect(img_bgr, PROCESS_SIZE)
    normalized = _normalize_lighting(resized)
    mask = _foreground_center_mask(normalized)
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)

    orb_desc, kp_count = _extract_orb(gray_blur, mask)
    color_hist = _extract_color_hist(normalized, mask)
    color_stats = _extract_color_stats(normalized, mask)
    edge_hist = _extract_edge_orientation_hist(gray_blur, mask)
    shape_sig = _extract_shape_signature(gray_blur, mask)
    radial = _extract_radial_profile(gray_blur, mask)

    return {
        "v": 2,
        "kp_count": kp_count,
        "orb": orb_desc,
        "color_hist": color_hist,
        "color_stats": color_stats,
        "edge_hist": edge_hist,
        "shape_sig": shape_sig,
        "radial": radial,
    }


def extract_features_from_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """استخراج البصمة البصرية مباشرة من بايتات الصورة."""
    img = decode_image_bytes(raw_bytes)
    return extract_features_from_image(img)


def serialize_features(features: dict[str, Any]) -> str:
    return json.dumps(features, separators=(",", ":"))


def deserialize_features(blob: str) -> dict[str, Any]:
    return json.loads(blob)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), 0.0, 1.0))


def _bhattacharyya_similarity(a: list[float], b: list[float]) -> float:
    va = np.clip(np.asarray(a, dtype=np.float32), 0.0, None)
    vb = np.clip(np.asarray(b, dtype=np.float32), 0.0, None)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    sa = float(np.sum(va))
    sb = float(np.sum(vb))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    va = va / sa
    vb = vb / sb
    # معامل باتاتشاريا: 1 للتماثل الكامل، 0 للاختلاف الكامل
    return float(np.clip(np.sum(np.sqrt(va * vb)), 0.0, 1.0))


def _compare_color_stats(a: list[float], b: list[float]) -> float:
    if len(a) != 6 or len(b) != 6:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    weights = np.array([0.35, 1.5, 1.5, 0.30, 0.65, 0.65], dtype=np.float32)
    dist = float(np.sqrt(np.sum(weights * ((va - vb) ** 2))))
    return float(np.exp(-dist / 42.0))


def _compare_shape(a: list[float], b: list[float]) -> float:
    if len(a) != 10 or len(b) != 10:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    hu_dist = float(np.mean(np.abs(va[:7] - vb[:7])))
    hu_score = float(np.exp(-hu_dist / 2.2))

    # وزن عالٍ لنسبة العرض/الارتفاع لتمييز القدور العريضة عن الملاعق الطويلة
    geom_weights = np.array([2.4, 1.1, 1.0], dtype=np.float32)
    geom_diff = np.abs(va[7:] - vb[7:])
    geom_dist = float(np.sum(geom_weights * geom_diff) / np.sum(geom_weights))
    geom_score = float(np.exp(-geom_dist / 0.36))

    return float(np.clip(0.42 * hu_score + 0.58 * geom_score, 0.0, 1.0))


def _compare_orb(desc_a: list[list[int]], desc_b: list[list[int]]) -> tuple[float, int]:
    if not desc_a or not desc_b:
        return 0.0, 0
    a = np.asarray(desc_a, dtype=np.uint8)
    b = np.asarray(desc_b, dtype=np.uint8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 32 or b.shape[1] != 32:
        return 0.0, 0
    if len(a) < 2 or len(b) < 2:
        return 0.0, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(a, b, k=2)

    good = 0
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.78 * n.distance:
                good += 1

    # دمج نسبة المطابقة مع عدد النقاط الجيدة الفعلية لمنع التطابقات الوهمية القليلة
    denom = max(min(len(a), len(b)), 12)
    ratio = good / float(denom)
    support = min(good / 8.0, 1.0)
    score = float(np.clip((ratio * 2.1) * (0.45 + 0.55 * support), 0.0, 1.0))
    return score, good


def compare_features(query: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
    """مقارنة بصمتين بصريتين وإرجاع درجات التفصيل والثقة الإجمالية."""
    orb_score, good_kp = _compare_orb(query.get("orb", []), ref.get("orb", []))
    color_hist_score = _bhattacharyya_similarity(query.get("color_hist", []), ref.get("color_hist", []))
    color_stats_score = _compare_color_stats(query.get("color_stats", []), ref.get("color_stats", []))
    color_score = 0.58 * color_hist_score + 0.42 * color_stats_score

    edge_score = _cosine_similarity(query.get("edge_hist", []), ref.get("edge_hist", []))
    radial_score = _cosine_similarity(query.get("radial", []), ref.get("radial", []))
    shape_geom_score = _compare_shape(query.get("shape_sig", []), ref.get("shape_sig", []))
    shape_score = 0.30 * edge_score + 0.32 * radial_score + 0.38 * shape_geom_score

    # تقييم ثقة اللون والشكل كقاعدة متوازنة + تعزيز من ORB عند توفر نقاط موثوقة
    base = 0.48 * color_score + 0.52 * shape_score

    q_len = len(query.get("orb", []))
    r_len = len(ref.get("orb", []))
    if q_len >= 12 and r_len >= 12:
        # للأواني الملساء (مثل البلاستيك) لا نُعاقب التطابق الواضح في اللون والشكل لقلّة النقاط
        w_orb = 0.26 if (good_kp >= 6 or base < 0.72) else 0.08
        total = (1.0 - w_orb) * base + w_orb * orb_score
        if good_kp >= 12:
            total = min(1.0, total + 0.08)
    else:
        total = base

    # عقوبة صارمة عند اختلاف اللون الواضح (لمنع الخلط بين صحن أبيض وصحن أزرق)
    if color_score < 0.38:
        total *= 0.62

    return {
        "score": round(float(np.clip(total, 0.0, 1.0)), 4),
        "orb_score": round(float(orb_score), 4),
        "color_score": round(float(color_score), 4),
        "shape_score": round(float(shape_score), 4),
        "good_matches": int(good_kp),
    }


def recognize_product(
    query_features: dict[str, Any],
    candidates: list[dict[str, Any]],
    min_confidence: float = 0.62,
    high_confidence: float = 0.78,
    ambiguity_margin: float = 0.08,
    top_k: int = 5,
) -> dict[str, Any]:
    """مطابقة صورة الكاشير مع صور جميع الأصناف النشطة في قاعدة البيانات."""
    if not candidates:
        return {
            "decision": "unknown",
            "auto_accept_allowed": False,
            "message": "قاعدة البيانات لا تحتوي على أصناف نشطة مصوّرة للمقارنة.",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "best_match": None,
            "top_matches": [],
            "thresholds": {
                "min_confidence": min_confidence,
                "high_confidence": high_confidence,
                "ambiguity_margin": ambiguity_margin,
            },
        }

    scored_products = []
    for prod in candidates:
        imgs = prod.get("images") or []
        if not imgs:
            continue

        angle_results = []
        best_detail = None
        best_img = None
        for im in imgs:
            feat = im.get("features")
            if isinstance(feat, str):
                feat = deserialize_features(feat)
            if not feat:
                continue
            detail = compare_features(query_features, feat)
            angle_results.append(detail["score"])
            if best_detail is None or detail["score"] > best_detail["score"]:
                best_detail = detail
                best_img = im

        if best_detail is None:
            continue

        sorted_scores = sorted(angle_results, reverse=True)
        if len(sorted_scores) >= 2:
            combined_score = 0.82 * sorted_scores[0] + 0.18 * sorted_scores[1]
        else:
            combined_score = sorted_scores[0]
        combined_score = round(float(np.clip(combined_score, 0.0, 1.0)), 4)

        scored_products.append({
            "product_id": prod["id"],
            "sku": prod["sku"],
            "barcode": prod["barcode"],
            "name": prod["name"],
            "price": prod["price"],
            "category_name": prod.get("category_name", ""),
            "confidence": combined_score,
            "confidence_pct": round(combined_score * 100, 1),
            "matched_angle": best_img.get("angle_label", "") if best_img else "",
            "matched_image_url": best_img.get("image_url", "") if best_img else "",
            "scores": {
                "orb": round(best_detail["orb_score"] * 100, 1),
                "color": round(best_detail["color_score"] * 100, 1),
                "shape": round(best_detail["shape_score"] * 100, 1),
                "good_keypoints": best_detail["good_matches"],
            },
            "angles_compared": len(angle_results),
        })

    scored_products.sort(key=lambda x: x["confidence"], reverse=True)
    top_matches = scored_products[:top_k]

    if not top_matches:
        return {
            "decision": "unknown",
            "auto_accept_allowed": False,
            "message": "لا توجد صور مرجعية محفوظة للأصناف النشطة للمقارنة.",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "best_match": None,
            "top_matches": [],
            "thresholds": {
                "min_confidence": min_confidence,
                "high_confidence": high_confidence,
                "ambiguity_margin": ambiguity_margin,
            },
        }

    best = top_matches[0]
    second = top_matches[1] if len(top_matches) > 1 else None
    margin = round(best["confidence"] - (second["confidence"] if second else 0.0), 4)

    if best["confidence"] < min_confidence:
        decision = "unknown"
        auto_accept = False
        message = (
            "المنتج غير مسجل أو درجة الثقة غير كافية. "
            "ممنوع اعتماد الاسم أو السعر تلقائيًا؛ يمكنك مراجعة أقرب المقترحات يدويًا أو إبلاغ المدير."
        )
    elif second is not None and margin < ambiguity_margin:
        decision = "ambiguous"
        auto_accept = False
        message = (
            "يوجد أكثر من صنف متشابه بدرجة قريبة جدًا. "
            "يرجى من الكاشير التحقق البصري واختيار الصنف الصحيح أو رفض المطابقة."
        )
    elif best["confidence"] >= high_confidence:
        decision = "matched"
        auto_accept = True
        message = "تطابق موثوق ومرتفع الثقة في قاعدة البيانات — يمكنك التأكيد والإضافة للقائمة."
    else:
        decision = "matched"
        auto_accept = False
        message = "تطابق متوسط إلى جيد — يرجى تأكيد العامل لصحة الصنف قبل إضافته."

    return {
        "decision": decision,
        "auto_accept_allowed": auto_accept,
        "message": message,
        "confidence": best["confidence"],
        "confidence_pct": best["confidence_pct"],
        "margin": margin,
        "best_match": best if decision != "unknown" else None,
        "top_matches": top_matches,
        "thresholds": {
            "min_confidence": min_confidence,
            "high_confidence": high_confidence,
            "ambiguity_margin": ambiguity_margin,
        },
    }


# ==================== PURE PILLOW + NUMPY FALLBACK (FOR ANDROID / TERMUX WITHOUT cv2) ====================
def _pil_rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    lin = np.where(arr > 0.04045, ((arr + 0.055) / 1.055) ** 2.4, arr / 12.92)
    x = (lin[..., 0] * 0.4124 + lin[..., 1] * 0.3576 + lin[..., 2] * 0.1805) / 0.95047
    y = (lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722) / 1.00000
    z = (lin[..., 0] * 0.0193 + lin[..., 1] * 0.1192 + lin[..., 2] * 0.9505) / 1.08883
    f = lambda t: np.where(t > 0.008856, np.cbrt(t), (7.787 * t) + 16.0 / 116.0)
    fx, fy, fz = f(x), f(y), f(z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def _pil_extract_features(raw_bytes: bytes) -> dict[str, Any]:
    S = 112
    im = _PILImage.open(_io.BytesIO(raw_bytes)).convert("RGB")
    w, h = im.size
    scale = S / max(w, h)
    nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
    rgb = np.array(im.resize((nw, nh), _PILImage.Resampling.BILINEAR))
    lab = _pil_rgb_to_lab(rgb)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    b = max(3, int(min(nw, nh) * 0.07))
    bmask = np.zeros((nh, nw), dtype=bool)
    bmask[:b, :] = True; bmask[-b:, :] = True; bmask[:, :b] = True; bmask[:, -b:] = True
    bg_px = lab[bmask]
    bg_lab = np.median(bg_px, axis=0)
    bg_mad = float(np.median(np.linalg.norm(bg_px - bg_lab, axis=-1)))
    thr = max(13.0, min(26.0, bg_mad * 2.8 + 8.0))
    d_bg = np.linalg.norm(lab - bg_lab, axis=-1)

    gx = np.zeros_like(luma); gy = np.zeros_like(luma)
    gx[:, 1:-1] = luma[:, 2:] - luma[:, :-2]
    gy[1:-1, :] = luma[2:, :] - luma[:-2, :]
    gmag = np.hypot(gx, gy)
    fg = (d_bg > thr) | (gmag > 26.0)
    fg[:2, :] = False; fg[-2:, :] = False; fg[:, :2] = False; fg[:, -2:] = False
    if fg.mean() < 0.02:
        fg = np.ones((nh, nw), dtype=bool)

    fg_lab = lab[fg]
    mean_lab = fg_lab.mean(axis=0).tolist()
    chroma = float(np.hypot(fg_lab[:, 1], fg_lab[:, 2]).mean())
    warm_ratio = float(((fg_lab[:, 1] > 4.0) & (fg_lab[:, 2] > 6.0)).mean())
    dark_ratio = float((fg_lab[:, 0] < 28.0).mean())

    ys, xs = np.where(fg)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bw = max(1, x1 - x0 + 1); bh = max(1, y1 - y0 + 1)

    # Edge orientation histogram (16 bins)
    ang = np.mod(np.arctan2(gy, gx) * (180.0 / np.pi), 180.0)
    eh, _ = np.histogram(ang[fg], bins=16, range=(0.0, 180.0), weights=gmag[fg])
    eh_s = float(eh.sum()) or 1.0
    eh = (eh / eh_s).tolist()

    # HSV histograms
    hsv_arr = np.array(im.resize((nw, nh), _PILImage.Resampling.BILINEAR).convert("HSV"))
    hh, _ = np.histogram(hsv_arr[..., 0][fg], bins=12, range=(0, 256))
    sh, _ = np.histogram(hsv_arr[..., 1][fg], bins=6, range=(0, 256))
    vh, _ = np.histogram(hsv_arr[..., 2][fg], bins=6, range=(0, 256))
    h_norm = lambda a: [round(float(x) / (float(a.sum()) or 1.0), 6) for x in a]

    return {
        "backend": "pil_numpy_fg",
        "lab": [round(float(v), 3) for v in mean_lab],
        "chroma": round(chroma, 3),
        "warm_ratio": round(warm_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "aspect": round(float(bw / bh), 4),
        "hue_hist": h_norm(hh),
        "sat_hist": h_norm(sh),
        "val_hist": h_norm(vh),
        "edge_hist": [round(float(x), 6) for x in eh],
    }


def _pil_compare(q: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    import math
    if "lab" not in q or "lab" not in r:
        return {"score": 0.0, "color": 0.0, "shape": 0.0, "orb": 0.0, "good_keypoints": 0}
    dE = math.sqrt(sum((a - b) ** 2 for a, b in zip(q["lab"], r["lab"])))
    c_sim = math.exp(-dE / 24.0)
    w_diff = abs(float(q.get("warm_ratio", 0.0)) - float(r.get("warm_ratio", 0.0)))
    c_diff = abs(float(q.get("chroma", 0.0)) - float(r.get("chroma", 0.0)))
    d_diff = abs(float(q.get("dark_ratio", 0.0)) - float(r.get("dark_ratio", 0.0)))
    bh = lambda a, b: sum(math.sqrt(max(0.0, x * y)) for x, y in zip(a, b))
    hue_s = bh(q.get("hue_hist", []), r.get("hue_hist", []))
    sat_s = bh(q.get("sat_hist", []), r.get("sat_hist", []))
    val_s = bh(q.get("val_hist", []), r.get("val_hist", []))
    edge_s = bh(q.get("edge_hist", []), r.get("edge_hist", []))
    warm_s = math.exp(-w_diff / 0.14)
    chr_s = math.exp(-c_diff / 14.0)
    tone_s = math.exp(-d_diff / 0.28)
    score = c_sim * 0.24 + warm_s * 0.20 + chr_s * 0.10 + tone_s * 0.08 + hue_s * 0.12 + sat_s * 0.06 + val_s * 0.06 + edge_s * 0.14
    if dE > 20:
        score *= 0.60
    elif dE > 12:
        score *= 0.80
    if w_diff > 0.25:
        score *= 0.72
    return {
        "score": round(min(0.99, max(0.0, score)), 4),
        "color": round(c_sim, 4),
        "shape": round(edge_s, 4),
        "orb": 0.0,
        "good_keypoints": 0,
    }


_orig_extract_bytes = extract_features_from_bytes
_orig_compare_features = compare_features


def extract_features_from_bytes(raw_bytes: bytes) -> dict[str, Any]:
    if _HAS_CV2:
        return _orig_extract_bytes(raw_bytes)
    return _pil_extract_features(raw_bytes)


def compare_features(query: dict[str, Any], ref: dict[str, Any]) -> Any:
    if _HAS_CV2 and query.get("backend") != "pil_numpy_fg" and ref.get("backend") != "pil_numpy_fg":
        return _orig_compare_features(query, ref)
    return _pil_compare(query, ref)
