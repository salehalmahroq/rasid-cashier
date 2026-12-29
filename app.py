"""خادم تطبيق راصد الكاشير الذكي (يعمل محليًا ودون إنترنت 100%).

لا يتطلب Flask أو أي إطار خادم خارجي؛ يعتمد على المكتبة القياسية في Python
مع OpenCV و NumPy و Pillow فقط.
"""

from __future__ import annotations

import base64
import json
import zipfile
import csv
import io
import base64
import mimetypes
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import barcode_engine
import config
import cv_engine
import ai_engine
from database import Database

DB: Database | None = None


def get_db() -> Database:
    global DB
    if DB is None:
        config.ensure_dirs()
        DB = Database()
    return DB


class RasidHandler(BaseHTTPRequestHandler):
    server_version = "RasidCashier/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # سجل مختصر وواضح
        sys.stderr.write(f"[Rasid] {self.address_string()} - {fmt % args}\n")

    # ---------- أدوات مساعدة ----------

    def _send_bytes(
        self,
        data: bytes,
        status: int = 200,
        content_type: str = "application/octet-stream",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        try:
            self.end_headers()
            if data:
                self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, status=status, content_type="application/json; charset=utf-8")

    def _send_error(self, message: str, status: int = 400) -> None:
        self._send_json({"ok": False, "error": message}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > config.MAX_IMAGE_BYTES * 3:
            raise ValueError("حجم الطلب يتجاوز الحد المسموح")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _get_token(self) -> str:
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        qs = parse_qs(urlparse(self.path).query)
        if "token" in qs and qs["token"]:
            return qs["token"][0]
        return ""

    def _require_auth(self, admin_only: bool = False) -> dict[str, Any] | None:
        user = get_db().get_session_user(self._get_token())
        if not user:
            self._send_error("يرجى تسجيل الدخول أولاً", status=HTTPStatus.UNAUTHORIZED)
            return None
        if admin_only and user["role"] != "admin":
            self._send_error("هذه العملية مخصصة للمدير فقط — غير مصرح للعامل بتنفيذها", status=HTTPStatus.FORBIDDEN)
            return None
        return user

    # ---------- توجيه GET ----------

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        try:
            # 1) فحص الحالة العامة
            if path == "/api/health":
                self._send_json({
                    "ok": True,
                    "app": "راصد الكاشير الذكي",
                    "offline_ready": True,
                    "cv_engine": "OpenCV ORB + LAB/HSV + Shape",
                    "barcode_standard": "Code 128 Set B",
                })
                return

            # 2) الملفات الثابتة للواجهة
            if path == "/favicon.ico":
                self._send_bytes(b"", status=204, content_type="image/x-icon")
                return
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return

            # 3) عرض صور الأصناف
            if path == "/api/system/ai_status":
                deep_ok = ai_engine.is_deep_ai_available()
                self._send_json({
                    "ok": True,
                    "deep_ai_available": deep_ok,
                    "active_engine": "mobilenet_v3_small+opencv_fg" if deep_ok else "opencv_fg",
                    "embedding_dim": 576 if deep_ok else 0,
                })
                return

            if path.startswith("/api/images/"):
                fname = Path(path[len("/api/images/"):]).name
                fpath = get_db().images_dir / fname
                if not fpath.is_file():
                    self._send_error("الصورة غير موجودة", status=404)
                    return
                mime, _ = mimetypes.guess_type(str(fpath))
                self._send_bytes(fpath.read_bytes(), content_type=mime or "image/jpeg")
                return

            # 4) توليد باركود Code 128 (SVG أو PNG) دون إنترنت
            if path.startswith("/api/barcode/"):
                code = path[len("/api/barcode/"):].strip()
                fmt = (qs.get("format", ["svg"])[0] or "svg").lower()
                label = qs.get("label", [""])[0]
                if fmt == "png":
                    png_bytes = barcode_engine.generate_barcode_png(code)
                    self._send_bytes(png_bytes, content_type="image/png")
                else:
                    svg_str = barcode_engine.generate_barcode_svg(code, label=label)
                    self._send_bytes(svg_str.encode("utf-8"), content_type="image/svg+xml; charset=utf-8")
                return

            # 5) بيانات المستخدم الحالي
            if path == "/api/auth/me":
                user = self._require_auth()
                if not user:
                    return
                self._send_json({"ok": True, "user": user, "settings": get_db().get_settings()})
                return

            # 6) الإعدادات
            if path == "/api/settings":
                user = self._require_auth()
                if not user:
                    return
                self._send_json({"ok": True, "settings": get_db().get_settings()})
                return

            # 7) الأقسام
            if path == "/api/categories":
                user = self._require_auth()
                if not user:
                    return
                self._send_json({"ok": True, "categories": get_db().list_categories()})
                return

            # 8) الأصناف (بحث + تصفية)
            if path == "/api/products":
                user = self._require_auth()
                if not user:
                    return
                search = qs.get("search", [""])[0]
                status = qs.get("status", [""])[0]
                cat_raw = qs.get("category_id", [""])[0]
                cat_id = int(cat_raw) if cat_raw.isdigit() else None
                # العامل يرى الأصناف النشطة فقط افتراضيًا ما لم يطلب المدير الكل
                if user["role"] != "admin":
                    status = "active"
                items = get_db().list_products(search=search, category_id=cat_id, status=status)
                self._send_json({"ok": True, "products": items})
                return

            # 9) البحث السريع بالباركود أو رقم الصنف الداخلي
            if path.startswith("/api/products/lookup/"):
                user = self._require_auth()
                if not user:
                    return
                code = path[len("/api/products/lookup/"):].strip()
                prod = get_db().find_by_barcode_or_sku(code)
                if not prod:
                    self._send_error("لم يُعثر على صنف بهذا الباركود أو الرقم الداخلي", status=404)
                    return
                if user["role"] != "admin" and prod["status"] != "active":
                    self._send_error("هذا الصنف موقوف حاليًا", status=404)
                    return
                self._send_json({"ok": True, "product": prod})
                return

            # 10) تفاصيل صنف محدد
            if path.startswith("/api/products/") and path.count("/") == 3:
                user = self._require_auth()
                if not user:
                    return
                pid_str = path.split("/")[3]
                if not pid_str.isdigit():
                    self._send_error("رقم الصنف غير صالح", status=400)
                    return
                prod = get_db().get_product(int(pid_str))
                if not prod:
                    self._send_error("الصنف غير موجود", status=404)
                    return
                self._send_json({"ok": True, "product": prod})
                return

            # 11) إحصائيات لوحة المدير
            if path == "/api/admin/stats":
                if not self._require_auth(admin_only=True):
                    return
                self._send_json({
                    "ok": True,
                    "stats": get_db().get_dashboard_stats(),
                    "sales": get_db().list_sales(limit=25),
                })
                return

            # 12) سجل تعديلات الأسعار (للمدير فقط)
            if path == "/api/admin/price-history":
                if not self._require_auth(admin_only=True):
                    return
                pid_raw = qs.get("product_id", [""])[0]
                pid = int(pid_raw) if pid_raw.isdigit() else None
                self._send_json({"ok": True, "history": get_db().get_price_history(product_id=pid)})
                return

            # 13) تصدير CSV / JSON (للمدير فقط)
            if path == "/api/admin/export/csv":
                if not self._require_auth(admin_only=True):
                    return
                csv_text = get_db().export_products_csv()
                self._send_bytes(
                    csv_text.encode("utf-8"),
                    content_type="text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="rasid_products.csv"'},
                )
                return

            if path == "/api/admin/export/json":
                if not self._require_auth(admin_only=True):
                    return
                data = json.dumps(get_db().export_products_json(), ensure_ascii=False, indent=2).encode("utf-8")
                self._send_bytes(
                    data,
                    content_type="application/json; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="rasid_products.json"'},
                )
                return

            # 14) تنزيل نسخة احتياطية كاملة ZIP (للمدير فقط)
            if path == "/api/admin/backup":
                if not self._require_auth(admin_only=True):
                    return
                zip_path = get_db().create_backup_zip()
                self._send_bytes(
                    zip_path.read_bytes(),
                    content_type="application/zip",
                    extra_headers={"Content-Disposition": f'attachment; filename="{zip_path.name}"'},
                )
                return

            self._send_error("المسار غير موجود", status=404)
        except ValueError as exc:
            self._send_error(str(exc), status=400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as exc:
            self._send_error(f"خطأ داخلي في الخادم: {exc}", status=500)

    # ---------- توجيه POST ----------

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            # تسجيل الدخول
            if path == "/api/auth/login":
                body = self._read_json_body()
                username = str(body.get("username", ""))
                password = str(body.get("password", ""))
                res = get_db().authenticate(username, password)
                if not res:
                    self._send_error("اسم المستخدم أو كلمة المرور غير صحيحة", status=401)
                    return
                self._send_json({"ok": True, **res, "settings": get_db().get_settings()})
                return

            # تسجيل الخروج
            if path == "/api/auth/logout":
                tok = self._get_token()
                if tok:
                    get_db().logout(tok)
                self._send_json({"ok": True})
                return

            # تغيير كلمة المرور
            if path == "/api/auth/change-password":
                user = self._require_auth()
                if not user:
                    return
                body = self._read_json_body()
                ok = get_db().change_password(
                    user["id"],
                    str(body.get("old_password", "")),
                    str(body.get("new_password", "")),
                )
                if not ok:
                    self._send_error("كلمة المرور الحالية غير صحيحة", status=400)
                    return
                self._send_json({"ok": True, "message": "تم تحديث كلمة المرور بنجاح"})
                return

            # التعرف البصري على صورة الكاشير
            if path == "/api/recognize":
                user = self._require_auth()
                if not user:
                    return
                body = self._read_json_body()
                img_b64 = str(body.get("image", ""))
                raw_bytes = cv_engine.decode_base64_image(img_b64)
                if len(raw_bytes) > config.MAX_IMAGE_BYTES:
                    self._send_error("حجم الصورة كبير جدًا", status=400)
                    return
                q_features = ai_engine.extract_ai_embedding(raw_bytes)
                db = get_db()
                settings = db.get_settings()
                candidates = db.get_recognition_candidates()
                result = ai_engine.recognize_with_ai(
                    q_features,
                    candidates,
                    min_confidence=settings["min_confidence"],
                    high_confidence=settings["high_confidence"],
                    ambiguity_margin=settings["ambiguity_margin"],
                )
                matched_id = result["best_match"]["product_id"] if result.get("best_match") else None
                db.log_recognition(user["username"], result["decision"], matched_id, result["confidence_pct"])
                self._send_json({"ok": True, **result})
                return

            # إنشاء فاتورة بيع (تأكيد قائمة الكاشير)
            if path == "/api/sales":
                user = self._require_auth()
                if not user:
                    return
                body = self._read_json_body()
                sale = get_db().create_sale(user["username"], body.get("items", []))
                self._send_json({"ok": True, "sale": sale}, status=201)
                return

            # إضافة صنف جديد (للمدير فقط)
            if path == "/api/products":
                if not self._require_auth(admin_only=True):
                    return
                body = self._read_json_body()
                prod = get_db().create_product(
                    name=str(body.get("name", "")),
                    price=float(body.get("price", 0)),
                    category_id=int(body["category_id"]) if body.get("category_id") else None,
                    category_name=body.get("category_name"),
                    sku=body.get("sku"),
                    barcode=body.get("barcode"),
                    description=str(body.get("description", "")),
                    status=str(body.get("status", "active")),
                )
                # إضافة صور متعددة مرفقة مباشرة إن وُجدت
                photos = body.get("images") or []
                for ph in photos:
                    raw = cv_engine.decode_base64_image(str(ph.get("image", "")))
                    feat = ai_engine.extract_ai_embedding(raw)
                    get_db().add_product_image(
                        prod["id"],
                        raw,
                        str(ph.get("angle_label", "أمامي")),
                        cv_engine.serialize_features(feat),
                    )
                prod = get_db().get_product(prod["id"])
                self._send_json({"ok": True, "product": prod}, status=201)
                return

            # إضافة صورة زاوية جديدة لصنف قائم (للمدير فقط)
            if path.startswith("/api/products/") and path.endswith("/images"):
                if not self._require_auth(admin_only=True):
                    return
                parts = path.split("/")
                if len(parts) != 5 or not parts[3].isdigit():
                    self._send_error("رقم الصنف غير صالح", status=400)
                    return
                pid = int(parts[3])
                body = self._read_json_body()
                raw = cv_engine.decode_base64_image(str(body.get("image", "")))
                if len(raw) > config.MAX_IMAGE_BYTES:
                    self._send_error("حجم الصورة يتجاوز الحد المسموح", status=400)
                    return
                feat = ai_engine.extract_ai_embedding(raw)
                im = get_db().add_product_image(
                    pid,
                    raw,
                    str(body.get("angle_label", "أمامي")),
                    cv_engine.serialize_features(feat),
                )
                self._send_json({"ok": True, "image": im}, status=201)
                return


            # استيراد جماعي لمئات الأصناف وصورها عبر ملف ZIP (للمدير فقط)
            if path == "/api/admin/bulk_import":
                if not self._require_auth(admin_only=True):
                    return
                body = self._read_json_body()
                zip_b64 = str(body.get("zip_base64", ""))
                if "," in zip_b64 and zip_b64.startswith("data:"):
                    zip_b64 = zip_b64.split(",", 1)[1]
                try:
                    zip_bytes = base64.b64decode(zip_b64)
                except Exception:
                    self._send_error("بيانات ملف ZIP غير صالحة", status=400)
                    return

                db = get_db()
                created_products = 0
                images_added = 0
                skipped = 0
                errors: list[str] = []
                manifest: dict[str, dict[str, str]] = {}

                try:
                    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                        names = zf.namelist()
                        # قراءة manifest.csv إن وُجد (sku,name,price,category,description)
                        for mname in names:
                            if Path(mname).name.lower() == "manifest.csv":
                                text = zf.read(mname).decode("utf-8-sig", errors="replace")
                                for row in csv.DictReader(io.StringIO(text)):
                                    sku_key = (row.get("sku") or row.get("SKU") or "").strip().upper()
                                    if sku_key:
                                        manifest[sku_key] = row
                                break

                        for fname in names:
                            p = Path(fname)
                            if fname.endswith("/") or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                                continue
                            if "__MACOSX" in p.parts:
                                continue
                            try:
                                # تحديد رقم الصنف من اسم المجلد أو من اسم الملف (SKU_angle.jpg)
                                if len(p.parts) >= 2 and p.parts[-2] not in ("images", "photos", "."):
                                    sku = p.parts[-2].strip().upper()
                                    angle_label = p.stem.strip() or "أمامي"
                                else:
                                    stem = p.stem.strip()
                                    if "_" in stem:
                                        sku_part, angle_label = stem.split("_", 1)
                                    else:
                                        sku_part, angle_label = stem, "أمامي"
                                    sku = sku_part.strip().upper()

                                if not sku:
                                    skipped += 1
                                    continue

                                raw_img = zf.read(fname)
                                if len(raw_img) > config.MAX_IMAGE_BYTES:
                                    errors.append(f"{fname}: الحجم أكبر من المسموح")
                                    continue

                                prod = db.find_by_barcode_or_sku(sku)
                                if not prod:
                                    meta = manifest.get(sku, {})
                                    prod = db.create_product(
                                        name=(meta.get("name") or f"صنف {sku}").strip(),
                                        price=float(meta.get("price") or 0.0),
                                        category_name=(meta.get("category") or None),
                                        sku=sku,
                                        barcode=sku,
                                        description=(meta.get("description") or "").strip(),
                                        status="active",
                                    )
                                    created_products += 1

                                feat = ai_engine.extract_ai_embedding(raw_img)
                                db.add_product_image(
                                    prod["id"],
                                    raw_img,
                                    angle_label,
                                    cv_engine.serialize_features(feat),
                                    ext=p.suffix.lower(),
                                )
                                images_added += 1
                            except Exception as exc:
                                errors.append(f"{fname}: {exc}")
                except zipfile.BadZipFile:
                    self._send_error("الملف المرفوع ليس أرشيف ZIP صالحًا", status=400)
                    return

                self._send_json({
                    "ok": True,
                    "created_products": created_products,
                    "images_added": images_added,
                    "skipped": skipped,
                    "errors": errors,
                    "active_engine": "mobilenet_v3_small+opencv_fg" if ai_engine.is_deep_ai_available() else "opencv_fg",
                }, status=201)
                return

            # استيراد CSV (للمدير فقط)
            if path == "/api/admin/import/csv":
                if not self._require_auth(admin_only=True):
                    return
                body = self._read_json_body()
                res = get_db().import_products_csv(str(body.get("csv_text", "")))
                self._send_json({"ok": True, **res})
                return

            # استعادة نسخة احتياطية ZIP (للمدير فقط)
            if path == "/api/admin/restore":
                if not self._require_auth(admin_only=True):
                    return
                body = self._read_json_body()
                b64 = str(body.get("backup_zip_b64", ""))
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                res = get_db().restore_backup_zip(raw)
                self._send_json({"ok": True, **res})
                return

            self._send_error("المسار غير موجود", status=404)
        except ValueError as exc:
            self._send_error(str(exc), status=400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as exc:
            self._send_error(f"خطأ داخلي في الخادم: {exc}", status=500)

    # ---------- توجيه PUT ----------

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            # تعديل صنف/سعر (للمدير فقط)
            if path.startswith("/api/products/") and path.count("/") == 3:
                user = self._require_auth(admin_only=True)
                if not user:
                    return
                pid_str = path.split("/")[3]
                if not pid_str.isdigit():
                    self._send_error("رقم الصنف غير صالح", status=400)
                    return
                body = self._read_json_body()
                prod = get_db().update_product(
                    int(pid_str),
                    body,
                    changed_by=user["username"],
                    price_reason=str(body.get("reason", "تعديل من لوحة المدير")),
                )
                self._send_json({"ok": True, "product": prod})
                return

            # تعديل الإعدادات (للمدير فقط)
            if path == "/api/settings":
                if not self._require_auth(admin_only=True):
                    return
                body = self._read_json_body()
                settings = get_db().update_settings(body)
                self._send_json({"ok": True, "settings": settings})
                return

            self._send_error("المسار غير موجود", status=404)
        except ValueError as exc:
            self._send_error(str(exc), status=400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as exc:
            self._send_error(f"خطأ داخلي في الخادم: {exc}", status=500)

    # ---------- توجيه DELETE ----------

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            if path.startswith("/api/products/") and path.count("/") == 3:
                if not self._require_auth(admin_only=True):
                    return
                pid_str = path.split("/")[3]
                if not pid_str.isdigit():
                    self._send_error("رقم الصنف غير صالح", status=400)
                    return
                ok = get_db().delete_product(int(pid_str))
                if not ok:
                    self._send_error("الصنف غير موجود", status=404)
                    return
                self._send_json({"ok": True})
                return

            if path.startswith("/api/images/") and path.count("/") == 3:
                if not self._require_auth(admin_only=True):
                    return
                iid_str = path.split("/")[3]
                if not iid_str.isdigit():
                    self._send_error("رقم الصورة غير صالح", status=400)
                    return
                ok = get_db().delete_product_image(int(iid_str))
                if not ok:
                    self._send_error("الصورة غير موجودة", status=404)
                    return
                self._send_json({"ok": True})
                return

            self._send_error("المسار غير موجود", status=404)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as exc:
            self._send_error(f"خطأ داخلي في الخادم: {exc}", status=500)

    def _serve_static(self, rel_path: str) -> None:
        safe_path = (config.STATIC_DIR / rel_path).resolve()
        if not str(safe_path).startswith(str(config.STATIC_DIR.resolve())) or not safe_path.is_file():
            self._send_error("الملف غير موجود", status=404)
            return
        mime, _ = mimetypes.guess_type(str(safe_path))
        if safe_path.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif safe_path.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif safe_path.suffix == ".html":
            mime = "text/html; charset=utf-8"
        self._send_bytes(safe_path.read_bytes(), content_type=mime or "application/octet-stream")


def run_server(host: str = config.DEFAULT_HOST, port: int = config.DEFAULT_PORT) -> None:
    config.ensure_dirs()
    get_db()
    class RasidServer(ThreadingHTTPServer):
        allow_reuse_address = True
        request_queue_size = 64

    server = RasidServer((host, port), RasidHandler)
    print("=" * 60)
    print("  راصد الكاشير الذكي — يعمل الآن محليًا دون إنترنت")
    print(f"  افتح المتصفح على: http://127.0.0.1:{port}")
    print(f"  حساب المدير الافتراضي:  {config.DEFAULT_ADMIN_USER} / {config.DEFAULT_ADMIN_PASS}")
    print(f"  حساب الكاشير الافتراضي: {config.DEFAULT_CASHIER_USER} / {config.DEFAULT_CASHIER_PASS}")
    print("  مهم: غيّر كلمات المرور بعد أول تسجيل دخول.")
    print("=" * 60)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nتم إيقاف الخادم بأمان.")
        server.server_close()


if __name__ == "__main__":
    env_port = os.environ.get("PORT", "").strip()
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port_arg = int(sys.argv[1])
    elif env_port.isdigit():
        port_arg = int(env_port)
    else:
        port_arg = config.DEFAULT_PORT
    run_server(port=port_arg)
