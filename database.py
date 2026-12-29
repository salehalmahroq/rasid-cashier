"""قاعدة بيانات SQLite المستقلة لتطبيق راصد الكاشير الذكي.

تتضمن:
- حسابات المستخدمين وصلاحيات المدير/العامل (كلمات مرور مجزّأة بـ PBKDF2-SHA256 + Salt).
- جلسات دخول آمنة.
- الأقسام والأصناف وأرقام الأصناف والباركود الفريدة.
- صور الأصناف المتعددة مع بصماتها البصرية.
- سجل تعديلات الأسعار التاريخي.
- الفواتير/المبيعات المسجلة من واجهة الكاشير.
- إعدادات عتبات التعرف البصري.
- النسخ الاحتياطي الكامل (ZIP يشمل SQLite + الصور) واستعادة النسخة.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import secrets
import shutil
import sqlite3
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import config


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def hash_password(password: str, salt: str | None = None) -> str:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, salt, expected = stored_hash.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        candidate = hash_password(password, salt).split("$", 2)[2]
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


class Database:
    """واجهة الوصول المستقلة لقاعدة بيانات SQLite."""

    def __init__(self, db_path: Path = config.DB_PATH, images_dir: Path = config.IMAGES_DIR):
        self.db_path = Path(db_path)
        self.images_dir = Path(images_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'cashier')),
                    password_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sku TEXT UNIQUE NOT NULL,
                    barcode TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    category_id INTEGER,
                    price REAL NOT NULL CHECK(price >= 0),
                    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'inactive')),
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS product_images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    angle_label TEXT NOT NULL DEFAULT 'أمامي',
                    feature_blob TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS price_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id INTEGER NOT NULL,
                    old_price REAL NOT NULL,
                    new_price REAL NOT NULL,
                    changed_by TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    changed_at TEXT NOT NULL,
                    FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sales (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    receipt_no TEXT UNIQUE NOT NULL,
                    cashier_username TEXT NOT NULL,
                    total_items INTEGER NOT NULL,
                    total_amount REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sale_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sale_id INTEGER NOT NULL,
                    product_id INTEGER,
                    sku TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    unit_price REAL NOT NULL,
                    quantity INTEGER NOT NULL CHECK(quantity > 0),
                    line_total REAL NOT NULL,
                    confidence_pct REAL,
                    FOREIGN KEY (sale_id) REFERENCES sales(id) ON DELETE CASCADE,
                    FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS recognition_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cashier_username TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    matched_product_id INTEGER,
                    confidence_pct REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_products_name ON products(name);
                CREATE INDEX IF NOT EXISTS idx_products_sku ON products(sku);
                CREATE INDEX IF NOT EXISTS idx_products_barcode ON products(barcode);
                CREATE INDEX IF NOT EXISTS idx_products_status ON products(status);
                CREATE INDEX IF NOT EXISTS idx_product_images_product ON product_images(product_id);
                """
            )

            now = utc_now()

            # إنشاء الحسابات الافتراضية إن لم تكن موجودة
            cur = conn.execute("SELECT COUNT(*) FROM users")
            if cur.fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO users (username, full_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (config.DEFAULT_ADMIN_USER, "المدير العام", "admin", hash_password(config.DEFAULT_ADMIN_PASS), now),
                )
                conn.execute(
                    "INSERT INTO users (username, full_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (config.DEFAULT_CASHIER_USER, "كاشير المبيعات", "cashier", hash_password(config.DEFAULT_CASHIER_PASS), now),
                )

            # إنشاء الأقسام الافتراضية
            for cat_name, cat_desc in config.DEFAULT_CATEGORIES:
                conn.execute(
                    "INSERT OR IGNORE INTO categories (name, description, created_at) VALUES (?, ?, ?)",
                    (cat_name, cat_desc, now),
                )

            # الإعدادات الافتراضية
            defaults = {
                "min_confidence": str(config.DEFAULT_MIN_CONFIDENCE),
                "high_confidence": str(config.DEFAULT_HIGH_CONFIDENCE),
                "ambiguity_margin": str(config.DEFAULT_AMBIGUITY_MARGIN),
                "currency": "ر.س",
                "store_name": "راصد الكاشير الذكي",
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )

    # ---------- المستخدمون والجلسات ----------

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1",
                (username.strip(),),
            ).fetchone()
            if not row or not verify_password(password, row["password_hash"]):
                return None

            token = secrets.token_urlsafe(32)
            expires = time.time() + config.SESSION_TTL_SECONDS
            conn.execute(
                "INSERT INTO sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (token, row["id"], expires, utc_now()),
            )
            return {
                "token": token,
                "user": {
                    "id": row["id"],
                    "username": row["username"],
                    "full_name": row["full_name"],
                    "role": row["role"],
                },
            }

    def get_session_user(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.full_name, u.role, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ? AND u.is_active = 1
                """,
                (token,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < time.time():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
            return {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
            }

    def logout(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def change_password(self, user_id: int, old_password: str, new_password: str) -> bool:
        if len(new_password) < 6:
            raise ValueError("كلمة المرور الجديدة يجب أن تكون 6 أحرف على الأقل")
        with self.connect() as conn:
            row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row or not verify_password(old_password, row["password_hash"]):
                return False
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (hash_password(new_password), user_id),
            )
            return True

    # ---------- الإعدادات ----------

    def get_settings(self) -> dict[str, Any]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            raw = {r["key"]: r["value"] for r in rows}
        return {
            "min_confidence": float(raw.get("min_confidence", config.DEFAULT_MIN_CONFIDENCE)),
            "high_confidence": float(raw.get("high_confidence", config.DEFAULT_HIGH_CONFIDENCE)),
            "ambiguity_margin": float(raw.get("ambiguity_margin", config.DEFAULT_AMBIGUITY_MARGIN)),
            "currency": raw.get("currency", "ر.س"),
            "store_name": raw.get("store_name", "راصد الكاشير الذكي"),
        }

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed = {"min_confidence", "high_confidence", "ambiguity_margin", "currency", "store_name"}
        now = utc_now()
        with self.connect() as conn:
            for k, v in updates.items():
                if k not in allowed:
                    continue
                if k in {"min_confidence", "high_confidence", "ambiguity_margin"}:
                    val = float(v)
                    if not (0.01 <= val <= 0.99):
                        raise ValueError(f"قيمة الإعداد {k} يجب أن تكون بين 0.01 و 0.99")
                    v_str = f"{val:.2f}"
                else:
                    v_str = str(v).strip()
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (k, v_str, now),
                )
        return self.get_settings()

    # ---------- الأقسام ----------

    def list_categories(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.name, c.description,
                       COUNT(p.id) AS product_count
                FROM categories c
                LEFT JOIN products p ON p.category_id = c.id
                GROUP BY c.id
                ORDER BY c.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_or_create_category(self, name: str) -> int:
        clean = name.strip()
        if not clean:
            clean = "أدوات منزلية عامة"
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM categories WHERE name = ?", (clean,)).fetchone()
            if row:
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO categories (name, description, created_at) VALUES (?, '', ?)",
                (clean, utc_now()),
            )
            return int(cur.lastrowid)

    # ---------- توليد الأرقام الداخلية والباركود الفريد ----------

    def _next_sku_and_barcode(self, conn: sqlite3.Connection) -> tuple[str, str]:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_num FROM products").fetchone()
        num = int(row["next_num"])
        while True:
            sku = f"{config.SKU_PREFIX}-{num:05d}"
            barcode = f"{config.BARCODE_PREFIX}{num:06d}"
            exists = conn.execute(
                "SELECT 1 FROM products WHERE sku = ? OR barcode = ?",
                (sku, barcode),
            ).fetchone()
            if not exists:
                return sku, barcode
            num += 1

    # ---------- الأصناف ----------

    def create_product(
        self,
        name: str,
        price: float,
        category_id: int | None = None,
        category_name: str | None = None,
        sku: str | None = None,
        barcode: str | None = None,
        description: str = "",
        status: str = "active",
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("اسم الصنف مطلوب")
        price = round(float(price), 2)
        if price < 0:
            raise ValueError("السعر لا يمكن أن يكون سالبًا")
        if status not in ("active", "inactive"):
            status = "active"

        if category_id is None and category_name:
            category_id = self.get_or_create_category(category_name)

        now = utc_now()
        with self.connect() as conn:
            auto_sku, auto_bc = self._next_sku_and_barcode(conn)
            final_sku = sku.strip().upper() if sku and sku.strip() else auto_sku
            final_bc = barcode.strip().upper() if barcode and barcode.strip() else auto_bc

            try:
                cur = conn.execute(
                    """
                    INSERT INTO products (sku, barcode, name, category_id, price, status, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (final_sku, final_bc, name, category_id, price, status, description.strip(), now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("رقم الصنف الداخلي أو الباركود مستخدم مسبقًا") from exc
            pid = int(cur.lastrowid)

        return self.get_product(pid)  # type: ignore[return-value]

    def get_product(self, product_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT p.*, COALESCE(c.name, 'غير مصنف') AS category_name
                FROM products p
                LEFT JOIN categories c ON c.id = p.category_id
                WHERE p.id = ?
                """,
                (product_id,),
            ).fetchone()
            if not row:
                return None
            prod = dict(row)
            imgs = conn.execute(
                "SELECT id, filename, angle_label, created_at FROM product_images WHERE product_id = ? ORDER BY id ASC",
                (product_id,),
            ).fetchall()
            prod["images"] = [
                {
                    "id": im["id"],
                    "filename": im["filename"],
                    "angle_label": im["angle_label"],
                    "image_url": f"/api/images/{im['filename']}",
                    "created_at": im["created_at"],
                }
                for im in imgs
            ]
            prod["image_count"] = len(imgs)
            return prod

    def find_by_barcode_or_sku(self, code: str) -> dict[str, Any] | None:
        clean = code.strip().upper()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM products WHERE UPPER(barcode) = ? OR UPPER(sku) = ?",
                (clean, clean),
            ).fetchone()
        if not row:
            return None
        return self.get_product(int(row["id"]))

    def list_products(
        self,
        search: str = "",
        category_id: int | None = None,
        status: str = "",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []

        if search and search.strip():
            q = f"%{search.strip()}%"
            clauses.append("(p.name LIKE ? OR p.sku LIKE ? OR p.barcode LIKE ? OR p.description LIKE ?)")
            params.extend([q, q, q, q])
        if category_id is not None:
            clauses.append("p.category_id = ?")
            params.append(int(category_id))
        if status in ("active", "inactive"):
            clauses.append("p.status = ?")
            params.append(status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT p.*, COALESCE(c.name, 'غير مصنف') AS category_name,
                   (SELECT COUNT(*) FROM product_images pi WHERE pi.product_id = p.id) AS image_count,
                   (SELECT pi.filename FROM product_images pi WHERE pi.product_id = p.id ORDER BY pi.id ASC LIMIT 1) AS thumb_file
            FROM products p
            LEFT JOIN categories c ON c.id = p.category_id
            {where_sql}
            ORDER BY p.updated_at DESC, p.id DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["thumbnail_url"] = f"/api/images/{d['thumb_file']}" if d.get("thumb_file") else ""
                out.append(d)
            return out

    def update_product(
        self,
        product_id: int,
        updates: dict[str, Any],
        changed_by: str,
        price_reason: str = "تعديل من لوحة المدير",
    ) -> dict[str, Any]:
        with self.connect() as conn:
            existing = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
            if not existing:
                raise ValueError("الصنف غير موجود")

            new_name = str(updates.get("name", existing["name"])).strip()
            if not new_name:
                raise ValueError("اسم الصنف مطلوب")

            new_price = round(float(updates.get("price", existing["price"])), 2)
            if new_price < 0:
                raise ValueError("السعر لا يمكن أن يكون سالبًا")

            new_status = str(updates.get("status", existing["status"]))
            if new_status not in ("active", "inactive"):
                raise ValueError("حالة الصنف غير صالحة")

            new_cat = updates.get("category_id", existing["category_id"])
            if new_cat == "" or new_cat is None:
                new_cat = existing["category_id"]
            else:
                new_cat = int(new_cat)

            new_desc = str(updates.get("description", existing["description"])).strip()
            now = utc_now()

            conn.execute(
                """
                UPDATE products
                SET name = ?, category_id = ?, price = ?, status = ?, description = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_name, new_cat, new_price, new_status, new_desc, now, product_id),
            )

            # تسجيل تغيير السعر تلقائيًا في السجل التاريخي
            if abs(new_price - float(existing["price"])) > 1e-6:
                conn.execute(
                    """
                    INSERT INTO price_history (product_id, old_price, new_price, changed_by, reason, changed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (product_id, float(existing["price"]), new_price, changed_by, price_reason, now),
                )

        return self.get_product(product_id)  # type: ignore[return-value]

    def delete_product(self, product_id: int) -> bool:
        with self.connect() as conn:
            imgs = conn.execute(
                "SELECT filename FROM product_images WHERE product_id = ?",
                (product_id,),
            ).fetchall()
            cur = conn.execute("DELETE FROM products WHERE id = ?", (product_id,))
            if cur.rowcount == 0:
                return False
        for im in imgs:
            fpath = self.images_dir / im["filename"]
            if fpath.exists():
                fpath.unlink(missing_ok=True)
        return True

    # ---------- صور الأصناف والبصمات ----------

    def add_product_image(
        self,
        product_id: int,
        image_bytes: bytes,
        angle_label: str,
        feature_blob: str,
        ext: str = ".jpg",
    ) -> dict[str, Any]:
        clean_ext = ext.lower() if ext.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
        filename = f"p{product_id}_{secrets.token_hex(6)}{clean_ext}"
        fpath = self.images_dir / filename
        fpath.write_bytes(image_bytes)

        now = utc_now()
        with self.connect() as conn:
            exists = conn.execute("SELECT 1 FROM products WHERE id = ?", (product_id,)).fetchone()
            if not exists:
                fpath.unlink(missing_ok=True)
                raise ValueError("الصنف غير موجود")
            cur = conn.execute(
                """
                INSERT INTO product_images (product_id, filename, angle_label, feature_blob, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (product_id, filename, angle_label.strip() or "أمامي", feature_blob, now),
            )
            conn.execute("UPDATE products SET updated_at = ? WHERE id = ?", (now, product_id))
            img_id = int(cur.lastrowid)

        return {
            "id": img_id,
            "product_id": product_id,
            "filename": filename,
            "angle_label": angle_label.strip() or "أمامي",
            "image_url": f"/api/images/{filename}",
            "created_at": now,
        }

    def delete_product_image(self, image_id: int) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT filename FROM product_images WHERE id = ?", (image_id,)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM product_images WHERE id = ?", (image_id,))
        fpath = self.images_dir / row["filename"]
        if fpath.exists():
            fpath.unlink(missing_ok=True)
        return True

    def get_recognition_candidates(self) -> list[dict[str, Any]]:
        """جلب جميع الأصناف النشطة مع صورها وبصماتها البصرية للمحرك."""
        with self.connect() as conn:
            prods = conn.execute(
                """
                SELECT p.id, p.sku, p.barcode, p.name, p.price, p.status,
                       COALESCE(c.name, 'غير مصنف') AS category_name
                FROM products p
                LEFT JOIN categories c ON c.id = p.category_id
                WHERE p.status = 'active'
                """
            ).fetchall()
            imgs = conn.execute(
                "SELECT id, product_id, filename, angle_label, feature_blob FROM product_images"
            ).fetchall()

        by_prod: dict[int, list[dict[str, Any]]] = {}
        for im in imgs:
            pid = int(im["product_id"])
            by_prod.setdefault(pid, []).append({
                "id": im["id"],
                "angle_label": im["angle_label"],
                "image_url": f"/api/images/{im['filename']}",
                "features": im["feature_blob"],
            })

        result = []
        for p in prods:
            pid = int(p["id"])
            if pid in by_prod:
                d = dict(p)
                d["images"] = by_prod[pid]
                result.append(d)
        return result

    # ---------- سجل الأسعار والمبيعات ----------

    def get_price_history(self, product_id: int | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if product_id is not None:
                rows = conn.execute(
                    """
                    SELECT h.*, p.name AS product_name, p.sku
                    FROM price_history h
                    JOIN products p ON p.id = h.product_id
                    WHERE h.product_id = ?
                    ORDER BY h.id DESC
                    LIMIT ?
                    """,
                    (product_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT h.*, p.name AS product_name, p.sku
                    FROM price_history h
                    JOIN products p ON p.id = h.product_id
                    ORDER BY h.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def log_recognition(self, cashier: str, decision: str, product_id: int | None, confidence_pct: float) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO recognition_logs (cashier_username, decision, matched_product_id, confidence_pct, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cashier, decision, product_id, float(confidence_pct), utc_now()),
            )

    def create_sale(self, cashier_username: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        """تسجيل فاتورة بيع من الأسعار المحفوظة في قاعدة البيانات فقط (منع تلاعب الأسعار من العميل)."""
        if not items:
            raise ValueError("قائمة الفاتورة فارغة")

        now = utc_now()
        with self.connect() as conn:
            resolved_items = []
            total_amount = 0.0
            total_qty = 0

            for entry in items:
                pid = int(entry.get("product_id", 0))
                qty = int(entry.get("quantity", 1))
                if qty <= 0:
                    raise ValueError("الكمية يجب أن تكون أكبر من صفر")

                prod = conn.execute(
                    "SELECT id, sku, name, price, status FROM products WHERE id = ?",
                    (pid,),
                ).fetchone()
                if not prod:
                    raise ValueError(f"الصنف رقم {pid} غير موجود")
                if prod["status"] != "active":
                    raise ValueError(f"الصنف '{prod['name']}' موقوف حاليًا")

                # السعر يُؤخذ حصرًا من قاعدة البيانات وليس من طلب الكاشير!
                unit_price = float(prod["price"])
                line_total = round(unit_price * qty, 2)
                total_amount = round(total_amount + line_total, 2)
                total_qty += qty
                conf = entry.get("confidence_pct")
                resolved_items.append((
                    prod["id"],
                    prod["sku"],
                    prod["name"],
                    unit_price,
                    qty,
                    line_total,
                    float(conf) if conf is not None else None,
                ))

            receipt_no = f"REC-{datetime.now().strftime('%Y%m%d')}-{secrets.token_hex(3).upper()}"
            cur = conn.execute(
                """
                INSERT INTO sales (receipt_no, cashier_username, total_items, total_amount, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (receipt_no, cashier_username, total_qty, total_amount, now),
            )
            sale_id = int(cur.lastrowid)
            conn.executemany(
                """
                INSERT INTO sale_items (sale_id, product_id, sku, product_name, unit_price, quantity, line_total, confidence_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(sale_id, *row) for row in resolved_items],
            )

        return {
            "id": sale_id,
            "receipt_no": receipt_no,
            "cashier_username": cashier_username,
            "total_items": total_qty,
            "total_amount": total_amount,
            "created_at": now,
            "items": [
                {
                    "product_id": r[0],
                    "sku": r[1],
                    "name": r[2],
                    "unit_price": r[3],
                    "quantity": r[4],
                    "line_total": r[5],
                    "confidence_pct": r[6],
                }
                for r in resolved_items
            ],
        }

    def list_sales(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM sales ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            active_products = conn.execute("SELECT COUNT(*) FROM products WHERE status='active'").fetchone()[0]
            inactive_products = conn.execute("SELECT COUNT(*) FROM products WHERE status='inactive'").fetchone()[0]
            total_images = conn.execute("SELECT COUNT(*) FROM product_images").fetchone()[0]
            price_changes = conn.execute("SELECT COUNT(*) FROM price_history").fetchone()[0]
            sales_count = conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
            sales_total = conn.execute("SELECT COALESCE(SUM(total_amount), 0) FROM sales").fetchone()[0]
            rec_total = conn.execute("SELECT COUNT(*) FROM recognition_logs").fetchone()[0]
            rec_unknown = conn.execute("SELECT COUNT(*) FROM recognition_logs WHERE decision='unknown'").fetchone()[0]
        return {
            "active_products": active_products,
            "inactive_products": inactive_products,
            "total_images": total_images,
            "price_changes": price_changes,
            "sales_count": sales_count,
            "sales_total": round(float(sales_total), 2),
            "recognition_attempts": rec_total,
            "unknown_rejections": rec_unknown,
        }

    # ---------- الاستيراد والتصدير ----------

    def export_products_csv(self) -> str:
        prods = self.list_products(limit=10_000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["sku", "barcode", "name", "category", "price", "status", "description", "image_count"])
        for p in prods:
            writer.writerow([
                p["sku"],
                p["barcode"],
                p["name"],
                p["category_name"],
                p["price"],
                p["status"],
                p.get("description", ""),
                p.get("image_count", 0),
            ])
        return "\ufeff" + buf.getvalue()  # BOM لضمان فتح العربية بشكل سليم في Excel

    def export_products_json(self) -> list[dict[str, Any]]:
        return self.list_products(limit=10_000)

    def import_products_csv(self, csv_text: str) -> dict[str, Any]:
        cleaned = csv_text.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned))
        created = 0
        skipped = 0
        errors: list[str] = []

        for idx, row in enumerate(reader, start=2):
            name = (row.get("name") or "").strip()
            if not name:
                errors.append(f"سطر {idx}: اسم الصنف فارغ")
                skipped += 1
                continue
            try:
                price = float(row.get("price") or 0)
            except ValueError:
                errors.append(f"سطر {idx}: سعر غير صالح")
                skipped += 1
                continue
            cat = (row.get("category") or "أدوات منزلية عامة").strip()
            sku = (row.get("sku") or "").strip() or None
            barcode = (row.get("barcode") or "").strip() or None
            status = (row.get("status") or "active").strip()
            desc = (row.get("description") or "").strip()
            try:
                self.create_product(
                    name=name,
                    price=price,
                    category_name=cat,
                    sku=sku,
                    barcode=barcode,
                    status=status,
                    description=desc,
                )
                created += 1
            except ValueError as exc:
                skipped += 1
                errors.append(f"سطر {idx}: {exc}")

        return {"created": created, "skipped": skipped, "errors": errors[:20]}

    # ---------- النسخ الاحتياطي الكامل ----------

    def create_backup_zip(self, dest_path: Path | None = None) -> Path:
        """إنشاء نسخة احتياطية كاملة (SQLite آمن + جميع صور الأصناف + بيان JSON)."""
        config.BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
        if dest_path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_path = config.BACKUPS_DIR / f"rasid_backup_{stamp}.zip"

        # أخذ لقطة آمنة ومتماسكة من قاعدة البيانات أثناء التشغيل
        tmp_db = dest_path.with_suffix(".tmp.db")
        src = sqlite3.connect(str(self.db_path))
        dst = sqlite3.connect(str(tmp_db))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        manifest = {
            "app": "راصد الكاشير الذكي",
            "created_at": utc_now(),
            "stats": self.get_dashboard_stats(),
        }

        try:
            with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(tmp_db, arcname="rasid_cashier.db")
                zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                for f in self.images_dir.iterdir():
                    if f.is_file():
                        zf.write(f, arcname=f"images/{f.name}")
        finally:
            tmp_db.unlink(missing_ok=True)

        return dest_path

    def restore_backup_zip(self, zip_bytes: bytes) -> dict[str, Any]:
        """استعادة نسخة احتياطية كاملة من ملف ZIP."""
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            if "rasid_cashier.db" not in names:
                raise ValueError("ملف النسخة الاحتياطية غير صالح (لا يحتوي على rasid_cashier.db)")

            # التحقق من سلامة مسارات الأرشيف لمنع Path Traversal
            for name in names:
                if name.startswith("/") or ".." in name.split("/"):
                    raise ValueError("ملف النسخة الاحتياطية يحتوي على مسار غير آمن")

            # أخذ نسخة أمان قبل الاستعادة
            safety_backup = self.create_backup_zip()

            tmp_restore_db = self.db_path.with_suffix(".restore.db")
            tmp_restore_db.write_bytes(zf.read("rasid_cashier.db"))
            shutil.move(str(tmp_restore_db), str(self.db_path))

            # استعادة الصور
            for name in names:
                if name.startswith("images/") and not name.endswith("/"):
                    fname = Path(name).name
                    (self.images_dir / fname).write_bytes(zf.read(name))

        return {"restored": True, "safety_backup": safety_backup.name, "stats": self.get_dashboard_stats()}
