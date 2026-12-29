"""إعدادات تطبيق راصد الكاشير الذكي."""

import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SEED_DATA_DIR = BASE_DIR / "data"
_env_data_dir = os.environ.get("RASID_DATA_DIR", "").strip()
DATA_DIR = Path(_env_data_dir) if _env_data_dir else SEED_DATA_DIR
DB_PATH = DATA_DIR / "rasid_cashier.db"
IMAGES_DIR = DATA_DIR / "images"
BACKUPS_DIR = DATA_DIR / "backups"
STATIC_DIR = BASE_DIR / "static"

# إعدادات الخادم الافتراضية
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080

# إعدادات محرك التعرف البصري الافتراضية (قابلة للتعديل من لوحة المدير)
DEFAULT_MIN_CONFIDENCE = 0.62      # الحد الأدنى لقبول التطابق
DEFAULT_HIGH_CONFIDENCE = 0.78     # الحد الأعلى للتطابق الموثوق المباشر
DEFAULT_AMBIGUITY_MARGIN = 0.08    # الفرق الأدنى بين الأول والثاني لتجنب اللبس

# حسابات البداية (يُطلب تغيير كلمات المرور فور التشغيل الإنتاجي)
DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "Admin@2026"
DEFAULT_CASHIER_USER = "cashier"
DEFAULT_CASHIER_PASS = "Cashier@2026"

# بادئات الترقيم الداخلي الفريد
SKU_PREFIX = "RAS"
BARCODE_PREFIX = "R26"

# مدة الجلسة بالثواني (12 ساعة)
SESSION_TTL_SECONDS = 12 * 3600

# الحد الأقصى لحجم الصورة المرفوعة (8 ميجابايت)
MAX_IMAGE_BYTES = 8 * 1024 * 1024

DEFAULT_CATEGORIES = [
    ("أواني الطبخ", "أواني الطبخ والقدور والمقالي"),
    ("القدور", "قدور الضغط والستانلس والألمنيوم"),
    ("الصحون", "صحون السيراميك والزجاج والميلامين"),
    ("الأكواب", "أكواب الشاي والقهوة والزجاج"),
    ("الملاعق والأدوات المعدنية", "ملاعق وشوك وسكاكين ومغارف"),
    ("الأدوات البلاستيكية", "حافظات وصحون وعلب بلاستيكية"),
    ("أدوات منزلية عامة", "أدوات المطبخ والتنظيف والتنظيم"),
]


def ensure_dirs() -> None:
    """إنشاء المجلدات الأساسية ونسخ البيانات المبدئية تلقائيًا عند استخدام قرص تخزين دائم."""
    for folder in (DATA_DIR, IMAGES_DIR, BACKUPS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    # إذا كان هناك قرص تخزين خارجي (مثل Render Disk) ولم تُنسخ قاعدة البيانات بعد
    if DATA_DIR.resolve() != SEED_DATA_DIR.resolve():
        seed_db = SEED_DATA_DIR / "rasid_cashier.db"
        if seed_db.is_file() and not DB_PATH.is_file():
            shutil.copy2(seed_db, DB_PATH)
        seed_images = SEED_DATA_DIR / "images"
        if seed_images.is_dir():
            for img in seed_images.iterdir():
                target = IMAGES_DIR / img.name
                if img.is_file() and not target.exists():
                    shutil.copy2(img, target)
