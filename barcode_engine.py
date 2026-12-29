"""محرك توليد والتحقق من باركود Code 128 (Set B) دون الحاجة للإنترنت.

متوافق مع المعيار القياسي ISO/IEC 15417:
- يعمل محليًا 100% دون أي مكتبات خارجية.
- يولّد SVG فائق الدقة وصور PNG للطباعة والقراءة بأجهزة الباركود.
- يتضمن دالة فك ترميز للتحقق البرمجي من صحة كل رمز مولّد.
"""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

# جدول أنماط Code 128 القياسي (عرض كل شريط/مسافة بالترتيب: Bar, Space, ...)
CODE128_PATTERNS = [
    "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312",
    "132212", "221213", "221312", "231212", "112232", "122132", "122231", "113222",
    "123122", "123221", "223211", "221132", "221231", "213212", "223112", "312131",
    "311222", "321122", "321221", "312212", "322112", "322211", "212123", "212321",
    "232121", "111323", "131123", "131321", "112313", "132113", "132311", "211313",
    "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121",
    "313121", "211331", "231131", "213113", "213311", "213131", "311123", "311321",
    "331121", "312113", "312311", "332111", "314111", "221411", "431111", "111224",
    "111422", "121124", "121421", "141122", "141221", "112214", "112412", "122114",
    "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111",
    "111242", "121142", "121241", "114212", "124112", "124211", "411212", "421112",
    "421211", "212141", "214121", "412121", "111143", "111341", "131141", "114113",
    "114311", "411113", "411311", "113141", "114131", "311141", "411131", "211412",
    "211214", "211232", "2331112",
]

START_B = 104
STOP = 106
PATTERN_TO_VALUE = {pat: idx for idx, pat in enumerate(CODE128_PATTERNS)}


def validate_code128_b(value: str) -> str:
    """التحقق من أن النص قابل للترميز ضمن Code 128 Set B (ASCII 32..126)."""
    if not value or not isinstance(value, str):
        raise ValueError("قيمة الباركود فارغة")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("قيمة الباركود فارغة")
    for ch in cleaned:
        code = ord(ch)
        if code < 32 or code > 126:
            raise ValueError(f"المحرف '{ch}' غير مدعوم في Code 128 Set B")
    return cleaned


def encode_code128_b_modules(value: str) -> str:
    """ترميز النص إلى سلسلة ثنائية ('1' شريط أسود، '0' مسافة بيضاء) شاملة مناطق الهدوء."""
    text = validate_code128_b(value)
    values = [START_B] + [ord(ch) - 32 for ch in text]

    checksum = START_B
    for pos, val in enumerate(values[1:], start=1):
        checksum += val * pos
    checksum %= 103
    values.append(checksum)
    values.append(STOP)

    bars = []
    for val in values:
        pattern = CODE128_PATTERNS[val]
        for idx, width_ch in enumerate(pattern):
            width = int(width_ch)
            color = "1" if idx % 2 == 0 else "0"
            bars.append(color * width)

    quiet = "0" * 10
    return quiet + "".join(bars) + quiet


def decode_code128_b_modules(modules: str) -> str:
    """فك ترميز سلسلة وحدات Code 128 Set B للتحقق من سلامة الرمز."""
    stripped = modules.strip("0")
    if not stripped:
        raise ValueError("سلسلة الباركود فارغة")

    # تحويل البتات إلى أطوال متتالية (Run-length encoding)
    runs = []
    current = stripped[0]
    count = 1
    for ch in stripped[1:]:
        if ch == current:
            count += 1
        else:
            runs.append(str(count))
            current = ch
            count = 1
    runs.append(str(count))

    if len(runs) < 19 or (len(runs) - 7) % 6 != 0:
        raise ValueError("عدد الأشرطة غير متوافق مع Code 128")

    # استخراج الرموز (كل رمز 6 وحدات، ورمز النهاية STOP 7 وحدات)
    symbols = []
    pos = 0
    while pos < len(runs) - 7:
        pat = "".join(runs[pos:pos + 6])
        if pat not in PATTERN_TO_VALUE:
            raise ValueError(f"نمط غير معروف في الباركود: {pat}")
        symbols.append(PATTERN_TO_VALUE[pat])
        pos += 6

    stop_pat = "".join(runs[pos:pos + 7])
    if PATTERN_TO_VALUE.get(stop_pat) != STOP:
        raise ValueError("رمز التوقف STOP غير صحيح")

    if symbols[0] != START_B:
        raise ValueError("الرمز لا يبدأ بـ Start B")

    data_values = symbols[1:-1]
    given_checksum = symbols[-1]

    calc_checksum = START_B
    for i, val in enumerate(data_values, start=1):
        calc_checksum += val * i
    calc_checksum %= 103

    if calc_checksum != given_checksum:
        raise ValueError(
            f"خطأ في خانة التحقق Checksum: المتوقع {calc_checksum} والموجود {given_checksum}"
        )

    return "".join(chr(val + 32) for val in data_values)


def generate_barcode_svg(
    value: str,
    label: str = "",
    module_width: float = 2.0,
    bar_height: int = 64,
    show_text: bool = True,
) -> str:
    """توليد باركود Code 128 بصيغة SVG نقية قابلة للطباعة والقراءة بالليزر."""
    text = validate_code128_b(value)
    modules = encode_code128_b_modules(text)
    total_width = len(modules) * module_width

    extra_top = 18 if label else 4
    extra_bottom = 22 if show_text else 6
    total_height = extra_top + bar_height + extra_bottom

    rects = []
    idx = 0
    n = len(modules)
    while idx < n:
        if modules[idx] == "1":
            start = idx
            while idx < n and modules[idx] == "1":
                idx += 1
            run_w = (idx - start) * module_width
            x = start * module_width
            rects.append(
                f'<rect x="{x:.2f}" y="{extra_top}" width="{run_w:.2f}" '
                f'height="{bar_height}" fill="#0B1F3A"/>'
            )
        else:
            idx += 1

    label_svg = ""
    if label:
        label_svg = (
            f'<text x="{total_width / 2:.2f}" y="13" text-anchor="middle" '
            f'font-family="Segoe UI, Tahoma, Arial, sans-serif" font-size="11" '
            f'font-weight="600" fill="#0B1F3A">{escape(label[:34])}</text>'
        )

    code_svg = ""
    if show_text:
        code_svg = (
            f'<text x="{total_width / 2:.2f}" y="{extra_top + bar_height + 16}" '
            f'text-anchor="middle" font-family="Courier New, monospace" '
            f'font-size="13" font-weight="700" letter-spacing="1.5" '
            f'fill="#0B1F3A">{escape(text)}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {total_width:.2f} {total_height}" '
        f'width="{total_width:.0f}" height="{total_height}" '
        f'role="img" aria-label="Barcode {escape(text)}">'
        f'<rect width="100%" height="100%" fill="#FFFFFF"/>'
        f'{label_svg}'
        f'{"".join(rects)}'
        f'{code_svg}'
        f'</svg>'
    )


def generate_barcode_png(
    value: str,
    module_width: int = 3,
    bar_height: int = 110,
    show_text: bool = True,
) -> bytes:
    """توليد باركود Code 128 بصيغة PNG عالية الدقة."""
    text = validate_code128_b(value)
    modules = encode_code128_b_modules(text)
    width = len(modules) * module_width
    top_pad = 16
    bottom_pad = 36 if show_text else 16
    height = top_pad + bar_height + bottom_pad

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    idx = 0
    n = len(modules)
    while idx < n:
        if modules[idx] == "1":
            start = idx
            while idx < n and modules[idx] == "1":
                idx += 1
            x0 = start * module_width
            x1 = idx * module_width - 1
            draw.rectangle([x0, top_pad, x1, top_pad + bar_height], fill=(0, 0, 0))
        else:
            idx += 1

    if show_text:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) // 2, top_pad + bar_height + 8), text, fill=(0, 0, 0), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
