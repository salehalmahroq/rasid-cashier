#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "جاري تشغيل راصد الكاشير الذكي..."
python3 app.py "${1:-8080}"
