#!/usr/bin/env bash
set -euo pipefail

CSV_PATH="${1:?Usage: $0 path/to/csv}"

python - <<'PY' "$CSV_PATH"
import csv
import math
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"CSV not found: {path}")

required = [
    "age_used",
    "age_value",
    "age_tstar",
    "age_h_llm",
    "age_s_clip",
    "clip_backend",
    "clip_input_available",
    "clip_score_calls",
    "clip_cache_hit_img",
    "clip_cache_hit_txt",
    "llm_entropy_src",
    "llm_entropy_norm",
]
with path.open("r", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    rows = list(reader)

if not rows:
    raise SystemExit(f"No rows in {path}")

missing = [col for col in required if col not in rows[0]]
if missing:
    raise SystemExit(f"Missing columns in {path}: {missing}")

age_used = sum(float(r.get("age_used", 0) or 0) for r in rows)
avg_calls = sum(float(r.get("clip_score_calls", 0) or 0) for r in rows) / len(rows)
avg_age = sum(float(r.get("age_value", 0) or 0) for r in rows) / len(rows)
visual_inputs = sum(float(r.get("clip_input_available", 0) or 0) for r in rows)

print(f"[age_check] file={path}")
print(f"[age_check] episodes={len(rows)} age_used={age_used:.1f}")
print(f"[age_check] avg_age={avg_age:.4f} avg_clip_score_calls={avg_calls:.3f}")
print(f"[age_check] clip_backend={rows[0].get('clip_backend','')}")
if visual_inputs == 0:
    print("[age_check] warning: no RGB panorama inputs were supplied; visual scores are not evidence of CLIP grounding")
PY
