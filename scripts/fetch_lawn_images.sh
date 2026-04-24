#!/bin/zsh
set -euo pipefail

ROOT="${1:-.}"
TARGET_PER_CLASS="${2:-50}"
TMP_DIR="${ROOT}/.tmp_bing_fetch"
mkdir -p "$TMP_DIR" "$ROOT/metadata" "$ROOT/scripts"

python3 - <<'PY' > "$TMP_DIR/config.tsv"
configs = [
    ("brown_patch_褐斑病", [
        "brown patch lawn disease",
        "brown patch turf lawn",
        "brown patch grass lawn disease",
        "large brown patch lawn"
    ]),
    ("dollar_spot_币斑病", [
        "dollar spot lawn disease",
        "dollar spot turf lawn",
        "dollar spot grass lawn disease",
        "dollar spot patch lawn"
    ]),
    ("pythium_blight_腐霉枯萎病", [
        "pythium blight lawn disease",
        "pythium blight turf lawn",
        "pythium blight grass lawn disease",
        "pythium lawn patch"
    ]),
    ("red_thread_红丝病", [
        "red thread lawn disease",
        "red thread turf lawn",
        "red thread grass lawn disease",
        "red thread lawn patch"
    ]),
    ("rust_锈病", [
        "rust lawn disease",
        "turf rust lawn disease",
        "grass rust lawn disease",
        "lawn rust patch disease"
    ]),
    ("healthy_non_disease_健康或非病害", [
        "healthy green lawn backyard",
        "healthy turf lawn yard",
        "green lawn grass yard",
        "residential healthy lawn"
    ]),
]
for folder, queries in configs:
    for query in queries:
        print(f"{folder}\t{query}")
PY

extract_urls() {
  python3 - "$1" <<'PY'
import html, re, sys
from pathlib import Path

html_text = Path(sys.argv[1]).read_text("utf-8", errors="ignore")
urls = re.findall(r'murl&quot;:&quot;(.*?)&quot;', html_text)
seen = set()
for raw in urls:
    url = html.unescape(raw).replace("\\/", "/")
    if url not in seen:
        seen.add(url)
        print(url)
PY
}

is_good_url() {
  local url="$1"
  local lower="${url:l}"
  local bad_keywords=(
    "leaf" "blade" "macro" "closeup" "close-up" "microscope" "microscopic"
    "lesion" "spore" "leafspot" "leaf-spot" "leaf_spot"
  )
  local good_keywords=("lawn" "turf" "yard" "grass" "patch" "blight" "thread" "rust" "disease")

  for kw in "${bad_keywords[@]}"; do
    [[ "$lower" == *"$kw"* ]] && return 1
  done

  for kw in "${good_keywords[@]}"; do
    [[ "$lower" == *"$kw"* ]] && return 0
  done

  return 1
}

detect_ext() {
  local file_path="$1"
  local mime
  mime="$(file --mime-type -b "$file_path")"
  case "$mime" in
    image/jpeg) echo "jpg" ;;
    image/png) echo "png" ;;
    image/webp) echo "webp" ;;
    image/gif) echo "gif" ;;
    *) echo "" ;;
  esac
}

is_large_enough() {
  local file_path="$1"
  local width height
  width="$(sips -g pixelWidth "$file_path" 2>/dev/null | awk '/pixelWidth/ {print $2}')"
  height="$(sips -g pixelHeight "$file_path" 2>/dev/null | awk '/pixelHeight/ {print $2}')"
  [[ -n "${width:-}" && -n "${height:-}" ]] || return 1
  [[ "$width" -ge 250 && "$height" -ge 180 ]]
}

ensure_sources_header() {
  local sources_file="$ROOT/metadata/sources_lawn_50.tsv"
  if [[ ! -f "$sources_file" ]]; then
    printf "folder\tfile\tquery\turl\n" > "$sources_file"
  fi
}

ensure_sources_header

while IFS=$'\t' read -r folder query; do
  mkdir -p "$ROOT/$folder"
  existing_count="$(find "$ROOT/$folder" -maxdepth 1 -type f | wc -l | tr -d ' ')"
  [[ "$existing_count" -ge "$TARGET_PER_CLASS" ]] && continue

  slug="$(echo "$folder" | sed 's/[^[:alnum:]_]/_/g')"
  html_file="$TMP_DIR/${slug}_$(echo "$query" | tr ' ' '_').html"
  encoded_query="$(python3 - <<PY
import urllib.parse
print(urllib.parse.quote("$query"))
PY
)"

  curl -L --compressed "https://www.bing.com/images/search?q=${encoded_query}&form=HDRSC3" -o "$html_file" >/dev/null 2>&1 || continue

  while IFS= read -r url; do
    existing_count="$(find "$ROOT/$folder" -maxdepth 1 -type f | wc -l | tr -d ' ')"
    [[ "$existing_count" -ge "$TARGET_PER_CLASS" ]] && break

    is_good_url "$url" || continue

    url_hash="$(printf "%s" "$url" | shasum | awk '{print $1}')"
    tmp_img="$TMP_DIR/${url_hash}.bin"
    [[ -f "$tmp_img" ]] || curl -L --compressed --max-time 25 "$url" -o "$tmp_img" >/dev/null 2>&1 || {
      rm -f "$tmp_img"
      continue
    }

    ext="$(detect_ext "$tmp_img")"
    [[ -n "$ext" ]] || {
      rm -f "$tmp_img"
      continue
    }
    is_large_enough "$tmp_img" || {
      rm -f "$tmp_img"
      continue
    }

    next_num="$(printf "%03d" $((existing_count + 1)))"
    target="$ROOT/$folder/${folder%%_*}_${next_num}.${ext}"
    cp "$tmp_img" "$target"
    printf "%s\t%s\t%s\t%s\n" "$folder" "$(basename "$target")" "$query" "$url" >> "$ROOT/metadata/sources_lawn_50.tsv"
  done < <(extract_urls "$html_file")
done < "$TMP_DIR/config.tsv"

echo "Done."
