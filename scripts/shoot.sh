#!/bin/sh
# Re-shoots the three dossier screenshots from out/dashboard with headless Chrome (1440x1440 viewport),
# saved as JPEG so each stays inside the 300-350 KB budget. Usage: sh scripts/shoot.sh [detail-slug]
set -e
cd "$(dirname "$0")/.."
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PAGE="file://$PWD/out/dashboard/index.html"
SLUG="${1:-marginfi-lending}"
TMP="$(mktemp -d)"
shot() {
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
    --window-size=1440,1440 --virtual-time-budget=3000 --screenshot="$TMP/$1.png" "$PAGE$2" >/dev/null 2>&1
  q=82
  while :; do
    sips -s format jpeg -s formatOptions $q "$TMP/$1.png" --out "screenshots/$1.jpg" >/dev/null
    [ "$(wc -c < "screenshots/$1.jpg")" -le 340000 ] || [ $q -le 50 ] && break
    q=$((q - 6))
  done
  echo "screenshots/$1.jpg $(wc -c < "screenshots/$1.jpg") bytes (q=$q)"
}
rm -f screenshots/*.png screenshots/*.jpg
shot 1-board ""
shot 2-detail "#p=$SLUG"
shot 3-filtered "#scope=early&verdict=FARM&sort=hr"
rm -rf "$TMP"
