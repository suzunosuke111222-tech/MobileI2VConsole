#!/usr/bin/env bash
# Generate real videos from a real image with the exported ONNX models and
# verify every output.  Usage: run_video_tests.sh MODELS_DIR IMAGE OUT_DIR "SPEC SPEC ..."
#   SPEC = preset:orientation:frames:precision:sampler:steps   e.g. 360p:landscape:17:int8:flow_euler:30
set -euo pipefail
MODELS=$1; IMAGE=$2; OUT=$3; SPECS=$4
HERE=$(cd "$(dirname "$0")/../convert" && pwd)
mkdir -p "$OUT"
summary="$OUT/summary.md"
echo "| run | frames | size | time (s) | VAE round-trip PSNR | first-frame PSNR | last-frame PSNR | motion (max mean abs diff vs f0) | result |" > "$summary"
echo "|---|---|---|---|---|---|---|---|---|" >> "$summary"
fail=0
for spec in $SPECS; do
  IFS=: read -r preset orient frames prec sampler steps <<< "$spec"
  name="${preset}_${orient}_${frames}f_${prec}_${sampler}${steps}"
  dir="$OUT/$name"
  echo "::group::$name"
  python "$HERE/run_pipeline.py" --models "$MODELS" --image "$IMAGE" --preset "$preset" --orientation "$orient" \
      --frames "$frames" --precision "$prec" --sampler "$sampler" --steps "$steps" --seed 42 --out "$dir"
  W=$(python -c "import json;print(json.load(open('$dir/meta.json'))['out_w'])")
  H=$(python -c "import json;print(json.load(open('$dir/meta.json'))['out_h'])")
  PH=$(python -c "import json;m=json.load(open('$dir/meta.json'));print(f\"{m['pixel_h']}x{m['pixel_w']}\")")
  T=$(python -c "import json;print(json.load(open('$dir/meta.json'))['total_s'])")
  V=$(python -c "import json;print(json.load(open('$dir/meta.json'))['vae_roundtrip_psnr_vs_input'])")
  if python "$HERE/verify_video.py" "$dir/video.mp4" --frames "$frames" --width "$W" --height "$H" \
       --input-rgb "$dir/input.rgb" --input-size "$PH" --vae-ceiling "$V" --json "$dir/verify.json"; then ok=PASS; else ok=FAIL; fail=1; fi
  P=$(python -c "import json;print(json.load(open('$dir/verify.json')).get('first_frame_psnr_vs_input'))")
  M=$(python -c "import json;print(max(json.load(open('$dir/verify.json'))['mean_abs_diff_vs_first']))")
  L=$(python -c "import json;print(json.load(open('$dir/verify.json')).get('last_frame_psnr_vs_input'))")
  echo "| $name | $frames | ${W}x${H} | $T | $V | $P | $L | $M | $ok |" >> "$summary"
  # small preview in the log (artifact downloads are not always possible)
  python -c "
from PIL import Image; import base64, io
im = Image.open('$dir/contact_sheet.jpg'); im.thumbnail((1400, 400))
b = io.BytesIO(); im.save(b, 'JPEG', quality=80); print('CONTACT_SHEET_B64 $name ' + base64.b64encode(b.getvalue()).decode())"
  echo "::endgroup::"
done
cat "$summary"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$summary" >> "$GITHUB_STEP_SUMMARY"
exit $fail
