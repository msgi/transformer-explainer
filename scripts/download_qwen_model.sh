#!/usr/bin/env bash
# 下载 Qwen2.5-0.5B-Instruct INT8 ONNX 基础模型（并发 HTTP Range，可断点重试）。
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$DIR/model/onnx-community/Qwen2.5-0.5B-Instruct/onnx/model_quantized.onnx}"
PARTS="${PARTS:-$DIR/model/parts}"
URL="${MODEL_URL:-https://hf-mirror.com/onnx-community/Qwen2.5-0.5B-Instruct/resolve/main/onnx/model_quantized.onnx?download=true}"
EXPECTED_SIZE=512096557
N="${CHUNKS:-8}"

file_size() {
	wc -c <"$1" | tr -d ' '
}

rm -rf "$PARTS"
mkdir -p "$PARTS" "$(dirname "$OUT")"

CHUNK=$(((EXPECTED_SIZE + N - 1) / N))
for i in $(seq 0 $((N - 1))); do
	START=$((i * CHUNK))
	END=$((START + CHUNK - 1))
	if [ "$END" -ge "$EXPECTED_SIZE" ]; then END=$((EXPECTED_SIZE - 1)); fi
	(
		for attempt in 1 2 3 4 5 6; do
			curl -sL --retry 3 --retry-all-errors --max-time 600 -r "${START}-${END}" \
				-o "$PARTS/part$i" "$URL" && break
			sleep 2
		done
	) &
done
wait

TOTAL=0
for i in $(seq 0 $((N - 1))); do
	SZ=$(file_size "$PARTS/part$i")
	TOTAL=$((TOTAL + SZ))
done
echo "parts total bytes: $TOTAL (expected $EXPECTED_SIZE)"

cat "$(printf '%s\n' "$PARTS"/part* | sort -V)" >"$OUT"
FINAL=$(file_size "$OUT")
echo "final bytes: $FINAL"
if [ "$FINAL" -ne "$EXPECTED_SIZE" ]; then
	echo "size mismatch: $FINAL != $EXPECTED_SIZE" >&2
	exit 1
fi

rm -rf "$PARTS" "$DIR/model/onnx-community/Qwen2.5-0.5B-Instruct/.cache"
ls -lh "$OUT"
