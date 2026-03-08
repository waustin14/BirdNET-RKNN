#!/bin/bash
# BirdNET RKNN detector launcher
# Reads /etc/birdnet/birdnet.conf and builds the detector command.
# This indirection is needed because systemd ExecStart does not support
# conditional arguments (e.g. optional --location-mask).

set -euo pipefail

CONFIG_FILE="/etc/birdnet/birdnet.conf"

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: config file not found: $CONFIG_FILE" >&2
    exit 1
fi

# shellcheck source=/dev/null
source "$CONFIG_FILE"

BIRDNET_DIR="${BIRDNET_DIR:-/opt/birdnet}"
BIRDNET_MODEL="${BIRDNET_MODEL:-${BIRDNET_DIR}/models/birdnet_cnn.rknn}"
BIRDNET_LABELS="${BIRDNET_LABELS:-${BIRDNET_DIR}/models/birdnet_labels.txt}"
BIRDNET_INTERVAL="${BIRDNET_INTERVAL:-1.0}"
BIRDNET_MIN_CONFIDENCE="${BIRDNET_MIN_CONFIDENCE:-0.1}"
BIRDNET_TOP_K="${BIRDNET_TOP_K:-5}"
BIRDNET_LOCATION_MASK="${BIRDNET_LOCATION_MASK:-}"
BIRDNET_MIC_DEVICE="${BIRDNET_MIC_DEVICE:-}"

ARGS=(
    "${BIRDNET_DIR}/src/detector.py"
    --model       "$BIRDNET_MODEL"
    --labels      "$BIRDNET_LABELS"
    --interval    "$BIRDNET_INTERVAL"
    --min-confidence "$BIRDNET_MIN_CONFIDENCE"
    --top-k       "$BIRDNET_TOP_K"
    --realtime
)

if [[ -n "$BIRDNET_LOCATION_MASK" ]]; then
    ARGS+=(--location-mask "$BIRDNET_LOCATION_MASK")
fi

if [[ -n "$BIRDNET_MIC_DEVICE" ]]; then
    ARGS+=(--device "$BIRDNET_MIC_DEVICE")
fi

exec python3 "${ARGS[@]}"
