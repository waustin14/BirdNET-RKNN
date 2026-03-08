#!/bin/bash
# Install the BirdNET RKNN systemd service.
# Run as root (or with sudo) on the RK3566 board.
#
# Usage:
#   sudo bash systemd/install.sh [--prefix /opt/birdnet]

set -euo pipefail

INSTALL_PREFIX="${1:-/opt/birdnet}"
SERVICE_NAME="birdnet"
SERVICE_USER="birdnet"
CONFIG_DIR="/etc/birdnet"

# ── Helpers ───────────────────────────────────────────────────────────────────

info()  { echo "[INFO]  $*"; }
warn()  { echo "[WARN]  $*" >&2; }
die()   { echo "[ERROR] $*" >&2; exit 1; }

require_root() {
    [[ $EUID -eq 0 ]] || die "This script must be run as root (sudo)."
}

# ── Pre-flight checks ─────────────────────────────────────────────────────────

require_root

if [[ ! -f /dev/rknpu ]]; then
    warn "/dev/rknpu not found — NPU may not be enabled."
    warn "See docs/SETUP.md for NPU enable instructions."
fi

# ── Create system user ────────────────────────────────────────────────────────

if ! id -u "$SERVICE_USER" &>/dev/null; then
    info "Creating system user: $SERVICE_USER"
    useradd --system \
            --no-create-home \
            --home-dir "$INSTALL_PREFIX" \
            --shell /usr/sbin/nologin \
            --comment "BirdNET RKNN detector" \
            "$SERVICE_USER"
else
    info "User $SERVICE_USER already exists"
fi

# Add to groups needed for NPU and audio access
for grp in render video audio; do
    if getent group "$grp" &>/dev/null; then
        usermod -aG "$grp" "$SERVICE_USER"
        info "Added $SERVICE_USER to group: $grp"
    else
        warn "Group $grp does not exist — skipping"
    fi
done

# ── Install project files ─────────────────────────────────────────────────────

info "Installing project to $INSTALL_PREFIX"
mkdir -p "$INSTALL_PREFIX"/{src,models,systemd}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cp -r "$PROJECT_DIR/src/"   "$INSTALL_PREFIX/src/"
cp -r "$PROJECT_DIR/systemd/birdnet-run.sh" "$INSTALL_PREFIX/systemd/"
chmod +x "$INSTALL_PREFIX/systemd/birdnet-run.sh"

# Copy models if they exist (they won't be in git)
if ls "$PROJECT_DIR/models/"*.rknn &>/dev/null 2>&1; then
    cp "$PROJECT_DIR/models/"*.rknn "$INSTALL_PREFIX/models/" 2>/dev/null || true
    info "Copied RKNN model(s)"
fi
if ls "$PROJECT_DIR/models/"*.txt &>/dev/null 2>&1; then
    cp "$PROJECT_DIR/models/"*.txt  "$INSTALL_PREFIX/models/" 2>/dev/null || true
    info "Copied label file(s)"
fi
if ls "$PROJECT_DIR/models/"*.npz &>/dev/null 2>&1; then
    cp "$PROJECT_DIR/models/"*.npz  "$INSTALL_PREFIX/models/" 2>/dev/null || true
    info "Copied location mask(s)"
fi

chown -R "$SERVICE_USER:$SERVICE_USER" "$INSTALL_PREFIX"

# ── Install config ────────────────────────────────────────────────────────────

mkdir -p "$CONFIG_DIR"

if [[ -f "$CONFIG_DIR/birdnet.conf" ]]; then
    warn "$CONFIG_DIR/birdnet.conf already exists — not overwriting"
    warn "Compare with $SCRIPT_DIR/birdnet.conf if needed"
else
    cp "$SCRIPT_DIR/birdnet.conf" "$CONFIG_DIR/birdnet.conf"
    chmod 640 "$CONFIG_DIR/birdnet.conf"
    chown root:"$SERVICE_USER" "$CONFIG_DIR/birdnet.conf"
    info "Installed config to $CONFIG_DIR/birdnet.conf"
    info "Edit $CONFIG_DIR/birdnet.conf before starting the service"
fi

# ── Install systemd unit ──────────────────────────────────────────────────────

cp "$SCRIPT_DIR/birdnet.service" /etc/systemd/system/birdnet.service
chmod 644 /etc/systemd/system/birdnet.service

systemctl daemon-reload
systemctl enable "$SERVICE_NAME"

info ""
info "Installation complete."
info ""
info "Next steps:"
info "  1. Edit $CONFIG_DIR/birdnet.conf to set your model paths and location."
info "  2. Copy your RKNN model to $INSTALL_PREFIX/models/"
info "  3. (Optional) Generate a location mask:"
info "       python3 $PROJECT_DIR/tools/compute_location_probs.py \\"
info "           --lat <LAT> --lon <LON> --model models/meta-model.tflite \\"
info "           --output $INSTALL_PREFIX/models/location.npz"
info "  4. Start the service:"
info "       sudo systemctl start birdnet"
info "  5. Watch logs:"
info "       journalctl -u birdnet -f"
