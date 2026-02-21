# Hardware Setup

## Supported Hardware

- **Tested:** Radxa Zero 3W (RK3566)
- **Should work:** Any RK3566, RK3568, or RK3588 board

## Operating System

Ubuntu 22.04 or 24.04 with Rockchip kernel (e.g., [ubuntu-rockchip](https://github.com/Joshua-Riek/ubuntu-rockchip))

## Enabling the NPU Driver

### 1. Check Current Status

```bash
# Check if NPU is enabled
dmesg | grep -i npu

# Check for device node
ls -la /dev/rknpu* 2>/dev/null || echo "NPU device not found"

# Check if driver module is loaded
lsmod | grep rknpu
```

### 2. Enable NPU Overlay

For Ubuntu Rockchip with extlinux boot:

```bash
# Find available overlays
find /usr/lib/firmware -name "*npu*"

# Edit boot config
sudo nano /boot/extlinux/extlinux.conf
```

Add `fdtoverlays` line after `fdtdir`:

```
label l0
    menu label Ubuntu 24.04
    linux /boot/vmlinuz
    initrd /boot/initrd.img
    fdtdir /lib/firmware/6.1.0-xxx/device-tree/
    fdtoverlays /lib/firmware/6.1.0-xxx/device-tree/rockchip/overlay/rk3568-npu-enable.dtbo
    append root=UUID=xxx rootwait rw
```

### 3. Reboot and Verify

```bash
sudo reboot

# After reboot
dmesg | grep -i npu
# Should see: RKNPU fde40000.npu: RKNPU: rknpu iommu is enabled
```

### 4. Set Permissions (if needed)

```bash
sudo usermod -aG video $USER
sudo usermod -aG render $USER

# Or create udev rule
echo 'KERNEL=="rknpu", MODE="0666"' | sudo tee /etc/udev/rules.d/99-rknpu.rules
sudo udevadm control --reload-rules
```

## Installing RKNN-Toolkit-Lite2

On the RK3566 board:

```bash
# Download wheel from Rockchip
# https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit-lite2/packages

pip install rknn_toolkit_lite2-2.3.0-cp310-cp310-linux_aarch64.whl
```

## Audio Setup

### USB Microphone

```bash
# List audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"

# Test recording
arecord -D plughw:1,0 -f S16_LE -r 48000 -c 1 -d 5 test.wav
```

### ALSA Configuration (optional)

Create `~/.asoundrc` for default device:

```
pcm.!default {
    type plug
    slave.pcm "hw:1,0"
}
```

## Power Considerations

For solar-powered deployments:

| Component | Power |
|-----------|-------|
| RK3566 idle | ~2W |
| NPU inference | ~1-1.5W |
| USB mic | ~0.1W |
| **Total (continuous)** | ~3-4W |
| **Average (1s interval)** | ~2.5W |

With 20W solar panel and appropriate battery, continuous operation is feasible.
