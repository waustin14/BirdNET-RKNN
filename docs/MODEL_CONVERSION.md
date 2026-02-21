# Model Conversion Guide

This guide covers converting the BirdNET Keras model to RKNN format for Rockchip NPU.

## Overview

```
Keras H5 (audio-model.h5)
    ↓ extract_cnn_from_keras.py
ONNX (birdnet_cnn.onnx)
    ↓ fix_onnx_batch_dim.py
ONNX static (birdnet_cnn_static.onnx)
    ↓ convert_to_rknn.py
RKNN (birdnet_cnn.rknn)
```

## Prerequisites

Development machine (x86_64):
```bash
pip install tensorflow>=2.10 onnx onnxruntime tf2onnx
pip install rknn-toolkit2  # From Rockchip wheel
```

## Step 1: Obtain BirdNET Models

Download from [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer):

```bash
# Clone repo or download checkpoints
git clone https://github.com/birdnet-team/BirdNET-Analyzer.git
cd BirdNET-Analyzer/checkpoints/V2.4/
```

You need:
- `BirdNET_GLOBAL_6K_V2.4_Model_FP32.h5` (audio model)
- `BirdNET_GLOBAL_6K_V2.4_MData_Model_FP32.tflite` (meta model)
- `BirdNET_GLOBAL_6K_V2.4_Labels.txt`

## Step 2: Extract CNN from Keras

The full BirdNET model includes mel spectrogram layers that can't run on NPU. We extract just the CNN portion:

```bash
python scripts/extract_cnn_from_keras.py \
    --model audio-model.h5 \
    --custom-layer MelSpecLayerSimple.py \
    --cut-after 3 \
    --output-onnx birdnet_cnn.onnx \
    --analyze-only  # First run to see layer structure
```

Key options:
- `--cut-after 3`: Cut after concatenate layer (includes BatchNorm)
- `--analyze-only`: Print layer structure without extracting

## Step 3: Fix ONNX Batch Dimension

RKNN requires static input shapes:

```bash
python scripts/fix_onnx_batch_dim.py \
    birdnet_cnn.onnx \
    -o birdnet_cnn_static.onnx
```

Verify with Netron:
```bash
pip install netron
netron birdnet_cnn_static.onnx
```

Expected input shape: `(1, 96, 512, 2)` NHWC

## Step 4: Convert to RKNN

```bash
python scripts/convert_to_rknn.py \
    --model birdnet_cnn_static.onnx \
    --output birdnet_cnn.rknn \
    --target rk3566 \
    --dtype fp16
```

Options:
- `--target`: rk3566, rk3568, or rk3588
- `--dtype`: fp16 (recommended) or int8 (requires calibration data)

## Step 5: Verify Conversion

Test in RKNN simulator:

```bash
python scripts/convert_to_rknn.py \
    --model birdnet_cnn_static.onnx \
    --test \
    --test-input test_spectrogram.npy
```

## Important: Input Format

The RKNN toolkit has a quirk with input shapes. Even though the ONNX model is NHWC `(1, 96, 512, 2)`, RKNN expects:

```python
# Preprocessing outputs: (1, 96, 512, 2) NHWC
# RKNN expects: (1, 512, 2, 96)
spectrogram = np.transpose(spectrogram, (0, 2, 3, 1))
```

This transpose is handled in `src/detector.py`.

## Troubleshooting

### "Unknown op target: 0" warnings
These can be ignored - the model still works.

### Segmentation fault during conversion
Try:
- Reduce `optimization_level` to 1
- Use `single_core_mode=True`
- Update rknn-toolkit2 to latest version

### Wrong predictions
- Verify input shape is `(1, 512, 2, 96)` after transpose
- Check preprocessing parameters match BirdNET exactly
- Test ONNX model with same input first

## Preprocessing Parameters

Must match BirdNET exactly:

| Parameter | SPEC1 (Low freq) | SPEC2 (Broad freq) |
|-----------|------------------|-------------------|
| frame_length | 2048 | 1024 |
| frame_step | 278 | 280 |
| n_mels | 96 | 96 |
| fmin | 0 Hz | 500 Hz |
| fmax | 3000 Hz | 15000 Hz |
| mag_scale | 1.211 | 1.447 |

See `src/preprocessing.py` for implementation.
