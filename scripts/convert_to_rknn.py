#!/usr/bin/env python3
"""
BirdNET CNN to RKNN Conversion Script

This script converts the extracted BirdNET CNN model (ONNX format) to RKNN 
for deployment on Rockchip NPUs (RK3566, RK3568, RK3588, etc.)

Requirements:
- rknn-toolkit2 (install from https://github.com/airockchip/rknn-toolkit2)
- numpy

Usage:
    # FP16 conversion (recommended first)
    python birdnet_rknn_convert.py --model birdnet_cnn.onnx \
                                   --output birdnet_cnn.rknn \
                                   --target rk3566

    # INT8 conversion (requires calibration data)
    python birdnet_rknn_convert.py --model birdnet_cnn.onnx \
                                   --output birdnet_cnn_int8.rknn \
                                   --target rk3566 \
                                   --quantization int8 \
                                   --calibration-data ./calibration_data/calibration_list.txt
"""

import argparse
import numpy as np
import os


# BirdNET CNN input shape after spectrogram extraction
# (batch, height, width, channels) = (1, 96, 512, 2)
INPUT_SHAPE = [1, 96, 512, 2]
INPUT_NAME = 'spectrogram_input'


def create_calibration_data(num_samples=50, output_dir='./calibration_data'):
    """
    Generate synthetic calibration spectrograms for INT8 quantization.
    
    BirdNET CNN expects input shape: (1, 96, 512, 2) - dual channel mel spectrogram
    
    For better quantization accuracy, replace with real spectrograms
    from actual bird recordings.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    calibration_files = []
    
    print(f"Generating {num_samples} calibration samples...")
    print(f"Input shape: {INPUT_SHAPE}")
    
    for i in range(num_samples):
        # Generate random spectrogram-like data
        # Simulating normalized mel spectrogram values (typically -1 to 1 or 0 to 1)
        # Using varied patterns to capture data distribution
        
        if i % 3 == 0:
            # Random noise
            fake_spectrogram = np.random.randn(*INPUT_SHAPE[1:]).astype(np.float32) * 0.5
        elif i % 3 == 1:
            # Structured pattern (harmonic-like)
            t = np.linspace(0, 10, INPUT_SHAPE[2])
            f = np.linspace(0, 1, INPUT_SHAPE[1])
            T, F = np.meshgrid(t, f)
            pattern = np.sin(2 * np.pi * F * 3 + T) * np.exp(-F * 2)
            fake_spectrogram = np.stack([pattern, pattern * 0.8], axis=-1).astype(np.float32)
        else:
            # Sparse pattern (bird call-like)
            fake_spectrogram = np.random.randn(*INPUT_SHAPE[1:]).astype(np.float32) * 0.1
            # Add some "bird call" energy in random frequency bands
            for _ in range(np.random.randint(1, 5)):
                freq_start = np.random.randint(10, 80)
                freq_width = np.random.randint(3, 15)
                time_start = np.random.randint(0, 400)
                time_width = np.random.randint(20, 100)
                fake_spectrogram[freq_start:freq_start+freq_width, 
                                time_start:time_start+time_width, :] += np.random.rand() * 2
        
        # Save as numpy file
        filepath = os.path.join(output_dir, f'calibration_{i:03d}.npy')
        np.save(filepath, fake_spectrogram)
        calibration_files.append(filepath)
    
    # Write calibration file list
    list_file = os.path.join(output_dir, 'calibration_list.txt')
    with open(list_file, 'w') as f:
        for filepath in calibration_files:
            f.write(filepath + '\n')
    
    print(f"✓ Generated {num_samples} calibration samples in {output_dir}")
    print(f"✓ Calibration list: {list_file}")
    print("\n⚠ WARNING: These are synthetic samples.")
    print("  For best INT8 accuracy, replace with real mel spectrograms.")
    
    return list_file


def convert_to_rknn(
    model_path: str,
    output_path: str,
    target_platform: str = 'rk3566',
    quantization: str = 'w16a16i',
    calibration_data: str = None,
):
    """
    Convert ONNX model to RKNN format.
    
    Args:
        model_path: Path to ONNX model
        output_path: Output path for RKNN model
        target_platform: Target Rockchip platform
        quantization: 'fp16' or 'int8'
        calibration_data: Path to calibration list file (required for int8)
    
    Returns:
        bool: True if conversion successful
    """
    from rknn.api import RKNN
    
    # Detect model format
    is_onnx = model_path.endswith('.onnx')
    is_tflite = model_path.endswith('.tflite')
    
    print(f"\n{'='*60}")
    print("BirdNET CNN to RKNN Conversion")
    print(f"{'='*60}")
    print(f"Input model: {model_path}")
    print(f"Output model: {output_path}")
    print(f"Target platform: {target_platform}")
    print(f"Quantization: {quantization}")
    print(f"Input shape: {INPUT_SHAPE}")
    
    # Initialize RKNN object
    rknn = RKNN(verbose=True)
    
    # Configure RKNN
    print('\n--> Configuring RKNN')
    

    # Set dynamic shape (batch sizes)
    # dynamic_shapes = []
    # for i in range(1, 11):
    #    dynamic_shapes.append([[i, 96, 512, 2]])
    # For the extracted BirdNET CNN, the batch normalization layer handles
    # the normalization, so we use identity transform (mean=0, std=1)
    rknn.config(
        target_platform=target_platform,
        quantized_dtype=quantization,
        optimization_level=3,
        # dynamic_input=dynamic_shapes
    )
    
    # Load model
    print('\n--> Loading model')
    if is_onnx:
        # ret = rknn.load_onnx(model=model_path, input_size_list=dynamic_shapes)
        ret = rknn.load_onnx(model=model_path)
    elif is_tflite:
        ret = rknn.load_tflite(model=model_path)
    else:
        print(f"ERROR: Unsupported model format. Use .onnx or .tflite")
        return False
    
    if ret != 0:
        print('Failed to load model')
        return False
    
    # Build RKNN model
    print('\n--> Building RKNN model')
    
    if quantization == 'int8':
        if calibration_data is None:
            print("ERROR: INT8 quantization requires calibration data")
            print("Generate with: python birdnet_rknn_convert.py --generate-calibration")
            print("Or use: --quantization fp16")
            rknn.release()
            return False
        
        if not os.path.exists(calibration_data):
            print(f"ERROR: Calibration file not found: {calibration_data}")
            rknn.release()
            return False
        
        ret = rknn.build(do_quantization=True, dataset=calibration_data)
    else:
        # FP16 - no calibration needed
        ret = rknn.build(do_quantization=False)
    
    if ret != 0:
        print('Failed to build RKNN model')
        rknn.release()
        return False
    
    # Export RKNN model
    print('\n--> Exporting RKNN model')
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Failed to export RKNN model')
        rknn.release()
        return False
    
    print(f'\n✓ Successfully exported: {output_path}')
    
    # Get file size
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f'  Model size: {size_mb:.1f} MB')
    
    rknn.release()
    return True


def test_rknn_simulator(rknn_model_path: str, test_input: np.ndarray = None):
    """
    Test the converted model using RKNN-Toolkit2's simulator.
    Runs on x86 dev machine without actual hardware.
    """
    from rknn.api import RKNN
    
    print(f"\n{'='*60}")
    print("Testing RKNN Model (Simulator)")
    print(f"{'='*60}")
    
    rknn = RKNN()
    
    print('--> Loading RKNN model')
    ret = rknn.load_rknn(rknn_model_path)
    if ret != 0:
        print('Failed to load RKNN model')
        return None
    
    # Initialize runtime in simulator mode
    print('--> Initializing runtime (simulator)')
    ret = rknn.init_runtime(target=None)  # None = simulator mode
    if ret != 0:
        print('Failed to init runtime')
        rknn.release()
        return None
    
    # Create test input if not provided
    if test_input is None:
        print(f'--> Generating random test input: {INPUT_SHAPE}')
        test_input = np.random.randn(*INPUT_SHAPE).astype(np.float32)
    
    # Run inference
    print('--> Running inference')
    outputs = rknn.inference(inputs=[test_input])
    
    if outputs is not None:
        output = outputs[0]
        print(f'\n✓ Inference successful!')
        print(f'  Output shape: {output.shape}')
        print(f'  Output dtype: {output.dtype}')
        
        # Show top predictions
        flat = output.flatten()
        top_indices = np.argsort(flat)[-5:][::-1]
        top_scores = flat[top_indices]
        
        print(f'\n  Top 5 predictions:')
        for idx, score in zip(top_indices, top_scores):
            print(f'    Class {idx}: {score:.4f}')
    else:
        print('✗ Inference failed')
    
    rknn.release()
    return outputs


def main():
    parser = argparse.ArgumentParser(
        description='Convert BirdNET CNN (ONNX) to RKNN format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # FP16 conversion (recommended first step)
    python birdnet_rknn_convert.py --model birdnet_cnn.onnx \\
                                   --output birdnet_cnn_fp16.rknn \\
                                   --target rk3566

    # Generate calibration data for INT8
    python birdnet_rknn_convert.py --generate-calibration --num-samples 100

    # INT8 conversion (smaller/faster, needs calibration)
    python birdnet_rknn_convert.py --model birdnet_cnn.onnx \\
                                   --output birdnet_cnn_int8.rknn \\
                                   --target rk3566 \\
                                   --quantization int8 \\
                                   --calibration-data ./calibration_data/calibration_list.txt

    # Test converted model in simulator
    python birdnet_rknn_convert.py --test birdnet_cnn_fp16.rknn
        """
    )
    
    parser.add_argument('--model', type=str, help='Path to ONNX model')
    parser.add_argument('--output', type=str, default='birdnet_cnn.rknn',
                        help='Output RKNN model path')
    parser.add_argument('--target', type=str, default='rk3566',
                        choices=['rk3566', 'rk3568', 'rk3588', 'rk3588s', 'rv1103', 'rv1106'],
                        help='Target Rockchip platform')
    parser.add_argument('--quantization', type=str, default='w16a16i',
                        choices=['w8a8', 'w8a16', 'w16a16i', 'w16a16i_dfp', 'w4a16'],
                        help='Quantization type')
    parser.add_argument('--calibration-data', type=str,
                        help='Path to calibration list file (for int8)')
    parser.add_argument('--generate-calibration', action='store_true',
                        help='Generate calibration data')
    parser.add_argument('--num-samples', type=int, default=50,
                        help='Number of calibration samples')
    parser.add_argument('--test', type=str,
                        help='Test RKNN model in simulator')
    
    args = parser.parse_args()
    
    # Generate calibration data
    if args.generate_calibration:
        create_calibration_data(num_samples=args.num_samples)
        return
    
    # Test model
    if args.test:
        test_rknn_simulator(args.test)
        return
    
    # Convert model
    if not args.model:
        parser.print_help()
        print("\nERROR: --model required for conversion")
        return
    
    if not os.path.exists(args.model):
        print(f"ERROR: Model file not found: {args.model}")
        return
    
    success = convert_to_rknn(
        model_path=args.model,
        output_path=args.output,
        target_platform=args.target,
        quantization=args.quantization,
        calibration_data=args.calibration_data,
    )
    
    if success:
        print(f"\n{'='*60}")
        print("NEXT STEPS")
        print(f"{'='*60}")
        print(f"1. Test in simulator:")
        print(f"   python birdnet_rknn_convert.py --test {args.output}")
        print(f"\n2. Copy to your RK3566 board:")
        print(f"   scp {args.output} user@board:/path/to/models/")
        print(f"\n3. On the board, install runtime:")
        print(f"   pip install rknn-toolkit-lite2")
        print(f"\n4. Run inference with birdnet_rknn_inference.py")


if __name__ == '__main__':
    main()
