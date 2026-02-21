#!/usr/bin/env python3
"""
BirdNET ONNX Model Test Script

Tests the extracted BirdNET CNN model with audio input.
Runs preprocessing on CPU, inference via ONNX Runtime.

Usage:
    python birdnet_test_onnx.py audio.wav --model birdnet_cnn.onnx --labels labels.txt
    
Requirements:
    pip install onnxruntime numpy librosa
"""

import argparse
import numpy as np
import os
import sys


def load_labels(labels_path: str) -> list:
    """
    Load BirdNET species labels.
    
    The labels file should have one species per line in format:
        Scientific name_Common name
    """
    if not os.path.exists(labels_path):
        print(f"Warning: Labels file not found: {labels_path}")
        return None
    
    with open(labels_path, 'r', encoding='utf-8') as f:
        labels = [line.strip() for line in f if line.strip()]
    
    return labels


def format_label(label: str) -> str:
    """Format a BirdNET label for display."""
    if '_' in label:
        parts = label.split('_')
        scientific = parts[0]
        common = '_'.join(parts[1:])
        return f"{common} ({scientific})"
    return label


def run_inference(
    audio_path: str,
    model_path: str,
    labels_path: str = None,
    top_k: int = 5,
    min_confidence: float = 0.0,
):
    """
    Run BirdNET inference on an audio file.
    
    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        model_path: Path to ONNX model
        labels_path: Path to labels file (optional)
        top_k: Number of top predictions to show
        min_confidence: Minimum confidence threshold
    """
    import onnxruntime as ort
    
    # Import preprocessing
    from birdnet_preprocessing import BirdNETPreprocessor
    
    print(f"{'='*60}")
    print("BirdNET ONNX Inference Test")
    print(f"{'='*60}")
    print(f"Audio: {audio_path}")
    print(f"Model: {model_path}")
    
    # Load labels if provided
    labels = None
    if labels_path:
        labels = load_labels(labels_path)
        if labels:
            print(f"Labels: {len(labels)} species loaded")
    
    # Initialize preprocessor
    print("\n--> Initializing preprocessor...")
    preprocessor = BirdNETPreprocessor()
    
    # Load and preprocess audio
    print("--> Loading and preprocessing audio...")
    try:
        spectrogram = preprocessor.process_file(audio_path)
    except Exception as e:
        print(f"Error loading audio: {e}")
        sys.exit(1)
    
    print(f"    Spectrogram shape: {spectrogram.shape}")
    print(f"    Value range: [{spectrogram.min():.4f}, {spectrogram.max():.4f}]")
    
    # Load ONNX model
    print("\n--> Loading ONNX model...")
    try:
        # Use CPU execution provider
        session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Get input/output info
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    print(f"    Input: {input_info.name} {input_info.shape}")
    print(f"    Output: {output_info.name} {output_info.shape}")
    
    # Check if model expects NCHW format (batch, channels, height, width)
    input_shape = input_info.shape
    if len(input_shape) == 4:
        # Check if channels dimension is at position 1 (NCHW) or 3 (NHWC)
        if input_shape[1] == 2 or (isinstance(input_shape[1], str) and input_shape[3] != 2):
            # Model expects NCHW, convert from NHWC
            print("    Converting input from NHWC to NCHW format...")
            spectrogram = np.transpose(spectrogram, (0, 3, 1, 2))
            print(f"    New shape: {spectrogram.shape}")
    
    # Run inference
    print("\n--> Running inference...")
    import time
    start_time = time.time()
    
    outputs = session.run(
        [output_info.name],
        {input_info.name: spectrogram}
    )
    
    inference_time = (time.time() - start_time) * 1000
    print(f"    Inference time: {inference_time:.1f} ms")
    
    # Process outputs
    predictions = outputs[0].flatten()
    print(f"    Output shape: {outputs[0].shape}")
    print(f"    Num classes: {len(predictions)}")
    
    # Apply softmax if outputs look like logits (large values)
    if predictions.max() > 10 or predictions.min() < -10:
        print("    Applying softmax to logits...")
        exp_preds = np.exp(predictions - predictions.max())
        predictions = exp_preds / exp_preds.sum()
    
    # Get top predictions
    top_indices = np.argsort(predictions)[-top_k:][::-1]
    top_scores = predictions[top_indices]
    
    # Display results
    print(f"\n{'='*60}")
    print(f"Top {top_k} Predictions")
    print(f"{'='*60}")
    
    for i, (idx, score) in enumerate(zip(top_indices, top_scores)):
        if score < min_confidence:
            continue
        
        if labels and idx < len(labels):
            species = format_label(labels[idx])
        else:
            species = f"Class {idx}"
        
        bar_length = int(score * 40)
        bar = '█' * bar_length + '░' * (40 - bar_length)
        
        print(f"{i+1}. {species}")
        print(f"   [{bar}] {score*100:.1f}%")
        print()
    
    return predictions, top_indices, top_scores


def process_long_audio(
    audio_path: str,
    model_path: str,
    labels_path: str = None,
    top_k: int = 5,
    overlap: float = 0.0,
):
    """
    Process audio longer than 3 seconds by chunking.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to ONNX model
        labels_path: Path to labels file
        top_k: Number of top predictions per chunk
        overlap: Overlap between chunks (0.0 to 1.0)
    """
    import onnxruntime as ort
    import librosa
    from birdnet_preprocessing import BirdNETPreprocessor
    
    print(f"{'='*60}")
    print("BirdNET Long Audio Processing")
    print(f"{'='*60}")
    
    # Load labels
    labels = load_labels(labels_path) if labels_path else None
    
    # Load full audio
    print(f"\n--> Loading audio: {audio_path}")
    audio, sr = librosa.load(audio_path, sr=48000, mono=True)
    duration = len(audio) / sr
    print(f"    Duration: {duration:.1f} seconds")
    print(f"    Samples: {len(audio)}")
    
    # Initialize
    preprocessor = BirdNETPreprocessor()
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    
    # Chunk parameters
    chunk_samples = 144000  # 3 seconds
    hop_samples = int(chunk_samples * (1 - overlap))
    
    # Process chunks
    all_detections = []
    chunk_idx = 0
    
    print(f"\n--> Processing {int(np.ceil(len(audio) / hop_samples))} chunks...")
    
    for start in range(0, len(audio) - chunk_samples + 1, hop_samples):
        chunk = audio[start:start + chunk_samples]
        chunk_time = start / sr
        
        # Preprocess
        spectrogram = preprocessor.process(chunk)
        
        # Check format
        input_shape = input_info.shape
        if len(input_shape) == 4 and (input_shape[1] == 2 or input_shape[3] != 2):
            spectrogram = np.transpose(spectrogram, (0, 3, 1, 2))
        
        # Inference
        outputs = session.run([output_info.name], {input_info.name: spectrogram})
        predictions = outputs[0].flatten()
        
        # Softmax if needed
        if predictions.max() > 10 or predictions.min() < -10:
            exp_preds = np.exp(predictions - predictions.max())
            predictions = exp_preds / exp_preds.sum()
        
        # Get top predictions
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        
        for idx in top_indices:
            score = predictions[idx]
            if score > 0.1:  # Minimum threshold
                all_detections.append({
                    'time': chunk_time,
                    'end_time': chunk_time + 3.0,
                    'class_idx': idx,
                    'score': score,
                    'label': labels[idx] if labels and idx < len(labels) else f"Class {idx}"
                })
        
        chunk_idx += 1
    
    # Sort by score and deduplicate
    all_detections.sort(key=lambda x: x['score'], reverse=True)
    
    # Display results
    print(f"\n{'='*60}")
    print("Detections Summary")
    print(f"{'='*60}")
    
    seen_species = set()
    for det in all_detections[:20]:  # Top 20 overall
        species = det['label']
        if species in seen_species:
            continue
        seen_species.add(species)
        
        display_name = format_label(species)
        print(f"\n{display_name}")
        print(f"  Time: {det['time']:.1f}s - {det['end_time']:.1f}s")
        print(f"  Confidence: {det['score']*100:.1f}%")
    
    return all_detections


def main():
    parser = argparse.ArgumentParser(
        description='Test BirdNET ONNX model with audio input',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic inference (3-second audio)
    python birdnet_test_onnx.py bird_song.wav --model birdnet_cnn.onnx
    
    # With species labels
    python birdnet_test_onnx.py bird_song.wav --model birdnet_cnn.onnx --labels BirdNET_GLOBAL_6K_V2.4_Labels.txt
    
    # Process longer audio file
    python birdnet_test_onnx.py long_recording.wav --model birdnet_cnn.onnx --labels labels.txt --long
    
    # Show more predictions
    python birdnet_test_onnx.py audio.wav --model birdnet_cnn.onnx --top-k 10
        """
    )
    
    parser.add_argument('audio', help='Input audio file (wav, mp3, flac, etc.)')
    parser.add_argument('--model', '-m', required=True, help='Path to ONNX model')
    parser.add_argument('--labels', '-l', help='Path to labels file')
    parser.add_argument('--top-k', '-k', type=int, default=5, help='Number of top predictions (default: 5)')
    parser.add_argument('--min-confidence', '-c', type=float, default=0.0, help='Minimum confidence threshold')
    parser.add_argument('--long', action='store_true', help='Process long audio (>3 seconds) in chunks')
    parser.add_argument('--overlap', type=float, default=0.0, help='Chunk overlap for long audio (0.0-1.0)')
    
    args = parser.parse_args()
    
    # Check files exist
    if not os.path.exists(args.audio):
        print(f"Error: Audio file not found: {args.audio}")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    # Run inference
    if args.long:
        process_long_audio(
            args.audio,
            args.model,
            args.labels,
            args.top_k,
            args.overlap,
        )
    else:
        run_inference(
            args.audio,
            args.model,
            args.labels,
            args.top_k,
            args.min_confidence,
        )


if __name__ == '__main__':
    main()
