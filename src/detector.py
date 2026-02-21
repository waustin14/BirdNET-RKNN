#!/usr/bin/env python3
"""
BirdNET RKNN Inference for Rockchip NPU

This script runs on the RK3566/RK3568/RK3588 board using rknn-toolkit-lite2
for NPU-accelerated inference, with location-based species filtering.

Usage:
    # Test with audio file
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn --audio test.wav
    
    # With location filtering
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn \
        --location-mask my_location.npz --audio test.wav
    
    # Realtime from microphone
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn \
        --location-mask my_location.npz --realtime

Requirements (on RK3566 board):
    pip install rknn-toolkit-lite2 numpy soundfile scipy
"""

import argparse
import numpy as np
import os
import sys
import time
from datetime import date
from typing import List, Dict, Optional

# Audio constants
SAMPLE_RATE = 48000
CHUNK_SAMPLES = 144000  # 3 seconds


def get_birdnet_week(d: date = None) -> int:
    """Convert date to BirdNET week (1-48)."""
    if d is None:
        d = date.today()
    
    # Day of year (1-366)
    day_of_year = d.timetuple().tm_yday
    
    # 48 weeks = 48 bins across 365/366 days
    week = int((day_of_year - 1) / (365.25 / 48)) + 1
    
    return min(week, 48)  # Clamp to 48


class LocationFilter:
    """Species filter based on pre-computed location probabilities."""
    
    def __init__(self, mask_path: str):
        """
        Load location mask from NPZ file.
        
        Args:
            mask_path: Path to NPZ file from compute_location_probs.py
        """
        data = np.load(mask_path, allow_pickle=True)
        
        self.probabilities = data['probabilities']  # (48, n_species)
        self.mask = data['mask']  # (48, n_species) boolean
        self.latitude = float(data['latitude'])
        self.longitude = float(data['longitude'])
        self.threshold = float(data['threshold'])
        self.labels = data['labels']
        
        self._current_week = None
        self._current_mask = None
        
        print(f"Loaded location filter: lat={self.latitude}, lon={self.longitude}")
        print(f"  Threshold: {self.threshold}")
        print(f"  Species in mask: {len(self.labels)}")
    
    def get_mask(self, week: int = None) -> np.ndarray:
        """
        Get boolean mask for a specific week.
        
        Args:
            week: Week number (1-48). If None, uses current week.
            
        Returns:
            Boolean array of shape (n_species,)
        """
        if week is None:
            week = get_birdnet_week()
        
        # Cache current week's mask
        if week != self._current_week:
            self._current_week = week
            self._current_mask = self.mask[week - 1]  # Convert to 0-indexed
            
            species_count = self._current_mask.sum()
            print(f"Location filter: week {week}, {species_count} species possible")
        
        return self._current_mask
    
    def apply(self, predictions: np.ndarray, week: int = None) -> np.ndarray:
        """
        Apply location filter to predictions.
        
        Args:
            predictions: Array of shape (n_species,) with acoustic probabilities
            week: Week number (1-48). If None, uses current week.
            
        Returns:
            Filtered predictions (impossible species zeroed out)
        """
        mask = self.get_mask(week)
        return predictions * mask


class RKNNDetector:
    """BirdNET detector using RKNN on Rockchip NPU."""
    
    def __init__(
        self,
        model_path: str,
        labels_path: str = None,
        location_mask_path: str = None,
        min_confidence: float = 0.1,
    ):
        from rknnlite.api import RKNNLite
        from birdnet_preprocessing import BirdNETPreprocessor
        
        self.min_confidence = min_confidence
        
        # Initialize preprocessor
        print("Initializing preprocessor...")
        self.preprocessor = BirdNETPreprocessor()
        
        # Load RKNN model
        print(f"Loading RKNN model: {model_path}")
        self.rknn = RKNNLite()
        
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNN model: {ret}")
        
        # Initialize runtime
        print("Initializing NPU runtime...")
        ret = self.rknn.init_runtime()
        if ret != 0:
            raise RuntimeError(f"Failed to init RKNN runtime: {ret}")
        
        print("Model initialized successfully!")
        
        # Load labels
        self.labels = None
        if labels_path and os.path.exists(labels_path):
            with open(labels_path, 'r', encoding='utf-8') as f:
                self.labels = [line.strip() for line in f if line.strip()]
            print(f"Loaded {len(self.labels)} species labels")
        
        # Load location filter
        self.location_filter = None
        if location_mask_path and os.path.exists(location_mask_path):
            self.location_filter = LocationFilter(location_mask_path)
        
    def detect(self, audio: np.ndarray, week: int = None) -> List[Dict]:
        """
        Run detection on audio samples.
        
        Args:
            audio: Audio samples, shape (144000,) for 3 seconds at 48kHz
            week: Week number (1-48) for location filtering. If None, uses current week.
            
        Returns:
            List of detections with species, confidence, and class index
        """
        # Preprocess audio to spectrogram
        spectrogram = self.preprocessor.process(audio)  # Shape: (1, 96, 512, 2) NHWC
        
        # RKNN expects shape (1, 512, 2, 96) - confirmed working
        # Transpose from NHWC (1, 96, 512, 2) to (1, 512, 2, 96)
        spectrogram = np.transpose(spectrogram, (0, 2, 3, 1))
        
        # Run inference
        outputs = self.rknn.inference(inputs=[spectrogram])
        
        # Process outputs
        predictions = outputs[0].flatten()
        
        # Apply softmax if outputs are logits
        if predictions.max() > 1 or predictions.min() < 0:
            exp_preds = np.exp(predictions - predictions.max())
            predictions = exp_preds / exp_preds.sum()
        
        # Apply location filter if available
        if self.location_filter is not None:
            predictions = self.location_filter.apply(predictions, week)
        
        # Get detections above threshold
        detections = []
        indices = np.where(predictions >= self.min_confidence)[0]
        
        for idx in indices:
            score = float(predictions[idx])
            label = self.labels[idx] if self.labels and idx < len(self.labels) else f"Class_{idx}"
            
            detections.append({
                'class_idx': int(idx),
                'label': label,
                'confidence': score,
            })
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    def release(self):
        """Release RKNN resources."""
        if self.rknn:
            self.rknn.release()


def format_label(label: str) -> str:
    """Format BirdNET label for display."""
    if '_' in label:
        parts = label.split('_')
        common = '_'.join(parts[1:]) if len(parts) > 1 else label
        scientific = parts[0]
        return f"{common} ({scientific})"
    return label


def test_single_file(detector: RKNNDetector, audio_path: str, top_k: int = 5, week: int = None):
    """Test inference on a single audio file."""
    
    print(f"\n{'='*60}")
    print(f"Testing: {audio_path}")
    print(f"{'='*60}")
    
    if week is None:
        week = get_birdnet_week()
    print(f"Using week: {week}")
    
    # Load audio - try soundfile first (faster), fall back to librosa
    print("Loading audio...")
    try:
        import soundfile as sf
        audio, sr = sf.read(audio_path, dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            print(f"  Resampling from {sr}Hz to {SAMPLE_RATE}Hz...")
            from scipy import signal
            num_samples = int(len(audio) * SAMPLE_RATE / sr)
            audio = signal.resample(audio, num_samples).astype(np.float32)
    except Exception as e:
        print(f"  soundfile failed ({e}), trying librosa...")
        import librosa
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    
    print(f"  Duration: {len(audio)/SAMPLE_RATE:.1f}s")
    print(f"  Samples: {len(audio)}")
    
    # Ensure correct length
    if len(audio) < CHUNK_SAMPLES:
        audio = np.pad(audio, (0, CHUNK_SAMPLES - len(audio)))
    elif len(audio) > CHUNK_SAMPLES:
        audio = audio[:CHUNK_SAMPLES]
    
    # Run inference
    print("\nRunning NPU inference...")
    start_time = time.time()
    detections = detector.detect(audio, week=week)
    inference_time = (time.time() - start_time) * 1000
    
    print(f"Inference time: {inference_time:.1f}ms")
    
    # Display results
    print(f"\n{'='*60}")
    print(f"Top {top_k} Detections")
    print(f"{'='*60}")
    
    if not detections:
        print("\nNo detections above confidence threshold.")
    else:
        for i, det in enumerate(detections[:top_k]):
            label = format_label(det['label'])
            confidence = det['confidence']
            
            bar_len = int(confidence * 40)
            bar = '█' * bar_len + '░' * (40 - bar_len)
            
            print(f"\n{i+1}. {label}")
            print(f"   [{bar}] {confidence*100:.1f}%")
    
    return detections


def benchmark(detector: RKNNDetector, iterations: int = 100):
    """Benchmark NPU inference speed."""
    print(f"\n{'='*60}")
    print(f"Benchmarking NPU Inference ({iterations} iterations)")
    print(f"{'='*60}")
    
    # Generate random test audio
    audio = np.random.randn(CHUNK_SAMPLES).astype(np.float32)
    week = get_birdnet_week()
    
    # Warmup
    print("Warming up...")
    for _ in range(5):
        detector.detect(audio, week=week)
    
    # Benchmark
    print("Running benchmark...")
    times = []
    
    for i in range(iterations):
        start = time.time()
        detector.detect(audio, week=week)
        elapsed = (time.time() - start) * 1000
        times.append(elapsed)
        
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{iterations} completed...")
    
    times = np.array(times)
    
    print(f"\nResults:")
    print(f"  Mean:   {times.mean():.1f}ms")
    print(f"  Std:    {times.std():.1f}ms")
    print(f"  Min:    {times.min():.1f}ms")
    print(f"  Max:    {times.max():.1f}ms")
    print(f"  Median: {np.median(times):.1f}ms")
    print(f"\n  Throughput: {1000/times.mean():.1f} inferences/second")
    print(f"  Real-time factor: {times.mean()/3000:.3f}x (< 1.0 = faster than real-time)")


def run_realtime(
    detector: RKNNDetector,
    source: str = None,
    device: int = None,
    interval: float = 1.0,
    top_k: int = 5,
):
    """Run realtime detection from microphone or audio source."""
    import threading
    from datetime import datetime
    
    audio_buffer = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    buffer_pos = 0
    buffer_lock = threading.Lock()
    running = True
    
    # Get current week (will update daily if running long-term)
    current_week = get_birdnet_week()
    last_date = date.today()
    
    def audio_callback(data):
        nonlocal audio_buffer, buffer_pos
        with buffer_lock:
            samples = data.flatten().astype(np.float32)
            n = len(samples)
            
            if buffer_pos + n <= CHUNK_SAMPLES:
                audio_buffer[buffer_pos:buffer_pos + n] = samples
            else:
                first = CHUNK_SAMPLES - buffer_pos
                audio_buffer[buffer_pos:] = samples[:first]
                audio_buffer[:n - first] = samples[first:]
            
            buffer_pos = (buffer_pos + n) % CHUNK_SAMPLES
    
    # Set up audio source
    if source and os.path.exists(source):
        # File source
        import soundfile as sf
        
        def file_thread():
            nonlocal running
            audio, sr = sf.read(source, dtype='float32')
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                from scipy import signal
                audio = signal.resample(audio, int(len(audio) * SAMPLE_RATE / sr)).astype(np.float32)
            
            chunk_size = int(SAMPLE_RATE * 0.1)
            while running:
                for i in range(0, len(audio) - chunk_size, chunk_size):
                    if not running:
                        break
                    audio_callback(audio[i:i + chunk_size])
                    time.sleep(chunk_size / SAMPLE_RATE)
        
        thread = threading.Thread(target=file_thread, daemon=True)
        thread.start()
        print(f"Playing audio file: {source}")
        
    else:
        # Microphone source
        import sounddevice as sd
        
        def mic_callback(indata, frames, time_info, status):
            if status:
                print(f"Audio: {status}")
            audio_callback(indata[:, 0] if indata.ndim > 1 else indata)
        
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype=np.float32,
            device=device,
            callback=mic_callback,
            blocksize=int(SAMPLE_RATE * 0.1),
        )
        stream.start()
        print(f"Microphone started (device: {device or 'default'})")
    
    print(f"\n{'='*60}")
    print("BirdNET Realtime Monitor (NPU)")
    print(f"{'='*60}")
    print(f"Analysis interval: {interval}s")
    print(f"Min confidence: {detector.min_confidence*100:.0f}%")
    print(f"Current week: {current_week}")
    if detector.location_filter:
        print(f"Location filter: lat={detector.location_filter.latitude}, lon={detector.location_filter.longitude}")
    print("Press Ctrl+C to stop")
    print(f"{'='*60}\n")
    
    # Wait for buffer to fill
    print("Filling audio buffer...")
    time.sleep(3.5)
    
    # Main analysis loop
    try:
        while running:
            # Update week if date changed
            today = date.today()
            if today != last_date:
                current_week = get_birdnet_week(today)
                last_date = today
                print(f"Date changed, now using week {current_week}")
            
            with buffer_lock:
                audio = audio_buffer.copy()
            
            start = time.time()
            detections = detector.detect(audio, week=current_week)
            inference_time = (time.time() - start) * 1000
            
            if detections:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"\n[{timestamp}] Detections ({inference_time:.0f}ms NPU):")
                
                for det in detections[:top_k]:
                    label = format_label(det['label'])
                    conf = det['confidence']
                    bar = '█' * int(conf * 30) + '░' * (30 - int(conf * 30))
                    print(f"  [{bar}] {conf*100:5.1f}% {label}")
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nStopping...")
    
    running = False
    
    if 'stream' in locals():
        stream.stop()
        stream.close()


def main():
    parser = argparse.ArgumentParser(
        description='BirdNET RKNN Inference on Rockchip NPU',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Test with audio file
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn --audio test.wav
    
    # With labels and location filtering
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn \\
        --labels birdnet_labels.txt --location-mask my_location.npz --audio test.wav
    
    # Realtime from microphone with location filtering
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn \\
        --labels birdnet_labels.txt --location-mask my_location.npz --realtime
    
    # Specify week manually (for testing)
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn \\
        --location-mask my_location.npz --week 26 --audio test.wav
    
    # Benchmark NPU performance
    python birdnet_rknn_board.py --model birdnet_cnn_working.rknn --benchmark
    
    # List audio devices
    python birdnet_rknn_board.py --list-devices
        """
    )
    
    parser.add_argument('--model', '-m', required=True, help='Path to RKNN model')
    parser.add_argument('--labels', '-l', help='Path to labels file')
    parser.add_argument('--location-mask', help='Path to location mask NPZ file (from compute_location_probs.py)')
    parser.add_argument('--week', '-w', type=int, help='Week number (1-48). Default: current week')
    parser.add_argument('--audio', '-a', help='Audio file for single inference')
    parser.add_argument('--realtime', '-r', action='store_true', help='Run realtime detection')
    parser.add_argument('--source', '-s', help='Audio source file for realtime')
    parser.add_argument('--device', '-d', type=int, help='Microphone device index')
    parser.add_argument('--interval', '-i', type=float, default=1.0, help='Analysis interval (seconds)')
    parser.add_argument('--min-confidence', '-c', type=float, default=0.1, help='Min confidence threshold')
    parser.add_argument('--top-k', '-k', type=int, default=5, help='Top K results to show')
    parser.add_argument('--benchmark', '-b', action='store_true', help='Run performance benchmark')
    parser.add_argument('--list-devices', action='store_true', help='List audio devices')
    
    args = parser.parse_args()
    
    # Validate week if provided
    if args.week is not None and not 1 <= args.week <= 48:
        print(f"Error: Week must be between 1 and 48, got {args.week}")
        sys.exit(1)
    
    # List devices
    if args.list_devices:
        import sounddevice as sd
        print("\nAvailable audio devices:")
        print(sd.query_devices())
        return
    
    # Check model
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        sys.exit(1)
    
    # Check location mask
    if args.location_mask and not os.path.exists(args.location_mask):
        print(f"Error: Location mask not found: {args.location_mask}")
        sys.exit(1)
    
    # Initialize detector
    detector = RKNNDetector(
        model_path=args.model,
        labels_path=args.labels,
        location_mask_path=args.location_mask,
        min_confidence=args.min_confidence,
    )
    
    try:
        if args.benchmark:
            benchmark(detector)
        elif args.realtime:
            run_realtime(
                detector,
                source=args.source,
                device=args.device,
                interval=args.interval,
                top_k=args.top_k,
            )
        elif args.audio:
            test_single_file(detector, args.audio, args.top_k, week=args.week)
        else:
            parser.print_help()
    finally:
        detector.release()


if __name__ == '__main__':
    main()
