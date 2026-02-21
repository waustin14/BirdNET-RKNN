#!/usr/bin/env python3
"""
BirdNET Audio Preprocessing

Replicates BirdNET's MelSpecLayerSimple preprocessing for use with the
extracted CNN model on Rockchip NPU.

This runs on CPU to generate spectrograms that feed into the NPU model.

Usage:
    from birdnet_preprocessing import BirdNETPreprocessor
    
    preprocessor = BirdNETPreprocessor()
    spectrogram = preprocessor.process(audio_samples)
    # spectrogram shape: (1, 96, 512, 2) ready for NPU inference
"""

import numpy as np
from typing import Tuple, Optional
import warnings


class BirdNETPreprocessor:
    """
    Preprocessor that replicates BirdNET's dual mel spectrogram computation.
    
    The original BirdNET model uses two MelSpecLayerSimple layers:
    - MEL_SPEC1: Low frequency (0-3kHz), n_fft=2048
    - MEL_SPEC2: High frequency (500Hz-15kHz), n_fft=1024
    
    These are concatenated into a 2-channel spectrogram input for the CNN.
    """
    
    # Default parameters based on BirdNET V2.4
    DEFAULT_SAMPLE_RATE = 48000
    DEFAULT_DURATION = 3.0  # seconds
    
    # MEL_SPEC1 parameters (low frequency, high frequency resolution)
    SPEC1_FRAME_LENGTH = 2048   # n_fft
    SPEC1_FRAME_STEP = 278      # hop_length
    SPEC1_N_MELS = 96
    SPEC1_FMIN = 0
    SPEC1_FMAX = 3000
    SPEC1_MAG_SCALE = 1.2110004425048828  # Trained value from model
    
    # MEL_SPEC2 parameters (full frequency range, lower frequency resolution)  
    SPEC2_FRAME_LENGTH = 1024   # n_fft
    SPEC2_FRAME_STEP = 280      # hop_length
    SPEC2_N_MELS = 96
    SPEC2_FMIN = 500
    SPEC2_FMAX = 15000
    SPEC2_MAG_SCALE = 1.4465874433517456  # Trained value from model
    
    # Target output shape
    TARGET_TIME_FRAMES = 512
    
    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        # MEL_SPEC1 params
        spec1_frame_length: int = SPEC1_FRAME_LENGTH,
        spec1_frame_step: int = SPEC1_FRAME_STEP,
        spec1_n_mels: int = SPEC1_N_MELS,
        spec1_fmin: float = SPEC1_FMIN,
        spec1_fmax: float = SPEC1_FMAX,
        spec1_mag_scale: float = SPEC1_MAG_SCALE,
        # MEL_SPEC2 params
        spec2_frame_length: int = SPEC2_FRAME_LENGTH,
        spec2_frame_step: int = SPEC2_FRAME_STEP,
        spec2_n_mels: int = SPEC2_N_MELS,
        spec2_fmin: float = SPEC2_FMIN,
        spec2_fmax: float = SPEC2_FMAX,
        spec2_mag_scale: float = SPEC2_MAG_SCALE,
    ):
        """
        Initialize the preprocessor.
        
        Args:
            sample_rate: Audio sample rate (default 48000 Hz)
            spec1_*: Parameters for first mel spectrogram (low frequency)
            spec2_*: Parameters for second mel spectrogram (high frequency)
        """
        self.sample_rate = sample_rate
        
        # Store parameters for both spectrograms
        self.spec1_params = {
            'frame_length': spec1_frame_length,
            'frame_step': spec1_frame_step,
            'n_mels': spec1_n_mels,
            'fmin': spec1_fmin,
            'fmax': spec1_fmax,
            'mag_scale': spec1_mag_scale,
        }
        
        self.spec2_params = {
            'frame_length': spec2_frame_length,
            'frame_step': spec2_frame_step,
            'n_mels': spec2_n_mels,
            'fmin': spec2_fmin,
            'fmax': spec2_fmax,
            'mag_scale': spec2_mag_scale,
        }
        
        # Pre-compute mel filterbanks
        self.mel_filterbank1 = self._create_mel_filterbank(
            spec1_frame_length, spec1_n_mels, spec1_fmin, spec1_fmax
        )
        self.mel_filterbank2 = self._create_mel_filterbank(
            spec2_frame_length, spec2_n_mels, spec2_fmin, spec2_fmax
        )
        
        # Expected input samples
        self.expected_samples = int(self.DEFAULT_DURATION * sample_rate)
        
    def _create_mel_filterbank(
        self, 
        frame_length: int, 
        n_mels: int, 
        fmin: float, 
        fmax: float
    ) -> np.ndarray:
        """
        Create mel filterbank matrix matching TensorFlow's linear_to_mel_weight_matrix.
        
        Returns:
            filterbank: Shape (num_spectrogram_bins, n_mels)
        """
        num_spectrogram_bins = frame_length // 2 + 1
        
        # Mel scale conversion functions
        def hz_to_mel(hz):
            return 2595.0 * np.log10(1.0 + hz / 700.0)
        
        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        
        # Create mel frequency points
        mel_min = hz_to_mel(fmin)
        mel_max = hz_to_mel(fmax)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        
        # Convert to FFT bin indices
        fft_freqs = np.linspace(0, self.sample_rate / 2, num_spectrogram_bins)
        
        # Create filterbank
        filterbank = np.zeros((num_spectrogram_bins, n_mels), dtype=np.float32)
        
        for i in range(n_mels):
            # Triangle filter
            left = hz_points[i]
            center = hz_points[i + 1]
            right = hz_points[i + 2]
            
            # Rising edge
            rising = (fft_freqs - left) / (center - left + 1e-10)
            # Falling edge  
            falling = (right - fft_freqs) / (right - center + 1e-10)
            
            filterbank[:, i] = np.maximum(0, np.minimum(rising, falling))
        
        return filterbank
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range per BirdNET's method.
        
        This matches the MelSpecLayerSimple normalization:
            x = (x - min) / (max + eps)  -> [0, 1]
            x = (x - 0.5) * 2            -> [-1, 1]
        """
        audio = audio.astype(np.float32)
        
        # Per-sample normalization (along axis 0 if batched)
        audio_min = np.min(audio)
        audio_max = np.max(audio)
        
        # Normalize to [0, 1]
        audio = (audio - audio_min) / (audio_max - audio_min + 1e-6)
        
        # Normalize to [-1, 1]
        audio = (audio - 0.5) * 2.0
        
        return audio
    
    def _compute_spectrogram(
        self,
        audio: np.ndarray,
        frame_length: int,
        frame_step: int,
        mel_filterbank: np.ndarray,
        mag_scale: float,
        target_frames: int = TARGET_TIME_FRAMES,
    ) -> np.ndarray:
        """
        Compute mel spectrogram matching BirdNET's MelSpecLayerSimple.
        
        Args:
            audio: Normalized audio samples, shape (num_samples,)
            frame_length: FFT window size (n_fft)
            frame_step: Hop length
            mel_filterbank: Pre-computed mel filterbank matrix
            mag_scale: Learned magnitude scaling parameter
            target_frames: Target number of time frames (512)
            
        Returns:
            spectrogram: Shape (n_mels, time_frames)
        """
        # Compute STFT with Hann window
        # Note: pad_end=False in TensorFlow, so we don't pad
        
        num_frames = (len(audio) - frame_length) // frame_step + 1
        
        # Create Hann window
        window = np.hanning(frame_length).astype(np.float32)
        
        # Compute STFT frame by frame
        stft = []
        for i in range(num_frames):
            start = i * frame_step
            frame = audio[start:start + frame_length] * window
            spectrum = np.fft.rfft(frame)
            stft.append(spectrum)
        
        stft = np.array(stft, dtype=np.complex64)  # Shape: (num_frames, freq_bins)
        
        # Cast complex to float (takes magnitude, but BirdNET just casts - takes real part!)
        # Looking at the TF code: tf.dtypes.cast(spec, tf.float32) 
        # This actually takes the REAL part, not magnitude!
        spec = stft.real.astype(np.float32)
        
        # Apply mel filterbank
        spec = np.dot(spec, mel_filterbank)  # Shape: (num_frames, n_mels)
        
        # Convert to power spectrogram
        spec = np.power(spec, 2.0)
        
        # Apply learned magnitude scaling: spec^(1 / (1 + exp(mag_scale)))
        exponent = 1.0 / (1.0 + np.exp(mag_scale))
        spec = np.power(np.maximum(spec, 1e-10), exponent)  # Avoid log(0)
        
        # Transpose to (n_mels, time_frames)
        spec = spec.T
        
        # Flip frequency axis (reverse mel bins)
        spec = spec[::-1, :]
        
        # Adjust to target frame count if needed
        if spec.shape[1] != target_frames:
            # Pad or truncate time axis
            if spec.shape[1] < target_frames:
                # Pad with zeros
                pad_width = target_frames - spec.shape[1]
                spec = np.pad(spec, ((0, 0), (0, pad_width)), mode='constant')
            else:
                # Truncate
                spec = spec[:, :target_frames]
        
        return spec
    
    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process audio to create dual-channel mel spectrogram for BirdNET CNN.
        
        Args:
            audio: Audio samples, shape (num_samples,) at self.sample_rate Hz
                   Expected: 144000 samples (3 seconds at 48kHz)
        
        Returns:
            spectrogram: Shape (1, 96, 512, 2) ready for NPU inference
                        - Dimension 0: Batch (always 1)
                        - Dimension 1: Mel frequency bins (96)
                        - Dimension 2: Time frames (512)
                        - Dimension 3: Channels (2 - low freq, high freq)
        """
        # Ensure correct length
        if len(audio) < self.expected_samples:
            # Pad with zeros
            audio = np.pad(audio, (0, self.expected_samples - len(audio)))
        elif len(audio) > self.expected_samples:
            # Truncate
            audio = audio[:self.expected_samples]
        
        # Normalize audio to [-1, 1]
        audio = self._normalize_audio(audio)
        
        # Compute first spectrogram (low frequency, 0-3kHz)
        spec1 = self._compute_spectrogram(
            audio,
            frame_length=self.spec1_params['frame_length'],
            frame_step=self.spec1_params['frame_step'],
            mel_filterbank=self.mel_filterbank1,
            mag_scale=self.spec1_params['mag_scale'],
        )
        
        # Compute second spectrogram (high frequency, 500Hz-15kHz)
        spec2 = self._compute_spectrogram(
            audio,
            frame_length=self.spec2_params['frame_length'],
            frame_step=self.spec2_params['frame_step'],
            mel_filterbank=self.mel_filterbank2,
            mag_scale=self.spec2_params['mag_scale'],
        )
        
        # Stack into 2-channel image: (96, 512, 2)
        spectrogram = np.stack([spec1, spec2], axis=-1)
        
        # Add batch dimension: (1, 96, 512, 2)
        spectrogram = np.expand_dims(spectrogram, axis=0)
        
        return spectrogram.astype(np.float32)
    
    def process_file(self, filepath: str) -> np.ndarray:
        """
        Load and process an audio file.
        
        Args:
            filepath: Path to audio file (wav, mp3, etc.)
            
        Returns:
            spectrogram: Shape (1, 96, 512, 2)
        """
        try:
            import librosa
        except ImportError:
            raise ImportError("librosa required for file loading. Install with: pip install librosa")
        
        # Load audio file, resample to target sample rate
        audio, sr = librosa.load(filepath, sr=self.sample_rate, mono=True)
        
        return self.process(audio)


def extract_mel_params_from_model(model_path: str, custom_layer_path: str = None):
    """
    Extract MelSpecLayerSimple parameters from a BirdNET Keras model.
    
    This extracts the actual trained mag_scale values and configuration.
    """
    import tensorflow as tf
    import sys
    import importlib.util
    
    # Load custom layer if provided
    custom_objects = {}
    if custom_layer_path:
        spec = importlib.util.spec_from_file_location("custom_layer", custom_layer_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, 'MelSpecLayerSimple'):
            custom_objects['MelSpecLayerSimple'] = module.MelSpecLayerSimple
    
    # Load model
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    
    # Find MelSpecLayerSimple layers
    mel_layers = []
    for layer in model.layers:
        if 'MelSpec' in layer.__class__.__name__ or 'MEL_SPEC' in layer.name:
            mel_layers.append(layer)
    
    params = {}
    for i, layer in enumerate(mel_layers):
        config = layer.get_config()
        
        # Get trained mag_scale weight
        mag_scale = None
        for weight in layer.weights:
            if 'magnitude_scaling' in weight.name:
                mag_scale = float(weight.numpy())
                break
        
        params[f'spec{i+1}'] = {
            'name': layer.name,
            'sample_rate': config.get('sample_rate'),
            'frame_length': config.get('frame_length'),
            'frame_step': config.get('frame_step'),
            'n_mels': config.get('spec_shape', [96, 512])[0],
            'time_frames': config.get('spec_shape', [96, 512])[1],
            'fmin': config.get('fmin'),
            'fmax': config.get('fmax'),
            'mag_scale': mag_scale,
        }
    
    return params


# =============================================================================
# Command-line interface
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='BirdNET Audio Preprocessing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process an audio file and save spectrogram
    python birdnet_preprocessing.py audio.wav -o spectrogram.npy
    
    # Extract parameters from original BirdNET model
    python birdnet_preprocessing.py --extract-params audio-model.h5 --custom-layer MelSpecLayerSimple.py
    
    # Test preprocessing with visualization
    python birdnet_preprocessing.py audio.wav --visualize
        """
    )
    
    parser.add_argument('input', nargs='?', help='Input audio file')
    parser.add_argument('-o', '--output', help='Output numpy file for spectrogram')
    parser.add_argument('--visualize', action='store_true', help='Show spectrogram visualization')
    parser.add_argument('--extract-params', metavar='MODEL', help='Extract params from Keras model')
    parser.add_argument('--custom-layer', help='Path to MelSpecLayerSimple.py')
    
    args = parser.parse_args()
    
    # Extract parameters from model
    if args.extract_params:
        print("Extracting MelSpecLayerSimple parameters from model...")
        params = extract_mel_params_from_model(args.extract_params, args.custom_layer)
        
        print("\n" + "="*60)
        print("Extracted Parameters")
        print("="*60)
        for name, p in params.items():
            print(f"\n{name} ({p['name']}):")
            for k, v in p.items():
                if k != 'name':
                    print(f"  {k}: {v}")
        return
    
    # Process audio file
    if not args.input:
        parser.print_help()
        return
    
    print(f"Processing: {args.input}")
    
    preprocessor = BirdNETPreprocessor()
    spectrogram = preprocessor.process_file(args.input)
    
    print(f"Output shape: {spectrogram.shape}")
    print(f"Output dtype: {spectrogram.dtype}")
    print(f"Value range: [{spectrogram.min():.4f}, {spectrogram.max():.4f}]")
    
    # Save output
    if args.output:
        np.save(args.output, spectrogram)
        print(f"Saved to: {args.output}")
    
    # Visualize
    if args.visualize:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Channel 1 (low frequency)
            im1 = axes[0].imshow(spectrogram[0, :, :, 0], aspect='auto', origin='lower')
            axes[0].set_title('Channel 1: Low Frequency (0-3kHz)')
            axes[0].set_xlabel('Time Frame')
            axes[0].set_ylabel('Mel Bin')
            plt.colorbar(im1, ax=axes[0])
            
            # Channel 2 (high frequency)
            im2 = axes[1].imshow(spectrogram[0, :, :, 1], aspect='auto', origin='lower')
            axes[1].set_title('Channel 2: High Frequency (500Hz-15kHz)')
            axes[1].set_xlabel('Time Frame')
            axes[1].set_ylabel('Mel Bin')
            plt.colorbar(im2, ax=axes[1])
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("matplotlib required for visualization. Install with: pip install matplotlib")


if __name__ == '__main__':
    main()
