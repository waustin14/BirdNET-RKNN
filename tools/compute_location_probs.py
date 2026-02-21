#!/usr/bin/env python3
"""
BirdNET Location Species Probability Generator

Computes species occurrence probabilities for all 48 weeks at a given location
using the BirdNET meta model. Outputs a numpy file that can be used for
filtering acoustic detections on edge devices.

Usage:
    python compute_location_probs.py --lat 39.0 --lon -77.0 --output species_probs.npz
    
    # With custom threshold for binary mask
    python compute_location_probs.py --lat 39.0 --lon -77.0 --threshold 0.03 --output species_probs.npz

Output format:
    NPZ file containing:
    - 'probabilities': (48, 6522) float32 array of raw probabilities
    - 'mask': (48, 6522) bool array (probabilities >= threshold)
    - 'latitude': float
    - 'longitude': float  
    - 'threshold': float used for mask
    - 'labels': array of species labels
    - 'weeks': array [1, 2, ..., 48]

Requirements:
    pip install tensorflow numpy
"""

import argparse
import numpy as np
import sys
from pathlib import Path


class MetaModelTFLite:
    """BirdNET Meta Model using TFLite."""
    
    def __init__(self, model_path='meta-model.tflite', labels_path='birdnet_labels.txt'):
        try:
            import tensorflow as tf
        except ImportError:
            # Try tflite_runtime for lighter installations
            import tflite_runtime.interpreter as tflite
            self.interpreter = tflite.Interpreter(model_path=model_path)
            self._using_tflite_runtime = True
        else:
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self._using_tflite_runtime = False
        
        self.interpreter.allocate_tensors()
        
        self.input_idx = self.interpreter.get_input_details()[0]['index']
        self.output_idx = 62  # From BirdNET source
        
        # Load labels
        self.labels = []
        if Path(labels_path).exists():
            with open(labels_path, 'r', encoding='utf-8') as f:
                self.labels = [l.strip() for l in f if l.strip()]
        
        # Get number of species from model output
        output_details = self.interpreter.get_output_details()
        for det in output_details:
            if det['index'] == self.output_idx:
                self.n_species = det['shape'][-1]
                break
        else:
            self.n_species = 6522  # Default for BirdNET v2.4
    
    def predict(self, latitude: float, longitude: float, week: int) -> np.ndarray:
        """
        Predict species probabilities for location and week.
        
        Args:
            latitude: Latitude (-90 to 90)
            longitude: Longitude (-180 to 180)
            week: Week of year (1-48)
            
        Returns:
            Array of shape (n_species,) with probabilities
        """
        input_data = np.array([[latitude, longitude, float(week)]], dtype=np.float32)
        self.interpreter.set_tensor(self.input_idx, input_data)
        self.interpreter.invoke()
        
        probs = self.interpreter.get_tensor(self.output_idx)[0]
        return probs.astype(np.float32)


def compute_weekly_probabilities(
    latitude: float,
    longitude: float,
    model_path: str = 'meta-model.tflite',
    labels_path: str = 'birdnet_labels.txt',
    threshold: float = 0.03,
    verbose: bool = True,
) -> dict:
    """
    Compute species probabilities for all 48 weeks.
    
    Args:
        latitude: Location latitude
        longitude: Location longitude
        model_path: Path to TFLite meta model
        labels_path: Path to species labels file
        threshold: Probability threshold for binary mask
        verbose: Print progress
        
    Returns:
        Dictionary with probabilities, mask, and metadata
    """
    if verbose:
        print(f"Loading meta model: {model_path}")
    
    model = MetaModelTFLite(model_path, labels_path)
    
    if verbose:
        print(f"Location: lat={latitude}, lon={longitude}")
        print(f"Computing probabilities for 48 weeks...")
    
    # Compute for all weeks
    weeks = list(range(1, 49))
    probabilities = np.zeros((48, model.n_species), dtype=np.float32)
    
    for i, week in enumerate(weeks):
        probabilities[i] = model.predict(latitude, longitude, week)
        if verbose and (i + 1) % 12 == 0:
            print(f"  Completed week {week}/48")
    
    # Create binary mask
    mask = probabilities >= threshold
    
    # Compute statistics
    if verbose:
        species_ever_present = np.any(mask, axis=0).sum()
        species_always_present = np.all(mask, axis=0).sum()
        print(f"\nStatistics (threshold={threshold}):")
        print(f"  Species present at least one week: {species_ever_present}")
        print(f"  Species present all 48 weeks: {species_always_present}")
        
        # Show top year-round species
        year_round_probs = probabilities.mean(axis=0)
        top_indices = np.argsort(year_round_probs)[-10:][::-1]
        print(f"\nTop 10 year-round species (by average probability):")
        for idx in top_indices:
            avg_prob = year_round_probs[idx]
            min_prob = probabilities[:, idx].min()
            max_prob = probabilities[:, idx].max()
            label = model.labels[idx] if idx < len(model.labels) else f"Class_{idx}"
            # Format label nicely
            if '_' in label:
                parts = label.split('_')
                common = '_'.join(parts[1:])
                label = common
            print(f"    {label}: avg={avg_prob:.3f} (range: {min_prob:.3f}-{max_prob:.3f})")
    
    return {
        'probabilities': probabilities,
        'mask': mask,
        'latitude': latitude,
        'longitude': longitude,
        'threshold': threshold,
        'labels': np.array(model.labels, dtype=object),
        'weeks': np.array(weeks, dtype=np.int32),
    }


def save_probabilities(data: dict, output_path: str, verbose: bool = True):
    """Save probabilities to NPZ file."""
    np.savez_compressed(
        output_path,
        probabilities=data['probabilities'],
        mask=data['mask'],
        latitude=data['latitude'],
        longitude=data['longitude'],
        threshold=data['threshold'],
        labels=data['labels'],
        weeks=data['weeks'],
    )
    
    if verbose:
        file_size = Path(output_path).stat().st_size
        print(f"\nSaved to: {output_path}")
        print(f"File size: {file_size / 1024:.1f} KB")


def load_probabilities(input_path: str) -> dict:
    """Load probabilities from NPZ file."""
    data = np.load(input_path, allow_pickle=True)
    return {
        'probabilities': data['probabilities'],
        'mask': data['mask'],
        'latitude': float(data['latitude']),
        'longitude': float(data['longitude']),
        'threshold': float(data['threshold']),
        'labels': data['labels'],
        'weeks': data['weeks'],
    }


def print_weekly_summary(data: dict, species_query: str = None):
    """Print summary of species presence by week."""
    probs = data['probabilities']
    mask = data['mask']
    labels = data['labels']
    
    if species_query:
        # Find matching species
        matches = []
        for i, label in enumerate(labels):
            if species_query.lower() in label.lower():
                matches.append((i, label))
        
        if not matches:
            print(f"No species found matching '{species_query}'")
            return
        
        print(f"Weekly probabilities for species matching '{species_query}':\n")
        for idx, label in matches:
            if '_' in label:
                parts = label.split('_')
                display = f"{parts[1]} ({parts[0]})" if len(parts) > 1 else label
            else:
                display = label
            
            print(f"{display}:")
            
            # Print as 4 rows of 12 weeks
            for row in range(4):
                week_start = row * 12 + 1
                week_end = week_start + 12
                probs_row = probs[row*12:(row+1)*12, idx]
                
                week_labels = [f"W{w:02d}" for w in range(week_start, week_end)]
                prob_strs = [f"{p:.2f}" for p in probs_row]
                
                print(f"  {' '.join(week_labels)}")
                print(f"  {' '.join(prob_strs)}")
            print()
    else:
        # General summary
        species_by_week = mask.sum(axis=1)
        print("Species count by week:")
        for row in range(4):
            week_start = row * 12 + 1
            weeks_row = range(week_start, week_start + 12)
            counts_row = species_by_week[row*12:(row+1)*12]
            
            week_labels = [f"W{w:02d}" for w in weeks_row]
            count_strs = [f"{c:4d}" for c in counts_row]
            
            print(f"  {' '.join(week_labels)}")
            print(f"  {' '.join(count_strs)}")


def main():
    parser = argparse.ArgumentParser(
        description='Compute weekly species probabilities for a location',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate probabilities for Washington DC area
    python compute_location_probs.py --lat 39.0 --lon -77.0 -o dc_species.npz
    
    # Generate with custom threshold
    python compute_location_probs.py --lat 42.5 --lon -76.45 --threshold 0.05 -o ithaca_species.npz
    
    # View summary of existing file
    python compute_location_probs.py --view dc_species.npz
    
    # Search for specific species in existing file
    python compute_location_probs.py --view dc_species.npz --species chickadee
        """
    )
    
    parser.add_argument('--lat', type=float, help='Latitude (-90 to 90)')
    parser.add_argument('--lon', type=float, help='Longitude (-180 to 180)')
    parser.add_argument('-o', '--output', default='species_probs.npz', help='Output NPZ file path')
    parser.add_argument('--threshold', type=float, default=0.03, 
                        help='Probability threshold for presence mask (default: 0.03)')
    parser.add_argument('--model', default='meta-model.tflite', help='Path to TFLite meta model')
    parser.add_argument('--labels', default='birdnet_labels.txt', help='Path to species labels')
    parser.add_argument('--view', metavar='FILE', help='View summary of existing NPZ file')
    parser.add_argument('--species', help='Search for specific species (use with --view)')
    parser.add_argument('-q', '--quiet', action='store_true', help='Minimal output')
    
    args = parser.parse_args()
    
    # View existing file
    if args.view:
        if not Path(args.view).exists():
            print(f"Error: File not found: {args.view}")
            sys.exit(1)
        
        data = load_probabilities(args.view)
        print(f"Location: lat={data['latitude']}, lon={data['longitude']}")
        print(f"Threshold: {data['threshold']}")
        print(f"Species: {len(data['labels'])}")
        print()
        print_weekly_summary(data, args.species)
        return
    
    # Generate new file
    if args.lat is None or args.lon is None:
        parser.print_help()
        print("\nError: --lat and --lon are required for generating probabilities")
        sys.exit(1)
    
    # Validate inputs
    if not -90 <= args.lat <= 90:
        print(f"Error: Latitude must be between -90 and 90, got {args.lat}")
        sys.exit(1)
    
    if not -180 <= args.lon <= 180:
        print(f"Error: Longitude must be between -180 and 180, got {args.lon}")
        sys.exit(1)
    
    if not Path(args.model).exists():
        print(f"Error: Model not found: {args.model}")
        sys.exit(1)
    
    # Compute probabilities
    verbose = not args.quiet
    data = compute_weekly_probabilities(
        latitude=args.lat,
        longitude=args.lon,
        model_path=args.model,
        labels_path=args.labels,
        threshold=args.threshold,
        verbose=verbose,
    )
    
    # Save
    save_probabilities(data, args.output, verbose=verbose)


if __name__ == '__main__':
    main()
