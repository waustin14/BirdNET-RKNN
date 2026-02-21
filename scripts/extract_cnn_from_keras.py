#!/usr/bin/env python3
"""
Extract BirdNET CNN from Keras H5 Model

This script loads the BirdNET Keras model (audio-model.h5), identifies the
spectrogram layer, and creates a new model that takes pre-computed spectrograms
as input - suitable for RKNN conversion.

Requirements:
    pip install tensorflow tf2onnx onnx

Usage:
    # First, copy MelSpecLayerSimple.py to the same directory as this script
    
    python extract_cnn_from_keras.py --input audio-model.h5 \
                                     --output birdnet_cnn.onnx \
                                     --keras-output birdnet_cnn.h5
"""

import argparse
import sys
import os
import numpy as np


def make_depthwise_conv2d_compatible():
    """
    Create a DepthwiseConv2D wrapper that handles version mismatches.
    Older TensorFlow versions don't have the 'groups' parameter.
    """
    import tensorflow as tf
    
    original_depthwise = tf.keras.layers.DepthwiseConv2D
    
    @tf.keras.utils.register_keras_serializable(package='BirdNET')
    class CompatibleDepthwiseConv2D(original_depthwise):
        def __init__(self, *args, **kwargs):
            # Remove 'groups' if present (not supported in older TF versions)
            kwargs.pop('groups', None)
            super().__init__(*args, **kwargs)
    
    return CompatibleDepthwiseConv2D


def save_model_clean(model, output_path):
    """
    Save model using TensorFlow's native format to avoid custom class issues.
    """
    import tensorflow as tf
    
    # Clone the model to ensure clean serialization
    # This rebuilds the model with standard Keras layers
    try:
        # Method 1: Save weights and rebuild
        print("Saving model...")
        
        # Try saving directly first
        model.save(output_path)
        print(f"✓ Model saved to: {output_path}")
        return True
        
    except Exception as e:
        print(f"Standard save failed: {e}")
        
        # Method 2: Save weights only, then save architecture separately
        try:
            weights_path = output_path.replace('.h5', '_weights.h5')
            model.save_weights(weights_path)
            print(f"✓ Weights saved to: {weights_path}")
            print("  Note: Load with model architecture + load_weights()")
            return True
        except Exception as e2:
            print(f"Weight save also failed: {e2}")
            return False


def load_model_with_custom_layer(model_path, custom_layer_path=None):
    """
    Load the Keras model with the custom MelSpecLayerSimple.
    """
    import tensorflow as tf
    
    # Try to import the custom layer
    custom_objects = {}
    
    # Add compatibility wrapper for DepthwiseConv2D (handles TF version differences)
    custom_objects['DepthwiseConv2D'] = make_depthwise_conv2d_compatible()
    custom_objects['CompatibleDepthwiseConv2D'] = make_depthwise_conv2d_compatible()
    
    if custom_layer_path and os.path.exists(custom_layer_path):
        print(f"Loading custom layer from: {custom_layer_path}")
        
        # Add the directory to path so we can import
        layer_dir = os.path.dirname(os.path.abspath(custom_layer_path))
        if layer_dir not in sys.path:
            sys.path.insert(0, layer_dir)
        
        try:
            # Import the module
            import importlib.util
            spec = importlib.util.spec_from_file_location("MelSpecLayerSimple", custom_layer_path)
            mel_spec_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mel_spec_module)
            
            # Find the custom layer class(es)
            for name in dir(mel_spec_module):
                obj = getattr(mel_spec_module, name)
                if isinstance(obj, type) and issubclass(obj, tf.keras.layers.Layer):
                    if obj != tf.keras.layers.Layer:
                        custom_objects[name] = obj
                        print(f"  Found custom layer: {name}")
            
        except Exception as e:
            print(f"  Warning: Could not load custom layer: {e}")
    
    # Load the model
    print(f"\nLoading model: {model_path}")
    
    try:
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
        print("✓ Model loaded successfully")
        return model
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return None


def analyze_model(model):
    """
    Analyze the model to find the spectrogram layer and CNN entry point.
    """
    import tensorflow as tf
    
    print(f"\n{'='*70}")
    print("Model Architecture Analysis")
    print(f"{'='*70}")
    
    print(f"\nModel name: {model.name}")
    print(f"Total layers: {len(model.layers)}")
    
    print(f"\n--- Layer Summary ---")
    
    mel_spec_layer = None
    mel_spec_idx = None
    first_conv_layer = None
    first_conv_idx = None
    
    for i, layer in enumerate(model.layers):
        layer_type = type(layer).__name__
        
        try:
            output_shape = layer.output
        except:
            output_shape = "unknown"
        
        # Identify key layers
        is_mel_spec = 'mel' in layer.name.lower() or 'MelSpec' in layer_type
        is_conv = isinstance(layer, tf.keras.layers.Conv2D)
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        
        marker = ""
        if is_mel_spec:
            marker = " <-- MEL SPECTROGRAM LAYER"
            mel_spec_layer = layer
            mel_spec_idx = i
        elif is_conv and first_conv_layer is None:
            marker = " <-- FIRST CONV2D (CNN entry)"
            first_conv_layer = layer
            first_conv_idx = i
        
        print(f"  [{i:3d}] {layer.name:<40} {layer_type:<25} {str(output_shape)}")
        if marker:
            print(f"        {marker}")
    
    print(f"\n--- Input/Output ---")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    
    if mel_spec_layer:
        print(f"\n--- Cut Point Info ---")
        print(f"MelSpec layer: {mel_spec_layer.name} (index {mel_spec_idx})")
        print(f"MelSpec output shape: {mel_spec_layer.output}")
        
        if first_conv_layer:
            print(f"First Conv2D: {first_conv_layer.name} (index {first_conv_idx})")
            print(f"First Conv2D input shape: {first_conv_layer.input}")
    
    return mel_spec_layer, mel_spec_idx, first_conv_layer, first_conv_idx


def extract_cnn_model(model, cut_after_layer_idx):
    """
    Create a new model that starts after the spectrogram layer.
    
    This version properly handles multi-input layers (Concatenate, Add, etc.)
    by tracking the graph structure.
    
    Args:
        model: Full Keras model
        cut_after_layer_idx: Index of the last layer to exclude (typically BNORM_SPEC layer)
    """
    import tensorflow as tf
    
    print(f"\n{'='*70}")
    print("Extracting CNN Model")
    print(f"{'='*70}")
    
    # Get the layer we're cutting after
    cut_layer = model.layers[cut_after_layer_idx]
    print(f"Cutting after layer: {cut_layer.name}")
    
    # Get the output shape
    cut_layer_output = cut_layer.output
    if hasattr(cut_layer_output, 'shape'):
        cut_output_shape = cut_layer_output.shape
    else:
        cut_output_shape = cut_layer.output
    
    if hasattr(cut_output_shape, 'as_list'):
        shape_list = cut_output_shape.as_list()
    else:
        shape_list = list(cut_output_shape)
    
    print(f"Cut layer output shape: {tuple(shape_list)}")
    
    new_input_shape = tuple(shape_list[1:])  # Remove batch dimension
    print(f"New model input shape: {new_input_shape}")
    
    # Create new input
    new_input = tf.keras.Input(shape=new_input_shape, name='spectrogram_input')
    
    # Helper function to get source layer name from a tensor
    def get_source_layer_name(tensor):
        """Extract the source layer name from a KerasTensor."""
        if hasattr(tensor, '_keras_history'):
            history = tensor._keras_history
            # Keras 3.x: history is a KerasHistory namedtuple with (operation, node_index, tensor_index)
            if hasattr(history, 'operation'):
                return history.operation.name
            # Keras 2.x: history is (layer, node_index, tensor_index)
            elif hasattr(history, 'layer'):
                return history.layer.name
            elif isinstance(history, tuple) and len(history) >= 1:
                # Tuple format: (layer, node_index, tensor_index)
                if hasattr(history[0], 'name'):
                    return history[0].name
        return None
    
    # Build a mapping from original layer outputs to new tensors
    tensor_map = {}
    tensor_map[cut_layer.name] = new_input
    
    # Get the layers we need to process (after cut point)
    layers_to_process = model.layers[cut_after_layer_idx + 1:]
    
    print(f"\nProcessing {len(layers_to_process)} layers...")
    
    # Process layers in order, handling multi-input layers
    for layer in layers_to_process:
        # Skip InputLayer
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        
        # Find the input tensors for this layer by examining layer.input
        layer_input = layer.input
        
        # Handle single or multiple inputs
        if isinstance(layer_input, list):
            input_tensors = layer_input
        else:
            input_tensors = [layer_input]
        
        # Map original inputs to our new tensors
        new_inputs = []
        for inp_tensor in input_tensors:
            source_name = get_source_layer_name(inp_tensor)
            if source_name and source_name in tensor_map:
                new_inputs.append(tensor_map[source_name])
            else:
                # If source not found, might be from before cut point - use new_input
                if not new_inputs:
                    new_inputs.append(new_input)
        
        # Apply the layer
        try:
            if len(new_inputs) == 1:
                output = layer(new_inputs[0])
            else:
                output = layer(new_inputs)
            
            tensor_map[layer.name] = output
            print(f"  ✓ {layer.name}")
            
        except Exception as e:
            print(f"  ✗ {layer.name}: {e}")
            print(f"      Input sources: {[get_source_layer_name(t) for t in input_tensors]}")
            print(f"      Mapped inputs: {len(new_inputs)}")
            raise
    
    # Get the final output (from the last layer)
    final_layer_name = model.layers[-1].name
    if final_layer_name in tensor_map:
        final_output = tensor_map[final_layer_name]
    else:
        # Use the last tensor we created
        final_output = list(tensor_map.values())[-1]
    
    # Create the new model
    cnn_model = tf.keras.Model(inputs=new_input, outputs=final_output, name='birdnet_cnn')
    
    print(f"\n✓ Created CNN model")
    print(f"  Input: {cnn_model.input_shape}")
    print(f"  Output: {cnn_model.output_shape}")
    print(f"  Layers: {len(cnn_model.layers)}")
    
    return cnn_model


def export_to_onnx(model, output_path):
    """
    Export Keras model to ONNX format.
    Uses SavedModel as intermediate format to avoid TF2.20 compatibility issues.
    """
    print(f"\n{'='*70}")
    print("Exporting to ONNX")
    print(f"{'='*70}")
    
    try:
        import tf2onnx
        import onnx
        import tensorflow as tf
        import tempfile
        import shutil
    except ImportError:
        print("tf2onnx or onnx not installed")
        print("Install with: pip install tf2onnx onnx")
        return False
    
    # Get input shape from model
    input_shape = model.input.shape
    if hasattr(input_shape, 'as_list'):
        input_shape = tuple(input_shape.as_list())
    
    # Create input signature with batch dimension
    spec_shape = [1 if d is None else d for d in input_shape]
    
    print(f"Model input shape: {input_shape}")
    print(f"ONNX input spec shape: {spec_shape}")
    
    # Try multiple export methods
    methods = [
        ("direct_keras", _export_onnx_direct),
        ("savedmodel", _export_onnx_via_savedmodel),
        ("concrete_function", _export_onnx_via_concrete_function),
    ]
    
    for method_name, method_func in methods:
        print(f"\nTrying export method: {method_name}...")
        try:
            if method_func(model, output_path, spec_shape):
                return True
        except Exception as e:
            print(f"  Method {method_name} failed: {e}")
            continue
    
    print("\n✗ All ONNX export methods failed")
    print("You can still use the Keras .h5 model and convert manually")
    return False


def _export_onnx_direct(model, output_path, spec_shape):
    """Direct Keras to ONNX conversion."""
    import tf2onnx
    import onnx
    import tensorflow as tf
    
    input_signature = [tf.TensorSpec(shape=spec_shape, dtype=tf.float32, name='spectrogram_input')]
    
    onnx_model, _ = tf2onnx.convert.from_keras(
        model, 
        input_signature=input_signature,
        opset=13
    )
    
    onnx.save(onnx_model, output_path)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model saved to: {output_path}")
    _print_onnx_info(onnx_model)
    return True


def _export_onnx_via_savedmodel(model, output_path, spec_shape):
    """Export via SavedModel intermediate format."""
    import tf2onnx
    import onnx
    import tensorflow as tf
    import tempfile
    import shutil
    import subprocess
    
    # Create temporary directory for SavedModel
    with tempfile.TemporaryDirectory() as tmpdir:
        savedmodel_path = f"{tmpdir}/saved_model"
        
        # Save as SavedModel
        print("  Saving as TensorFlow SavedModel...")
        model.export(savedmodel_path)
        
        # Convert SavedModel to ONNX using command line (more reliable)
        print("  Converting SavedModel to ONNX...")
        result = subprocess.run([
            "python", "-m", "tf2onnx.convert",
            "--saved-model", savedmodel_path,
            "--output", output_path,
            "--opset", "13"
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"  tf2onnx CLI error: {result.stderr}")
            raise RuntimeError(result.stderr)
        
        # Validate
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"✓ ONNX model saved to: {output_path}")
        _print_onnx_info(onnx_model)
        return True


def _export_onnx_via_concrete_function(model, output_path, spec_shape):
    """Export via concrete function to avoid some TF2 issues."""
    import tf2onnx
    import onnx
    import tensorflow as tf
    
    # Create a concrete function with fixed input shape
    @tf.function(input_signature=[tf.TensorSpec(shape=spec_shape, dtype=tf.float32)])
    def model_func(x):
        return model(x, training=False)
    
    concrete_func = model_func.get_concrete_function()
    
    # Convert using the concrete function's graph
    onnx_model, _ = tf2onnx.convert.from_function(
        concrete_func,
        input_signature=[tf.TensorSpec(shape=spec_shape, dtype=tf.float32, name='spectrogram_input')],
        opset=13
    )
    
    onnx.save(onnx_model, output_path)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model saved to: {output_path}")
    _print_onnx_info(onnx_model)
    return True


def _print_onnx_info(onnx_model):
    """Print ONNX model input/output info."""
    print(f"\nONNX Model Info:")
    for inp in onnx_model.graph.input:
        shape = [d.dim_value if d.dim_value else '?' for d in inp.type.tensor_type.shape.dim]
        print(f"  Input: {inp.name} {shape}")
    for out in onnx_model.graph.output:
        shape = [d.dim_value if d.dim_value else '?' for d in out.type.tensor_type.shape.dim]
        print(f"  Output: {out.name} {shape}")


def export_to_saved_model(model, output_path):
    """
    Export to TensorFlow SavedModel format.
    """
    print(f"\n{'='*70}")
    print("Exporting to SavedModel")
    print(f"{'='*70}")
    
    try:
        model.save(output_path, save_format='tf')
        print(f"✓ SavedModel saved to: {output_path}")
        return True
    except Exception as e:
        print(f"✗ SavedModel export failed: {e}")
        return False


def test_model(model):
    """
    Test the model with dummy input.
    """
    print(f"\n{'='*70}")
    print("Testing Model")
    print(f"{'='*70}")
    
    # Create dummy input
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    
    # Replace None with 1 for batch dimension
    test_shape = tuple(1 if d is None else d for d in input_shape)
    
    print(f"Test input shape: {test_shape}")
    
    dummy_input = np.random.randn(*test_shape).astype(np.float32)
    
    try:
        output = model.predict(dummy_input, verbose=0)
        print(f"✓ Inference successful")
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
        
        # Show top predictions
        top_indices = np.argsort(output[0])[-5:][::-1]
        print(f"  Top 5 class indices: {top_indices}")
        print(f"  Top 5 scores: {output[0][top_indices]}")
        
        return True
    except Exception as e:
        print(f"✗ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Extract CNN from BirdNET Keras model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Analyze the model structure first
    python extract_cnn_from_keras.py --input audio-model.h5 \\
                                     --custom-layer MelSpecLayerSimple.py \\
                                     --analyze-only

    # Extract CNN and export to ONNX
    python extract_cnn_from_keras.py --input audio-model.h5 \\
                                     --custom-layer MelSpecLayerSimple.py \\
                                     --output birdnet_cnn.onnx

    # Specify cut point manually (use index from --analyze-only output)
    python extract_cnn_from_keras.py --input audio-model.h5 \\
                                     --custom-layer MelSpecLayerSimple.py \\
                                     --cut-after 2 \\
                                     --output birdnet_cnn.onnx
        """
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input Keras H5 model (audio-model.h5)')
    parser.add_argument('--custom-layer', '-c', type=str, default='MelSpecLayerSimple.py',
                        help='Path to custom layer Python file')
    parser.add_argument('--output', '-o', type=str, default='birdnet_cnn.onnx',
                        help='Output ONNX model path')
    parser.add_argument('--keras-output', type=str,
                        help='Also save extracted model as Keras H5')
    parser.add_argument('--savedmodel-output', type=str,
                        help='Also save as TensorFlow SavedModel')
    parser.add_argument('--cut-after', type=int,
                        help='Layer index to cut after (auto-detected if not specified)')
    parser.add_argument('--analyze-only', action='store_true',
                        help='Only analyze model, do not extract')
    
    args = parser.parse_args()
    
    print("BirdNET Keras CNN Extractor")
    print("="*70)
    
    # Check TensorFlow
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
    except ImportError:
        print("TensorFlow not installed. Run: pip install tensorflow")
        sys.exit(1)
    
    # Load model
    model = load_model_with_custom_layer(args.input, args.custom_layer)
    
    if model is None:
        print("\nFailed to load model.")
        sys.exit(1)
    
    # Analyze
    mel_spec_layer, mel_spec_idx, first_conv_layer, first_conv_idx = analyze_model(model)
    
    if args.analyze_only:
        print("\n[Analyze only mode - stopping here]")
        print(f"\nTo extract, run with: --cut-after {mel_spec_idx}")
        return
    
    # Determine cut point
    cut_after_idx = args.cut_after if args.cut_after is not None else mel_spec_idx
    
    if cut_after_idx is None:
        print("\nCould not determine cut point. Please specify --cut-after manually.")
        sys.exit(1)
    
    # Extract CNN model
    cnn_model = extract_cnn_model(model, cut_after_idx)
    
    if cnn_model is None:
        print("\nFailed to extract CNN model.")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'='*70}")
    print("Extracted CNN Model Summary")
    print(f"{'='*70}")
    cnn_model.summary()
    
    # Test
    test_model(cnn_model)
    
    # Save Keras model if requested
    if args.keras_output:
        print(f"\nSaving Keras model to: {args.keras_output}")
        cnn_model.save(args.keras_output)
        print("✓ Keras model saved")
    
    # Save SavedModel if requested
    if args.savedmodel_output:
        export_to_saved_model(cnn_model, args.savedmodel_output)
    
    # Export to ONNX
    success = export_to_onnx(cnn_model, args.output)
    
    if success:
        print(f"\n{'='*70}")
        print("SUCCESS!")
        print(f"{'='*70}")
        print(f"\nExtracted CNN model: {args.output}")
        print(f"Input shape: {cnn_model.input_shape}")
        print(f"\nThe model expects a dual-channel mel spectrogram:")
        print(f"  - Shape: (batch, 96, 511, 2)")
        print(f"  - Channel 0: Low-freq spectrogram (0-3kHz)")
        print(f"  - Channel 1: High-freq spectrogram (500Hz-15kHz)")
        print(f"\nNext steps:")
        print(f"1. Convert ONNX to RKNN using RKNN-Toolkit2")
        print(f"2. Implement spectrogram preprocessing on CPU")
        print(f"3. Deploy to Rockchip device")
    else:
        print("\nONNX export failed, but Keras model may still be usable.")


if __name__ == '__main__':
    main()
