#!/usr/bin/env python3
"""
Fix ONNX model to have static batch dimension (1 instead of dynamic).

This can help with RKNN-Toolkit2 conversion issues.
"""

import argparse
import onnx
from onnx import helper, TensorProto, shape_inference


def fix_batch_dimension(input_path: str, output_path: str, batch_size: int = 1):
    """
    Replace dynamic batch dimensions with a fixed value.
    """
    print(f"Loading: {input_path}")
    model = onnx.load(input_path)
    
    # Fix input dimensions
    print("\nInputs (before):")
    for inp in model.graph.input:
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_value:
                dims.append(str(d.dim_value))
            elif d.dim_param:
                dims.append(d.dim_param)
            else:
                dims.append("?")
        print(f"  {inp.name}: [{', '.join(dims)}]")
    
    # Fix all inputs
    for inp in model.graph.input:
        shape = inp.type.tensor_type.shape
        if len(shape.dim) > 0:
            # Check if first dim is dynamic
            first_dim = shape.dim[0]
            if first_dim.dim_param or first_dim.dim_value == 0:
                print(f"\nFixing {inp.name} batch dimension to {batch_size}")
                shape.dim[0].ClearField('dim_param')
                shape.dim[0].dim_value = batch_size
    
    # Fix output dimensions too
    for out in model.graph.output:
        shape = out.type.tensor_type.shape
        if len(shape.dim) > 0:
            first_dim = shape.dim[0]
            if first_dim.dim_param or first_dim.dim_value == 0:
                print(f"Fixing {out.name} batch dimension to {batch_size}")
                shape.dim[0].ClearField('dim_param')
                shape.dim[0].dim_value = batch_size
    
    # Run shape inference to propagate the fixed dimensions
    print("\nRunning shape inference...")
    try:
        model = shape_inference.infer_shapes(model)
    except Exception as e:
        print(f"  Warning: Shape inference failed: {e}")
        print("  Continuing without shape inference...")
    
    # Print fixed dimensions
    print("\nInputs (after):")
    for inp in model.graph.input:
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_value:
                dims.append(str(d.dim_value))
            elif d.dim_param:
                dims.append(d.dim_param)
            else:
                dims.append("?")
        print(f"  {inp.name}: [{', '.join(dims)}]")
    
    print("\nOutputs (after):")
    for out in model.graph.output:
        dims = []
        for d in out.type.tensor_type.shape.dim:
            if d.dim_value:
                dims.append(str(d.dim_value))
            elif d.dim_param:
                dims.append(d.dim_param)
            else:
                dims.append("?")
        print(f"  {out.name}: [{', '.join(dims)}]")
    
    # Validate
    print("\nValidating model...")
    try:
        onnx.checker.check_model(model)
        print("✓ Model validation passed")
    except Exception as e:
        print(f"⚠ Validation warning: {e}")
    
    # Save
    print(f"\nSaving: {output_path}")
    onnx.save(model, output_path)
    print("✓ Done!")
    
    return model


def main():
    parser = argparse.ArgumentParser(
        description='Fix ONNX model batch dimension to static value'
    )
    parser.add_argument('input', help='Input ONNX model path')
    parser.add_argument('-o', '--output', help='Output ONNX model path (default: input_fixed.onnx)')
    parser.add_argument('-b', '--batch-size', type=int, default=1,
                        help='Fixed batch size (default: 1)')
    
    args = parser.parse_args()
    
    if args.output is None:
        args.output = args.input.replace('.onnx', '_fixed.onnx')
    
    fix_batch_dimension(args.input, args.output, args.batch_size)


if __name__ == '__main__':
    main()
