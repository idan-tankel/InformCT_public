#!/usr/bin/env python3
"""Test script to verify that the nested allowed_values validation is working correctly."""

import sys
import os
from schema_loader.load_output_schema import load_output_model

def test_validation():
    """Test the validation of nested allowed_values."""
    
    # Load the schema
    schema_file = "files/schemas/ListFindings_nested.yaml"
    if not os.path.exists(schema_file):
        print(f"Schema file not found: {schema_file}")
        return False
    
    try:
        # Load the model
        DynamicModel = load_output_model(schema_file)
        print(f"Successfully loaded model: {DynamicModel.__name__}")
        
        # Test 1: Valid organ value
        print("\nTest 1: Valid organ value")
        try:
            valid_data = {
                "finding": {
                    "abnormality_name": "nodule",
                    "organ": "liver"  # This should be valid
                }
            }
            instance = DynamicModel(**valid_data)
            print(f"✅ Valid data accepted: {instance}")
        except Exception as e:
            print(f"❌ Valid data rejected: {e}")
            return False
        
        # Test 2: Invalid organ value
        print("\nTest 2: Invalid organ value")
        try:
            invalid_data = {
                "finding": {
                    "abnormality_name": "nodule", 
                    "organ": "heart"  # This should be invalid
                }
            }
            instance = DynamicModel(**invalid_data)
            print(f"❌ Invalid data accepted (should have been rejected): {instance}")
            return False
        except ValueError as e:
            print(f"✅ Invalid data correctly rejected: {e}")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return False
            
        # Test 3: Valid multiple findings
        print("\nTest 3: Multiple findings with valid organs")
        try:
            multiple_data = {
                "finding": [
                    {
                        "abnormality_name": "nodule",
                        "organ": "liver"
                    },
                    {
                        "abnormality_name": "mass",
                        "organ": "kidney_left"
                    }
                ]
            }
            instance = DynamicModel(**multiple_data)
            print(f"✅ Multiple valid findings accepted: {instance}")
        except Exception as e:
            print(f"❌ Multiple valid findings rejected: {e}")
            return False
            
        # Test 4: Mixed valid/invalid organs
        print("\nTest 4: Mixed valid/invalid organs")
        try:
            mixed_data = {
                "finding": [
                    {
                        "abnormality_name": "nodule",
                        "organ": "liver"  # valid
                    },
                    {
                        "abnormality_name": "mass", 
                        "organ": "brain"  # invalid
                    }
                ]
            }
            instance = DynamicModel(**mixed_data)
            print(f"❌ Mixed data accepted (should have been rejected): {instance}")
            return False
        except ValueError as e:
            print(f"✅ Mixed data correctly rejected: {e}")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return False
            
        print("\n✅ All validation tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

if __name__ == "__main__":
    success = test_validation()
    sys.exit(0 if success else 1)
