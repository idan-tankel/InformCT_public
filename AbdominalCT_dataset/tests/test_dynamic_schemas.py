#!/usr/bin/env python3
"""
Test script demonstrating dynamic schema filtering for model creation.

This shows how to create different Pydantic models from the same schema file
without needing multiple schema files.
"""

from schema_loader.load_output_schema import (
    load_output_model, 
    create_organ_model, 
    create_custom_model
)

def get_model_fields(model):
    """Helper function to get model fields, compatible with both Pydantic v1 and v2."""
    if hasattr(model, 'model_fields'):
        return model.model_fields
    else:
        return model.__fields__


def test_dynamic_model_creation():
    """Test creating different models from the same schema file."""
    
    schema_path = "files/schemas/schema.yaml"
    
    print("=== Testing Dynamic Model Creation ===\n")
    
    # Test 1: Create a liver-specific model using JMESPath
    print("1. Creating liver-specific model...")
    liver_model = load_output_model(
        schema_path,
        jmespath_query="schema.properties | keys(@)[? contains(@, 'liver')]",
        model_name="LiverModel"
    )
    
    # Create an instance to show it works
    liver_instance = liver_model(
        liver_cancer=False,
        liver_steatosis=True,
        liver_cirrhosis=False
    )
    print(f"   Created instance: {liver_instance}")
    print(f"   Available fields: {list(get_model_fields(liver_model).keys())}")
    
    print()
    
    # Test 2: Create a kidney-specific model
    print("2. Creating kidney-specific model...")
    kidney_model = create_organ_model(schema_path, organs="kidney")
    
    kidney_instance = kidney_model(
        kidney_atrophy=False,
        kidney_cyst=True
    )
    print(f"   Created instance: {kidney_instance}")
    print(f"   Available fields: {list(get_model_fields(kidney_model).keys())}")
    
    print()
    
    # Test 3: Create a cancer-focused model using JMESPath
    print("3. Creating cancer-focused model...")
    cancer_model = load_output_model(
        schema_path,
        jmespath_query="schema.properties | keys(@)[? contains(@, 'cancer')]",
        model_name="CancerModel"
    )
    
    cancer_instance = cancer_model(
        pancreatic_cancer=False,
        liver_cancer=True,
        colorectal_cancer=False
    )
    print(f"   Created instance: {cancer_instance}")
    print(f"   Available fields: {list(get_model_fields(cancer_model).keys())}")
    
    print()
    
    
    # Test 5: Using JMESPath for advanced filtering
    print("5. Creating model using JMESPath (all 'steatosis' properties)...")
    steatosis_model = load_output_model(
        schema_path,
        jmespath_query="schema.properties | keys(@)[? contains(@, 'steatosis')]",
        model_name="SteatosisModel"
    )
    
    steatosis_instance = steatosis_model(
        liver_steatosis=True,
        pancreatic_steatosis=False
    )
    print(f"   Created instance: {steatosis_instance}")
    print(f"   Available fields: {list(get_model_fields(steatosis_model).keys())}")
    
    print("\n=== Benefits Demonstrated ===")
    print("✅ Single schema file used for multiple specialized models")
    print("✅ No need to maintain separate schema files for different organs")
    print("✅ Dynamic filtering based on business logic needs")
    print("✅ JMESPath support for complex filtering patterns")
    print("✅ Traditional filtering for simple use cases")

if __name__ == "__main__":
    test_dynamic_model_creation()
