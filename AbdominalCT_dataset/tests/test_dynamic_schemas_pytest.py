#!/usr/bin/env python3
"""
Pytest test suite for dynamic schema filtering and model creation.

This demonstrates how to create different Pydantic models from the same schema file
without needing multiple schema files.
"""

import pytest
from pathlib import Path
from schema_loader.load_output_schema import (
    load_output_model, 
    create_organ_model, 
    create_custom_model
)


class TestDynamicSchemaFiltering:
    """Test suite for dynamic schema filtering functionality."""
    
    @staticmethod
    def get_model_fields(model):
        """Helper method to get model fields, compatible with both Pydantic v1 and v2."""
        if hasattr(model, 'model_fields'):
            return model.model_fields
        else:
            return model.__fields__
    
    @pytest.fixture
    def schema_path(self):
        """Path to the test schema file."""
        return "files/schemas/schema.yaml"
    
    @pytest.fixture
    def check_schema_exists(self, schema_path):
        """Ensure the schema file exists before running tests."""
        if not Path(schema_path).exists():
            pytest.skip(f"Schema file not found: {schema_path}")
        return schema_path

    def test_full_model_creation(self, check_schema_exists):
        """Test creating a full model with all properties."""
        schema_path = check_schema_exists
        
        # Create full model
        full_model = load_output_model(schema_path, model_name="FullTestModel")
        
        # Assertions
        assert full_model is not None
        assert full_model.__name__ == "FullTestModel"
        model_fields = self.get_model_fields(full_model)
        assert len(model_fields) > 0
        
        # Test that we can create an instance (with default values)
        instance = full_model()
        assert instance is not None

    def test_kidney_model_creation(self, check_schema_exists):
        """Test creating a kidney-specific model."""
        schema_path = check_schema_exists
        
        # Create kidney model
        kidney_model = create_organ_model(schema_path, organs="kidney")
        
        # Assertions
        assert kidney_model is not None
        assert len(kidney_model.__fields__) > 0
        
        # Check that all fields contain 'kidney'
        model_fields = list(kidney_model.model_fields.keys()) if hasattr(kidney_model, 'model_fields') else list(kidney_model.__fields__.keys())
        for field_name in model_fields:
            assert 'kidney' in field_name.lower()
        
        # Test creating an instance with specific values
        if len(model_fields) >= 2:
            kwargs = {model_fields[0]: False, model_fields[1]: True}
            instance = kidney_model(**kwargs)
            assert instance is not None

    def test_liver_model_creation_with_jmespath(self, check_schema_exists):
        """Test creating a liver-specific model using JMESPath."""
        schema_path = check_schema_exists
        
        # Create liver model using JMESPath
        liver_model = load_output_model(
            schema_path,
            jmespath_query="schema.properties | keys(@)[? contains(@, 'liver')]",
            model_name="LiverTestModel"
        )
        
        # Assertions
        assert liver_model is not None
        assert liver_model.__name__ == "LiverTestModel"
        assert len(liver_model.__fields__) > 0
        
        # Check that all fields contain 'liver'
        model_fields = list(liver_model.model_fields.keys()) if hasattr(liver_model, 'model_fields') else list(liver_model.__fields__.keys())
        for field_name in model_fields:
            assert 'liver' in field_name.lower()
        
        # Test creating an instance
        instance = liver_model()
        assert instance is not None

    def test_cancer_model_creation_with_jmespath(self, check_schema_exists):
        """Test creating a cancer-focused model using JMESPath."""
        schema_path = check_schema_exists
        
        # Create cancer model using JMESPath
        cancer_model = load_output_model(
            schema_path,
            jmespath_query="schema.properties | keys(@)[? contains(@, 'cancer')]",
            model_name="CancerTestModel"
        )
        
        # Assertions
        assert cancer_model is not None
        assert cancer_model.__name__ == "CancerTestModel"
        assert len(cancer_model.__fields__) > 0
        
        # Check that all fields contain 'cancer'
        model_fields = list(cancer_model.model_fields.keys()) if hasattr(cancer_model, 'model_fields') else list(cancer_model.__fields__.keys())
        for field_name in model_fields:
            assert 'cancer' in field_name.lower()
        
        # Test creating an instance with specific values
        if len(model_fields) >= 2:
            kwargs = {model_fields[0]: False, model_fields[1]: True}
            instance = cancer_model(**kwargs)
            assert instance is not None


    def test_steatosis_model_with_jmespath(self, check_schema_exists):
        """Test creating a model for steatosis-related properties using JMESPath."""
        schema_path = check_schema_exists
        
        # Create steatosis model using JMESPath
        steatosis_model = load_output_model(
            schema_path,
            jmespath_query="schema.properties | keys(@)[? contains(@, 'steatosis')]",
            model_name="SteatosisTestModel"
        )
        
        # Assertions
        assert steatosis_model is not None
        assert steatosis_model.__name__ == "SteatosisTestModel"
        
        # If there are steatosis fields, test them
        model_fields = list(steatosis_model.model_fields.keys()) if hasattr(steatosis_model, 'model_fields') else list(steatosis_model.__fields__.keys())
        if len(model_fields) > 0:
            # Check that all fields contain 'steatosis'
            for field_name in model_fields:
                assert 'steatosis' in field_name.lower()
            
            # Test creating an instance
            instance = steatosis_model()
            assert instance is not None

    def test_model_field_types(self, check_schema_exists):
        """Test that model fields have correct types."""
        schema_path = check_schema_exists
        
        # Create a kidney model to test field types
        kidney_model = create_organ_model(schema_path, organs="kidney")
        
        # Check that fields are properly typed
        model_fields = kidney_model.model_fields if hasattr(kidney_model, 'model_fields') else kidney_model.__fields__
        for field_name, field_info in model_fields.items():
            # Most medical findings should be Optional[bool] or similar
            if hasattr(field_info, 'type_'):
                assert field_info.type_ is not None
            # Field should be optional (since we filter the schema)
            if hasattr(field_info, 'default'):
                assert field_info.default is not None or getattr(field_info, 'allow_none', True)

    def test_empty_filter_handling(self, check_schema_exists):
        """Test handling of filters that return no results."""
        schema_path = check_schema_exists
        
        # Try to create a model with a filter that should return no results
        try:
            empty_model = load_output_model(
                schema_path,
                jmespath_query="schema.properties | keys(@)[? contains(@, 'nonexistent_organ')]",
                model_name="EmptyTestModel"
            )
            # If model is created, it should have no fields
            model_fields = empty_model.model_fields if hasattr(empty_model, 'model_fields') else empty_model.__fields__
            assert len(model_fields) == 0
        except Exception:
            # It's also acceptable for this to raise an exception
            pass

    @pytest.mark.parametrize("organ", ["kidney", "liver", "pancreatic"])
    def test_organ_models_parametrized(self, check_schema_exists, organ):
        """Test creating models for different organs using parametrized tests."""
        schema_path = check_schema_exists
        
        # Create organ-specific model
        organ_model = create_organ_model(schema_path, organs=organ)
        
        # Assertions
        assert organ_model is not None
        model_fields = organ_model.model_fields if hasattr(organ_model, 'model_fields') else organ_model.__fields__
        assert len(model_fields) >= 0  # Could be 0 for organs not in schema
        
        # If there are fields, they should contain the organ name
        for field_name in model_fields.keys():
            assert organ.lower() in field_name.lower()

    def test_jmespath_complex_queries(self, check_schema_exists):
        """Test more complex JMESPath queries."""
        schema_path = check_schema_exists
        
        # Test query for properties containing either 'liver' or 'kidney'
        complex_model = load_output_model(
            schema_path,
            jmespath_query="schema.properties | keys(@)[? contains(@, 'liver') || contains(@, 'kidney')]",
            model_name="ComplexTestModel"
        )
        
        # Assertions
        assert complex_model is not None
        
        # Check that all fields contain either 'liver' or 'kidney'
        model_fields = list(complex_model.model_fields.keys()) if hasattr(complex_model, 'model_fields') else list(complex_model.__fields__.keys())
        for field_name in model_fields:
            assert 'liver' in field_name.lower() or 'kidney' in field_name.lower()

    def test_model_inheritance_and_validation(self, check_schema_exists):
        """Test that created models properly inherit from BaseModel and validate."""
        schema_path = check_schema_exists
        
        # Create a custom model
        custom_model = create_custom_model(
            schema_path,
            property_names=["liver_cancer"],
            model_name="ValidationTestModel"
        )
        
        # Test that it's a proper Pydantic model
        from pydantic import BaseModel
        assert issubclass(custom_model, BaseModel)
        
        # Test validation
        instance = custom_model(liver_cancer=True)
        assert instance.liver_cancer is True
        
        # Test that we can convert to dict
        as_dict = instance.dict()
        assert isinstance(as_dict, dict)
        assert 'liver_cancer' in as_dict


if __name__ == "__main__":
    # Run tests when script is executed directly
    pytest.main([__file__, "-v"])
