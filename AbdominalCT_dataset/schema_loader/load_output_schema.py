from typing import Dict, Any, Type, List, Optional, Union
from pydantic import BaseModel, Field, validator, create_model
# from langchain.output_parsers.retry import OutputParserException
from .filter_output_schema import filter_schema_before_model_creation
from langchain_core.exceptions import OutputParserException
import yaml
import os
import jmespath
import argparse
import json
import re

def load_schema(schema_path: str) -> Dict[str, Any]:
    """
    Load the schema from a YAML file.

    Args:
        schema_path: Path to the YAML schema file.

    Returns:
        Dictionary containing the parsed schema
    """
    with open(schema_path, 'r') as file:
        return yaml.safe_load(file)




def create_nested_model(properties: Dict[str, Any], required: List[str] = None, model_name: str = "NestedModel") -> Type[BaseModel]:
    """
    Create a nested Pydantic model from properties dictionary.
    
    Args:
        properties: Dictionary of properties for the nested model
        required: List of required field names
        model_name: Name for the nested model
        
    Returns:
        A Pydantic model class for the nested object
    """
    if not properties:
        return Dict[str, Any]
    
    if required is None:
        required = []  # Don't default to all properties
    
    field_definitions = {}
    validators = {}
    fields_with_allowed_values = {}
    
    for field_name, field_props in properties.items():
        description = field_props.get("description", "")
        # Check for field-level required property, fallback to global required list
        is_required = field_props.get("required", False) or (required and field_name in required)
        
        # Determine field type based on schema type
        if field_props.get("type") == "integer" or field_props.get("type") == "int":
            field_type = int
        elif field_props.get("type") == "number" or field_props.get("type") == "float":
            field_type = float
        elif field_props.get("type") == "boolean" or field_props.get("type") == "bool":
            field_type = bool
        elif field_props.get("type") == "array" or field_props.get("type") == "list":
            field_type = List[str]
        elif field_props.get("type") == "object":
            # Recursively create nested models
            nested_properties = field_props.get("properties", {})
            # For nested objects, let each nested field handle its own required status
            nested_required = []
            nested_model_name = f"{model_name}_{field_name.capitalize()}"
            field_type = create_nested_model(nested_properties, nested_required, nested_model_name)
        else:
            field_type = str
            
        # Check for allowed values
        allowed_values = field_props.get("allowed_values")
        if allowed_values is not None and isinstance(allowed_values, list):
            fields_with_allowed_values[field_name] = allowed_values        
        # Create Field with appropriate settings, including allowed_values in extra
        field_kwargs = {"description": description}
        if allowed_values is not None:
            field_kwargs["json_schema_extra"] = {"allowed_values": allowed_values}
        if not is_required:
            field_kwargs["default"] = None
        
        field_definitions[field_name] = (
            Optional[field_type] if not is_required else field_type,
            Field(**field_kwargs)
        )
    
    # Create validation for fields with allowed values
    for field_name, allowed_values in fields_with_allowed_values.items():
        validator_name = f"validate_{field_name}"
        
        def make_validator(field: str, allowed_vals: List[Any]):
            def validate_field(cls, v, **kwargs):
                if v is not None and v not in allowed_vals:
                    allowed_str = ", ".join([str(val) for val in allowed_vals])
                    raise OutputParserException(f"'{v}' is not a valid value for {field}. Allowed values: {allowed_str}")
                    # raise ValueError(f"'{v}' is not a valid value for {field}. Allowed values: {allowed_str}")
                return v
            return validate_field
        
        validators[validator_name] = validator(field_name, allow_reuse=True)(make_validator(field_name, allowed_values))
    
    # Create the nested model with validators included
    nested_model = create_model(model_name, **field_definitions, __validators__=validators)
    
    return nested_model


def create_pydantic_model_from_schema(schema: Dict[str, Any], model_name: str = "DynamicModel", 
                                    jmespath_query: str = None) -> Type[BaseModel]:
    """
    Create a Pydantic model dynamically from a schema dictionary with support for nested objects.
    
    Args:
        schema: Dictionary containing the schema definition
        model_name: Name for the generated model
        jmespath_query: Optional JMESPath query to filter properties before model creation
        
    Returns:
        A Pydantic model class based on the (filtered) schema
    """
    if not isinstance(schema, dict) or "properties" not in schema.get("schema", {}):
        raise ValueError("Invalid schema format")
    
    # Apply filtering before model creation if specified
    if jmespath_query:
        schema = filter_schema_before_model_creation(schema, jmespath_query)
    
    schema_def = schema.get("schema", {})
    properties = schema_def.get("properties", {})
    required = schema_def.get("required", [])  # Don't default to all properties
    
    field_definitions = {}
    validators = {}
    fields_with_allowed_values = {}
    
    for field_name, field_props in properties.items():
        description = field_props.get("description", "")
        # Check for field-level required property, fallback to global required list
        is_required = field_props.get("required", False) or (required and field_name in required)
        allow_multiple = field_props.get("allow_multiple", False)
        
        # Determine field type based on schema type
        if field_props.get("type") == "integer" or field_props.get("type") == "int":
            field_type = int
        elif field_props.get("type") == "number" or field_props.get("type") == "float":
            field_type = float
        elif field_props.get("type") == "boolean" or field_props.get("type") == "bool":
            field_type = bool
        elif field_props.get("type") == "array" or field_props.get("type") == "list" or field_props.get("type").startswith("List"):
            # Handle array/list types with proper item type detection
            # Check if it's a List type specified as string
            # Extract items type from List[type] pattern or use items property
            list_pattern = re.search(r'^List\[(.+)\]$', field_props.get("type", ""))
            if list_pattern:
                # Extract type from List[type] pattern using regex
                items_type = list_pattern.group(1)
            else:
                # Use items property or default to string
                items_type = field_props.get("items", {}).get("type", "string")
            if items_type == "integer" or items_type == "int":
                field_type = List[int]
            elif items_type == "number" or items_type == "float":
                field_type = List[float]
            elif items_type == "boolean" or items_type == "bool":
                field_type = List[bool]
            else:
                field_type = List[str]
        elif field_props.get("type") == "object":
            # Handle nested objects
            nested_properties = field_props.get("properties", {})
            # For nested objects, we don't use the parent's "required" boolean field
            # Instead, each nested field has its own "required" property
            nested_required = []  # Let each nested field handle its own required status
            nested_model_name = f"{model_name}_{field_name.capitalize()}"
            
            if nested_properties:
                nested_model = create_nested_model(nested_properties, nested_required, nested_model_name)
                # If allow_multiple is True, make it a list of nested models
                field_type = List[nested_model] if allow_multiple else nested_model
            else:
                # Fallback to dictionary if no properties defined
                field_type = List[Dict[str, Any]] if allow_multiple else Dict[str, Any]
        else:
            field_type = str
            
        # Check for allowed values
        allowed_values = field_props.get("allowed_values")
        if allowed_values is not None and isinstance(allowed_values, list):
            fields_with_allowed_values[field_name] = allowed_values
        
        # Create Field with appropriate settings, including allowed_values in json_schema_extra
        field_kwargs = {"description": description}
        if allowed_values is not None:
            field_kwargs["json_schema_extra"] = {"allowed_values": allowed_values}
        if not is_required:
            field_kwargs["default"] = None
        
        field_definitions[field_name] = (
            Optional[field_type] if not is_required else field_type,
            Field(**field_kwargs)
        )
    
    # Create validation for fields with allowed values
    for field_name, allowed_values in fields_with_allowed_values.items():
        validator_name = f"validate_{field_name}"
        
        def make_validator(field: str, allowed_vals: List[Any]):
            def validate_field(cls, v, **kwargs):
                if v is not None and v not in allowed_vals:
                    allowed_str = ", ".join([str(val) for val in allowed_vals])
                    raise ValueError(f"'{v}' is not a valid value for {field}. Allowed values: {allowed_str}")
                return v
            return validate_field
        
        validators[validator_name] = validator(field_name, allow_reuse=True)(make_validator(field_name, allowed_values))
    
    # Create the model dynamically with validators included
    model = create_model(model_name, **field_definitions, __validators__=validators)
    
    return model

def load_output_model(schema_path="../schema.yaml", jmespath_query: str = None, model_name: str = "DynamicModel"):
    """
    Load schema and create a Pydantic model, optionally filtering properties first.
    
    Args:
        schema_path: Path to the schema YAML file
        jmespath_query: Optional JMESPath query to filter properties before model creation
        model_name: Name for the generated model
        
    Returns:
        A Pydantic model class based on the (filtered) schema
    """
    assert os.path.exists(schema_path)
    
    # Load schema from file
    schema = load_schema(schema_path)
    print(f"Schema loaded successfully from {schema_path}")
    
    # Create Pydantic model with optional filtering
    DynamicModel = create_pydantic_model_from_schema(schema, model_name, jmespath_query)
    
    # Show what was filtered if filtering was applied
    if jmespath_query:
        filtered_schema = filter_schema_before_model_creation(schema, jmespath_query)
        filtered_props = list(filtered_schema["schema"]["properties"].keys())
        print(f"Created filtered model '{DynamicModel.__name__}' with {len(filtered_props)} properties: {filtered_props}")
    else:
        print(f"Created model: {DynamicModel.__name__}")
    
    return DynamicModel


def create_organ_model(schema_path="../schema.yaml", organs: List[str] = None, model_name: str = None):
    """
    Create a Pydantic model with properties for a specific organ.
    
    Args:
        schema_path: Path to the schema YAML file
        organ: Organ name to filter by
        model_name: Name for the generated model (auto-generated if not provided)
        
    Returns:
        A Pydantic model class with only properties for the specified organ
    """
    if organs is None:
        raise ValueError("organs must be specified")
    
    if model_name is None:
        model_name = f"{str(organs).capitalize()}Model"
    
    # Load schema and manually filter by organ (simpler than complex JMESPath)
    schema = load_schema(schema_path)
    all_properties = schema.get("schema", {}).get("properties", {})
    
    filtered_properties = {}
    for prop_name, prop_def in all_properties.items():
        if prop_def.get("organ") in organs:
            filtered_properties[prop_name] = prop_def
    
    # Create filtered schema
    filtered_schema = {
        "schema": {
            "type": "object",
            "properties": filtered_properties,
            "required": []  # Make all optional for organ-specific model
        }
    }
    
    print(f"Schema loaded successfully from {schema_path}")
    DynamicModel = create_pydantic_model_from_schema(filtered_schema, model_name)
    print(f"Created organ model '{model_name}' with {len(filtered_properties)} properties: {list(filtered_properties.keys())}")
    
    return DynamicModel


def load_output_schema_organs(schema_path="../schema.yaml"):
    """
    Load the schema and extract organ attributes from the properties.
    
    Args:
        schema_path: Path to the schema YAML file
    
    Returns:
        Dictionary mapping field_name -> organ for matching properties
    """
    assert os.path.exists(schema_path)
        # try:
        # Load schema from file
    schema = load_schema(schema_path)
    organ_dict = {}
    schema_def = schema["schema"]
    properties = schema_def.get("properties", {})
    
    for field_name, field_props in properties.items():
        organ = field_props.get("organ")
        if organ is not None:
            organ_dict[field_name] = organ
    
    return organ_dict


def schema_with_allowed_values(schema_class):
    """
    Returns a string representation of the schema with allowed values (enums) for each field, if present.
    Handles nested models recursively.
    """
    from pydantic import BaseModel
    import json
    import inspect

    def get_field_info(field, field_name=""):
        info = {
            "type": str(field.annotation),
            "description": getattr(field, "description", "") or "",
        }
        
        # Check for allowed values (enums)
        if hasattr(field.annotation, "__members__"):  # Enum
            info["allowed_values"] = list(field.annotation.__members__.keys())
        elif hasattr(field, "json_schema_extra") and field.json_schema_extra and "allowed_values" in field.json_schema_extra:
            info["allowed_values"] = field.json_schema_extra["allowed_values"]
        
        # Handle nested models recursively
        annotation = field.annotation
        
        # Handle Optional types - extract the inner type
        if hasattr(annotation, "__origin__") and annotation.__origin__ is Union:
            # Extract non-None type from Optional (Union[T, None])
            non_none_args = [arg for arg in annotation.__args__ if arg is not type(None)]
            if non_none_args:
                annotation = non_none_args[0]
        
        # Handle List types - extract the inner type
        if hasattr(annotation, "__origin__") and annotation.__origin__ is list:
            if annotation.__args__:
                annotation = annotation.__args__[0]
        
        # Check if the annotation is a Pydantic model (nested object)
        if (inspect.isclass(annotation) and 
            issubclass(annotation, BaseModel) and 
            hasattr(annotation, "model_fields")):
            
            # Recursively get nested fields
            nested_fields = {}
            for nested_name, nested_field in annotation.model_fields.items():
                nested_fields[nested_name] = get_field_info(nested_field, f"{field_name}.{nested_name}" if field_name else nested_name)
            
            info["nested_fields"] = nested_fields
            info["is_nested_model"] = True
        
        return info

    def flatten_schema(schema_dict, parent_key=""):
        """
        Flatten nested schema into a flat dictionary with dot notation keys
        """
        flattened = {}
        
        for key, value in schema_dict.items():
            full_key = f"{parent_key}.{key}" if parent_key else key
            
            if value.get("is_nested_model") and "nested_fields" in value:
                # Add the nested model field itself
                model_info = {k: v for k, v in value.items() if k not in ["nested_fields", "is_nested_model"]}
                model_info["is_nested_model"] = True
                flattened[full_key] = model_info
                
                # Recursively flatten nested fields
                nested_flattened = flatten_schema(value["nested_fields"], full_key)
                flattened.update(nested_flattened)
            else:
                flattened[full_key] = value
        
        return flattened

    # Get the hierarchical schema
    hierarchical_schema = {}
    for name, field in schema_class.model_fields.items():
        hierarchical_schema[name] = get_field_info(field, name)

    # Flatten the schema to include all nested fields
    flat_schema = flatten_schema(hierarchical_schema)

    return json.dumps(flat_schema, indent=4)