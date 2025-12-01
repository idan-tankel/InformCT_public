import jmespath
from typing import Dict, Any
from .load_output_schema import load_schema
import os



def filter_schema_properties(schema_path="../schema.yaml", filters=None):
    """
    Load the schema and filter properties based on specified criteria.
    
    Args:
        schema_path: Path to the schema YAML file
        filters: Dictionary of attribute filters. For example:
                {"organ": "liver"} - returns only properties with organ="liver"
                {"organ": "liver", "type": "string"} - multiple filters (AND condition)
                
    Returns:
        Dictionary mapping field_name -> field_properties for matching properties
    """
    assert os.path.exists(schema_path)
    
    if filters is None:
        filters = {}
    
    schema = load_schema(schema_path)
    schema_def = schema["schema"]
    properties = schema_def.get("properties", {})
    
    filtered_properties = {}
    
    for field_name, field_props in properties.items():
        # Check if all filter conditions are met
        matches_all_filters = True
        
        for filter_key, filter_value in filters.items():
            prop_value = field_props.get(filter_key)
            if prop_value != filter_value:
                matches_all_filters = False
                break
        
        if matches_all_filters:
            filtered_properties[field_name] = field_props
    
    return filtered_properties


def get_properties_by_organ(schema_path="../schema.yaml", organ_name=None):
    """
    Convenience function to get all properties for a specific organ.
    
    Args:
        schema_path: Path to the schema YAML file
        organ_name: Name of the organ to filter by
        
    Returns:
        Dictionary mapping field_name -> field_properties for the specified organ
    """
    if organ_name is None:
        raise ValueError("organ_name must be specified")
    
    return filter_schema_properties(schema_path, filters={"organ": organ_name})


def query_schema_properties(schema_path="../schema.yaml", jmespath_query=None):
    """
    Query schema properties using JMESPath expressions for advanced filtering.
    
    Args:
        schema_path: Path to the schema YAML file
        jmespath_query: JMESPath query string. Examples:
            - "properties.*.organ" - Get all organ values
            - "properties[?organ=='liver']" - Get all liver properties
            - "properties[?organ=='liver'].{name: @, type: type}" - Get liver property names and types
            - "properties[?type=='string' && organ=='kidney']" - Multiple conditions
            - "properties | keys(@)[?contains(@, 'hepatic')]" - Property names containing 'hepatic'
            
    Returns:
        Query results based on the JMESPath expression
    """
    assert os.path.exists(schema_path)
    
    if jmespath_query is None:
        raise ValueError("jmespath_query must be specified")
    
    try:
        schema = load_schema(schema_path)
        result = jmespath.search(jmespath_query, schema)
        return result
    except jmespath.exceptions.JMESPathError as e:
        raise ValueError(f"Invalid JMESPath query: {e}")


def filter_properties_by_query(schema_path="../schema.yaml", jmespath_query=None, return_full_props=True):
    """
    Filter schema properties using JMESPath and return them in a convenient format.
    
    Args:
        schema_path: Path to the schema YAML file
        jmespath_query: JMESPath query string
        return_full_props: If True, returns full property definitions; if False, returns query result as-is
        
    Returns:
        Dictionary mapping field_name -> field_properties for matching properties
    """
    assert os.path.exists(schema_path)
    
    if jmespath_query is None:
        raise ValueError("jmespath_query must be specified")
    
    schema = load_schema(schema_path)
    
    # If the user wants full properties, we need to extract property names first
    if return_full_props:
        # Modify query to return property names that match the condition
        if jmespath_query.startswith("properties[?"):
            # Extract the filter condition and use it to get property names
            name_query = jmespath_query.replace("properties[?", "properties | keys(@)[? ") + " | [*]"
            try:
                # Get matching property names
                matching_names = jmespath.search(name_query, schema)
                if matching_names is None:
                    matching_names = []
                
                # Return full properties for matching names
                filtered_properties = {}
                for name in matching_names:
                    if name in schema.get("schema", {}).get("properties", {}):
                        filtered_properties[name] = schema["schema"]["properties"][name]
                
                return filtered_properties
            except:
                # Fallback: try to extract names from the original query result
                query_result = jmespath.search(jmespath_query, schema)
                if isinstance(query_result, list) and len(query_result) > 0:
                    if isinstance(query_result[0], dict):
                        # If result contains property objects, try to map them back
                        properties = schema.get("schema", {}).get("properties", {})
                        filtered_properties = {}
                        for prop_name, prop_def in properties.items():
                            if prop_def in query_result:
                                filtered_properties[prop_name] = prop_def
                        return filtered_properties
                
                return query_result
    else:
        return jmespath.search(jmespath_query, schema)



def query_helper(schema_path="../schema.yaml", **kwargs):
    """
    Helper function for common query patterns. Provides a more user-friendly interface.
    
    Args:
        schema_path: Path to the schema YAML file
        **kwargs: Query parameters. Supported:
            - organ: Filter by organ name (e.g., organ="liver")
            - type: Filter by property type (e.g., type="string")
            - contains: Filter property names containing text (e.g., contains="hepatic")
            - required: If True, return only required properties
            - has_description: If True, return only properties with descriptions
            
    Returns:
        Dictionary mapping field_name -> field_properties for matching properties
        
    Examples:
        # Get all liver properties
        liver_props = query_helper("schema.yaml", organ="liver")
        
        # Get string properties for kidney
        kidney_strings = query_helper("schema.yaml", organ="kidney", type="string")
        
        # Get properties containing "hepatic"
        hepatic_props = query_helper("schema.yaml", contains="hepatic")
    """
    conditions = []
    
    if "organ" in kwargs:
        conditions.append(f"organ=='{kwargs['organ']}'")
    
    if "type" in kwargs:
        conditions.append(f"type=='{kwargs['type']}'")
    
    if "required" in kwargs and kwargs["required"]:
        # This is more complex, needs to check against schema.required
        pass  # TODO: Implement required filter
    
    if "has_description" in kwargs and kwargs["has_description"]:
        conditions.append("description != null")
    
    # Build the JMESPath query
    if conditions:
        condition_str = " && ".join(conditions)
        jmespath_query = f"properties[?{condition_str}]"
    else:
        jmespath_query = "properties"
    
    # Handle 'contains' filter separately as it applies to property names
    if "contains" in kwargs:
        contains_text = kwargs["contains"]
        if conditions:
            # Combine with property-based conditions
            filtered_props = filter_properties_by_query(schema_path, jmespath_query)
            # Now filter by name
            result = {}
            for prop_name, prop_def in filtered_props.items():
                if contains_text.lower() in prop_name.lower():
                    result[prop_name] = prop_def
            return result
        else:
            # Just filter by name
            name_query = f"properties | keys(@)[? contains(@, '{contains_text}')]"
            prop_names = query_schema_properties(schema_path, name_query)
            if prop_names:
                schema = load_schema(schema_path)
                properties = schema.get("schema", {}).get("properties", {})
                return {name: properties[name] for name in prop_names if name in properties}
            return {}
    
    return filter_properties_by_query(schema_path, jmespath_query)