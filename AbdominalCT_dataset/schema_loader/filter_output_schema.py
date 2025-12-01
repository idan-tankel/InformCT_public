import jmespath
from typing import Dict, Any




def filter_schema_before_model_creation(schema: Dict[str, Any], jmespath_query: str = None) -> Dict[str, Any]:
    """
    Filter schema properties before creating a Pydantic model.
    
    Args:
        schema: Dictionary containing the schema definition
        jmespath_query: JMESPath query for advanced filtering
        
    Returns:
        Filtered schema dictionary with only matching properties
    """
    if jmespath_query is None:
        return schema
    
    schema_def = schema.get("schema", {})
    properties = schema_def.get("properties", {})
    
    filtered_properties = {}
    
    # Use JMESPath for advanced filtering
    try:
        # Execute the query
        query_result = jmespath.search(jmespath_query, schema)
        
        if query_result is None:
            # No results found
            pass
        elif isinstance(query_result, list):
            # Check if it's a list of property names (strings)
            if query_result and isinstance(query_result[0], str):
                # It's a list of property names
                for name in query_result:
                    if name in properties:
                        filtered_properties[name] = properties[name]
            else:
                # It's a list of property objects - need to map back to names
                for prop_name, prop_def in properties.items():
                    if prop_def in query_result:
                        filtered_properties[prop_name] = prop_def
        elif isinstance(query_result, str):
            # Single property name
            if query_result in properties:
                filtered_properties[query_result] = properties[query_result]
        else:
            # Single result, find the matching property
            for prop_name, prop_def in properties.items():
                if prop_def == query_result:
                    filtered_properties[prop_name] = prop_def
    except Exception as e:
        raise ValueError(f"Invalid JMESPath query: {e}")
    
    # Create filtered schema
    filtered_schema = {
        "schema": {
            "type": schema_def.get("type", "object"),
            "properties": filtered_properties,
            "required": []  # Make all fields optional in filtered schemas
        }
    }
    
    return filtered_schema




