"""
Azure OpenAI Configuration Helper

This module provides a consistent way to load Azure OpenAI configuration
from either environment variables or a keys module (for backward compatibility).

See CONFIG_TEMPLATE.md for setup instructions.
"""

import os
import sys


def load_azure_config():
    """
    Load Azure OpenAI configuration from environment variables or keys module.
    
    Returns:
        dict: Configuration dictionary with Azure OpenAI settings
    """
    config = {}
    
    # Try to import from keys module (backward compatibility)
    try:
        from keys.azure_keys import (
            APIM_KEY, OPENAI_DEPLOYMENT_MODEL,
            APP_CLIENT_ID, APP_CLIENT_SECRET,
            OPENAI_ENDPOINT, OPENAI_AZURE_API_VERSION
        )
        config['APIM_KEY'] = APIM_KEY
        config['OPENAI_DEPLOYMENT_MODEL'] = OPENAI_DEPLOYMENT_MODEL
        config['APP_CLIENT_ID'] = APP_CLIENT_ID
        config['APP_CLIENT_SECRET'] = APP_CLIENT_SECRET
        config['OPENAI_ENDPOINT'] = OPENAI_ENDPOINT
        config['OPENAI_AZURE_API_VERSION'] = OPENAI_AZURE_API_VERSION
        print("Loaded configuration from keys module.")
    except (ModuleNotFoundError, ImportError):
        # Use environment variables
        config['APIM_KEY'] = os.environ.get('AZURE_OPENAI_API_KEY', '')
        config['OPENAI_DEPLOYMENT_MODEL'] = os.environ.get('AZURE_OPENAI_DEPLOYMENT_MODEL', 'gpt-4')
        config['APP_CLIENT_ID'] = os.environ.get('AZURE_APP_CLIENT_ID', '')
        config['APP_CLIENT_SECRET'] = os.environ.get('AZURE_APP_CLIENT_SECRET', '')
        config['OPENAI_ENDPOINT'] = os.environ.get('AZURE_OPENAI_ENDPOINT', '')
        config['OPENAI_AZURE_API_VERSION'] = os.environ.get('AZURE_OPENAI_API_VERSION', '2023-05-15')
        print("Loaded configuration from environment variables.")
        print("See CONFIG_TEMPLATE.md for setup instructions.")
    
    # Validate critical settings
    if not config['APIM_KEY']:
        print("Error: Azure OpenAI API key not found.")
        print("Please set AZURE_OPENAI_API_KEY environment variable or configure keys module.")
        print("See CONFIG_TEMPLATE.md for detailed instructions.")
        sys.exit(1)
    
    return config


def setup_environment(config=None):
    """
    Set up environment variables for Azure OpenAI.
    
    Args:
        config (dict, optional): Configuration dictionary. If None, loads using load_azure_config()
    """
    if config is None:
        config = load_azure_config()
    
    os.environ["APP_CLIENT_ID"] = config['APP_CLIENT_ID']
    os.environ["APP_CLIENT_SECRET"] = config['APP_CLIENT_SECRET']
    os.environ["OPENAI_API_VERSION"] = config['OPENAI_AZURE_API_VERSION']
    os.environ["AZURE_OPENAI_ENDPOINT"] = config['OPENAI_ENDPOINT']
    
    return config
