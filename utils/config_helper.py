"""
Azure OpenAI Configuration Helper

This module provides a consistent way to load Azure OpenAI configuration
from either environment variables or a keys module (for backward compatibility).

See CONFIG_TEMPLATE.md for setup instructions.
"""

import os
import sys


def load_azure_config(require_key: bool = False):
    """
    Load Azure OpenAI configuration from environment variables or keys module.

    Parameters
    ----------
    require_key : bool
        When ``True``, exit with an error message if the API key is not found.
        When ``False`` (the default), return an incomplete config dict and let
        the caller decide whether to proceed — useful for non-Azure providers.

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
    
    if not config['APIM_KEY']:
        msg = (
            "Azure OpenAI API key not found. "
            "Please set AZURE_OPENAI_API_KEY environment variable or configure the keys module. "
            "See CONFIG_TEMPLATE.md for detailed instructions."
        )
        if require_key:
            print(f"Error: {msg}")
            sys.exit(1)
        else:
            print(f"Warning: {msg}")
            print("If you are using a non-Azure LLM provider, this warning can be ignored.")
    
    return config


def setup_environment(config=None, llm_provider: str = None):
    """
    Set up environment variables for Azure OpenAI.

    For non-Azure providers (``"ollama"``, ``"huggingface"``, ``"llamacpp"``)
    Azure credentials are not required and the function skips the key
    validation step.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary.  If ``None``, loads using
        :func:`load_azure_config`.
    llm_provider : str, optional
        Active LLM provider type.  Reads ``LLM_PROVIDER`` environment variable
        when not supplied.  Defaults to ``"azure"`` for backward compatibility.

    Returns
    -------
    dict
        The resolved configuration dictionary.
    """
    _NON_AZURE_PROVIDERS = {"ollama", "huggingface", "llamacpp", "local_openai"}

    if llm_provider is None:
        llm_provider = os.environ.get("LLM_PROVIDER", "azure")

    require_key = llm_provider not in _NON_AZURE_PROVIDERS

    if config is None:
        config = load_azure_config(require_key=require_key)
    
    os.environ["APP_CLIENT_ID"] = config.get('APP_CLIENT_ID', '')
    os.environ["APP_CLIENT_SECRET"] = config.get('APP_CLIENT_SECRET', '')
    os.environ["OPENAI_API_VERSION"] = config.get('OPENAI_AZURE_API_VERSION', '')
    os.environ["AZURE_OPENAI_ENDPOINT"] = config.get('OPENAI_ENDPOINT', '')
    
    return config

