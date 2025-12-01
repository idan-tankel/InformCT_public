import argparse
import yaml
import json
import os
import sys
from pathlib import Path

# Add parent directory to path to import from models and utils
sys.path.append(str(Path(__file__).parent.parent))

from models import load_llm
from langchain.prompts import PromptTemplate
from utils.load_prompt import load_prompt


def load_config(config_file):
    """Load configuration from YAML or INI-like format"""
    if config_file.endswith('.yaml') or config_file.endswith('.yml'):
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    elif config_file.endswith('.json'):
        with open(config_file, 'r') as f:
            return json.load(f)
    else:
        # Try to parse as simple key=value format
        config = {}
        findings = {}
        with open(config_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Handle findings keys (ending with _findings)
                    if key.endswith('_findings'):
                        organ = key.replace('_findings', '')
                        # Split comma-separated values
                        findings[organ] = [item.strip() for item in value.split(',')]
                    else:
                        config[key] = value
        
        # Add findings to config if any were found
        if findings:
            config['findings'] = findings
        
        return config


def create_jinja_prompt(prompt_file, **kwargs):
    """Create a Jinja2 prompt template and render it with the provided variables"""
    with open(prompt_file, 'r') as f:
        template_content = f.read()
    
    # Create Jinja2 template
    prompt_template = PromptTemplate(
        template_format="jinja2",
        template=template_content,
        input_variables=list(kwargs.keys())
    )
    
    # Format the prompt with the provided variables
    formatted_prompt = prompt_template.format(**kwargs)
    return formatted_prompt


def process_clustering_request(model_name, prompt_file, organ, findings, **additional_vars):
    """
    Process a clustering request using the specified model and prompt
    
    Args:
        model_name: Name of the LLM model to use
        prompt_file: Path to the Jinja2 prompt template file
        organ: The organ name for clustering
        findings: Dictionary containing findings for the organ
        **additional_vars: Additional variables to pass to the prompt template
    """
    
    # Load the language model
    print(f"Loading model: {model_name}")
    llm = load_llm(model_name)
    
    # Prepare prompt variables
    prompt_vars = {
        'organ': organ,
        'findings': findings,
        **additional_vars
    }
    
    # Create and format the prompt
    print(f"Loading prompt from: {prompt_file}")
    formatted_prompt = create_jinja_prompt(prompt_file, **prompt_vars)
    
    print(f"Processing clustering for organ: {organ}")
    print(f"Number of findings: {len(findings.get(organ, []))}")
    print("-" * 50)
    print("Prompt:")
    print(formatted_prompt)
    print("-" * 50)
    
    try:
        # Generate response
        print("Generating response...")
        result = llm.invoke(formatted_prompt)
        response = result.content if hasattr(result, "content") else str(result)
        
        print("Response:")
        print(response)
        
        return response
        
    except Exception as e:
        print(f"Error processing request: {e}")
        return None


def main():
    """Main function to run the clustering utility"""
    parser = argparse.ArgumentParser(description="Cluster findings using LLM")
    parser.add_argument("--prompt-file", type=str, required=True,
                        help="Path to the Jinja2 prompt template file")
    parser.add_argument("--config-file", type=str, required=True,
                        help="Path to the configuration file (YAML, JSON, or INI-like format)")
    parser.add_argument("--model-name", type=str, default="medgemma",
                        help="Name of the LLM model to use")
    parser.add_argument("--organ", type=str, required=True,
                        help="Name of the organ to process")
    parser.add_argument("--output-file", type=str, default=None,
                        help="Optional output file to save the response")
    
    args = parser.parse_args()
    
    # Validate files exist
    if not os.path.exists(args.prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")
    
    if not os.path.exists(args.config_file):
        raise FileNotFoundError(f"Config file not found: {args.config_file}")
    
    # Load configuration
    print(f"Loading configuration from: {args.config_file}")
    config = load_config(args.config_file)
    
    # Extract findings for the specified organ
    # The config should contain either:
    # 1. A 'findings' key with organ-specific findings
    # 2. Direct organ keys with findings
    if 'findings' in config:
        findings = config['findings']
    else:
        # Assume the config directly contains organ findings
        findings = config
    
    # Ensure the organ exists in findings
    if args.organ not in findings:
        available_organs = list(findings.keys())
        raise ValueError(f"Organ '{args.organ}' not found in config. Available organs: {available_organs}")
    
    # Extract additional variables from config (excluding findings)
    additional_vars = {k: v for k, v in config.items() if k != 'findings'}
    
    # Process the clustering request
    response = process_clustering_request(
        model_name=args.model_name,
        prompt_file=args.prompt_file,
        organ=args.organ,
        findings=findings,
        **additional_vars
    )
    
    # Save output if requested
    if args.output_file and response:
        with open(args.output_file, 'w') as f:
            f.write(response)
        print(f"Response saved to: {args.output_file}")


if __name__ == "__main__":
    main()