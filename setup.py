#!/usr/bin/env python
"""Setup script for InformCT."""

from setuptools import setup, find_packages
import os

# Read the README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="informct",
    version="0.1.1",
    author="InformCT Contributors",
    author_email="",
    description="Integrating LLMs and VLMs for Incidental Findings Management in Abdomen CT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/idan-tankel/InformCT",
    project_urls={
        "Bug Tracker": "https://github.com/idan-tankel/InformCT/issues",
        "Documentation": "https://idan-tankel.github.io/InformCT/",
        "Source Code": "https://github.com/idan-tankel/InformCT",
    },
    packages=find_packages(exclude=["tests", "tests.*", "docs", "experiments", "outputs"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Healthcare Industry",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "pytest-cov>=4.1.0",
            "flake8>=6.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
        "docs": [
            "sphinx>=6.0.0",
            "sphinx-rtd-theme>=1.2.0",
            "myst-parser>=1.0.0",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
