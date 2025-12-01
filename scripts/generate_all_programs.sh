#!/bin/bash
export PYTHONPATH=".."
python tools/langchain_pdf_parser.py --pdf "samples/guidelines/Adrenal masses PIIS1546144017305513.pdf --output outputs/parsed_guidelines/adrenal/v4.py"
python tools/langchain_pdf_parser.py --pdf "samples/guidelines/Gallbladder and Biliary PIIS1546144013003074.pdf" --output outputs/parsed_guidelines/gallbladder/v4.py
python tools/langchain_pdf_parser.py --pdf "samples/guidelines/Liver lesions PIIS154614401730889X.pdf" --output outputs/parsed_guidelines/liver/v4.py

