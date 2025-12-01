#!/bin/bash

# Example usage scripts for FAISS encoding and searching

echo "FAISS Encoding and Search Pipeline"
echo "=================================="

# Step 1: Encode all data and create FAISS indices
echo "Step 1: Creating FAISS indices from metadata..."
echo "Usage: python encode_everything_by_faiss.py --metadata-path /path/to/metadata.csv"
echo ""

# Step 2: Search the indices
echo "Step 2: Searching FAISS indices..."
echo "Basic search:"
echo "  python search_faiss_indices.py --indices-dir faiss_indices"
echo ""
echo "Custom search with specific query indices:"
echo "  python search_faiss_indices.py --query-image-idx 5 --query-text-idx 10 --k 20"
echo ""

# Example with your metadata
echo "Example with your metadata file:"
echo "  python encode_everything_by_faiss.py --metadata-path metadata_20_02.csv"
echo "  python search_faiss_indices.py"
echo ""

echo "Output files will be created in 'faiss_indices/' directory:"
echo "  - image_embeddings.index: FAISS index for fast image similarity search"  
echo "  - text_embeddings.index: FAISS index for fast text similarity search"
echo "  - image_embeddings.npy: Raw image embeddings for manual processing"
echo "  - text_embeddings.npy: Raw text embeddings for manual processing" 
echo "  - similarities.npy: Precomputed cosine similarities between paired image-text"
echo "  - embeddings_metadata.csv: Metadata tracking batch and sample indices"
