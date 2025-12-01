import os
import faiss
import numpy as np
import pandas as pd
import argparse
import glob
from typing import Optional, Tuple, Dict, Any
import warnings
import merlin
import torch
import json

class ReportSimilaritySearcher:
    def __init__(self, faiss_indices_dir: str, external_metadata_path: str = None, use_gpu: bool = True):
        """
        Initialize the report similarity searcher.
        
        Args:
            faiss_indices_dir: Directory containing FAISS indices and metadata
            external_metadata_path: Path to external metadata CSV with findings columns
            use_gpu: Whether to use GPU for FAISS search
        """
        self.faiss_indices_dir = faiss_indices_dir
        self.external_metadata_path = external_metadata_path
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.image_index = None
        self.text_index = None
        self.metadata_df = None
        self.external_metadata_df = None
        self.merged_metadata_df = None
        self.example_id_to_idx = {}
        self.image_embeddings = None
        self.text_embeddings = None
        self.similarities = None
        
        self._load_indices_and_metadata()
    
    def _load_indices_and_metadata(self):
        """Load FAISS indices, embeddings, and metadata."""
        print(f"Loading indices from {self.faiss_indices_dir}...")
        
        # Load FAISS indices
        image_index_path = os.path.join(self.faiss_indices_dir, "image_embeddings.index")
        text_index_path = os.path.join(self.faiss_indices_dir, "text_embeddings.index")
        
        if not os.path.exists(image_index_path) or not os.path.exists(text_index_path):
            raise FileNotFoundError(f"FAISS indices not found in {self.faiss_indices_dir}")
        
        # Load indices from disk
        cpu_image_index = faiss.read_index(image_index_path)
        cpu_text_index = faiss.read_index(text_index_path)
        
        # Move to GPU if requested and available
        if self.use_gpu:
            print("Moving FAISS indices to GPU (cuda device)...")
            try:
                # Create GPU resource - this will use the current CUDA device
                res = faiss.StandardGpuResources()
                
                # Convert to GPU index using default device (current CUDA device)
                self.image_index = faiss.index_cpu_to_gpu(res, 0, cpu_image_index)
                self.text_index = faiss.index_cpu_to_gpu(res, 0, cpu_text_index)
                
                print(f"Successfully moved indices to CUDA device: {torch.cuda.current_device()}")
            except Exception as e:
                print(f"Failed to move indices to GPU: {e}")
                print("Falling back to CPU...")
                self.image_index = cpu_image_index
                self.text_index = cpu_text_index
                self.use_gpu = False
        else:
            print("Using CPU for FAISS search")
            self.image_index = cpu_image_index
            self.text_index = cpu_text_index
        
        # Load embeddings
        print("Loading embeddings...")
        self.image_embeddings = np.load(os.path.join(self.faiss_indices_dir, "image_embeddings.npy"))
        self.text_embeddings = np.load(os.path.join(self.faiss_indices_dir, "text_embeddings.npy"))
        self.similarities = np.load(os.path.join(self.faiss_indices_dir, "similarities.npy"))
        
        # Load metadata
        metadata_path = os.path.join(self.faiss_indices_dir, "embeddings_metadata.csv")
        if os.path.exists(metadata_path):
            self.metadata_df = pd.read_csv(metadata_path)
        else:
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load external metadata if provided
        if self.external_metadata_path and os.path.exists(self.external_metadata_path):
            print(f"Loading external metadata from {self.external_metadata_path}...")
            self.external_metadata_df = pd.read_csv(self.external_metadata_path)
            
            # Create example_id for external metadata if not exists
            if 'example_id' not in self.external_metadata_df.columns:
                if 'nii_file' in self.external_metadata_df.columns:
                    self.external_metadata_df["example_id"] = self.external_metadata_df["nii_file"].astype("str").apply(
                        lambda x: os.sep.join(x.split(os.sep)[-3:-1])
                    )
                else:
                    raise ValueError("External metadata must have either 'example_id' or 'nii_file' column")
            
            # Check for duplicate example_ids in external metadata
            external_duplicates = self.external_metadata_df['example_id'].duplicated().sum()
            if external_duplicates > 0:
                print(f"Warning: Found {external_duplicates} duplicate example_ids in external metadata. Keeping first occurrence.")
                self.external_metadata_df = self.external_metadata_df.drop_duplicates(subset=['example_id'], keep='first')
            
            self.external_metadata_df.rename(columns=lambda x: x.lower(), inplace=True)
            self.external_metadata_df.rename(columns={"nii_file":"scan_path"},inplace=True)
            # Check for duplicate example_ids in internal metadata
            internal_duplicates = self.metadata_df['example_id'].duplicated().sum()
            if internal_duplicates > 0:
                print(f"Warning: Found {internal_duplicates} duplicate example_ids in internal metadata. Keeping first occurrence.")
                self.metadata_df = self.metadata_df.drop_duplicates(subset=['example_id'], keep='first')
            
            shared_columns = list(set(self.metadata_df.columns.to_list()).intersection(self.external_metadata_df.columns.to_list()))
            # Merge metadata on example_id
            print("Merging internal and external metadata on example_id...")
            self.merged_metadata_df = pd.merge(
                self.metadata_df, 
                self.external_metadata_df, 
                # on='example_id',
                on=shared_columns,
                how='inner'
            )
            
            print(f"Internal metadata: {len(self.metadata_df)} rows")
            print(f"External metadata: {len(self.external_metadata_df)} rows")
            print(f"Merged metadata: {len(self.merged_metadata_df)} rows")
            
            # Get findings columns (columns ending with '_findings')
            self.findings_columns = [col for col in self.merged_metadata_df.columns if col.endswith('_findings')]
            print(f"Found findings columns: {self.findings_columns}")
            
        else:
            print("No external metadata provided or file not found. Using only internal metadata.")
            self.merged_metadata_df = self.metadata_df
            self.findings_columns = []
        
        # Load example_id mapping
        mapping_path = os.path.join(self.faiss_indices_dir, "example_id_mapping.txt")
        if os.path.exists(mapping_path):
            with open(mapping_path, 'r') as f:
                for line in f:
                    example_id, idx = line.strip().split(',')
                    self.example_id_to_idx[example_id] = int(idx)
        
        device_info = f"GPU (cuda:{torch.cuda.current_device()})" if self.use_gpu else "CPU"
        print(f"Loaded {self.image_index.ntotal} image embeddings and {self.text_index.ntotal} text embeddings on {device_info}")
    
    def find_index_by_scan_path(self, scan_path: str) -> Optional[int]:
        """
        Find the index of a scan by its file path.
        
        Args:
            scan_path: Path to the scan file
            
        Returns:
            Index if found, None otherwise
        """
        # Try exact match first
        matching_rows = self.metadata_df[self.metadata_df['scan_path'] == scan_path]
        
        if not matching_rows.empty:
            return matching_rows.index[0]
        
        # Try basename match
        scan_basename = os.path.basename(scan_path)
        matching_rows = self.metadata_df[
            self.metadata_df['scan_path'].apply(lambda x: os.path.basename(x) == scan_basename)
        ]
        
        if not matching_rows.empty:
            return matching_rows.index[0]
        
        return None
    
    def find_index_by_example_id(self, example_id: str) -> Optional[int]:
        """
        Find the index of a scan by its example ID.
        
        Args:
            example_id: The example ID to search for
            
        Returns:
            Index if found, None otherwise
        """
        return self.example_id_to_idx.get(example_id, None)
    
    def get_findings_info(self, example_id: str) -> Dict[str, Any]:
        """
        Get findings information for a given example_id.
        
        Args:
            example_id: The example ID to get findings for
            
        Returns:
            Dictionary with findings information
        """
        findings_info = {}
        
        if self.findings_columns and not self.merged_metadata_df.empty:
            matching_row = self.merged_metadata_df[self.merged_metadata_df['example_id'] == example_id]
            if not matching_row.empty:
                for col in self.findings_columns:
                    findings_info[col] = matching_row.iloc[0][col]
        
        return findings_info
    
    def search_most_similar_report(self, query_idx: int, k: int = 5) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Search for the most similar reports to a given scan.
        
        Args:
            query_idx: Index of the query scan
            k: Number of similar reports to retrieve
            
        Returns:
            Tuple of (distances, indices, query_info)
        """
        # Get the image embedding for the query
        query_embedding = self.image_embeddings[query_idx:query_idx+1].astype('float32')
        
        # Ensure embedding is contiguous for GPU operations
        query_embedding = np.ascontiguousarray(query_embedding)
        
        # Search in text index for most similar reports
        print(f"Searching for {k} most similar reports on {'GPU' if self.use_gpu else 'CPU'}...")
        distances, indices = self.text_index.search(query_embedding, k)
        
        # Get query information
        
        query_info = {
            'index': query_idx,
            'scan_path': self.metadata_df.iloc[query_idx]['image_path'],
            'original_text': self.metadata_df.iloc[query_idx]['text'],
            'example_id': self.metadata_df.iloc[query_idx]['example_id'],
            'original_similarity': self.similarities[query_idx],
            'findings': self.get_findings_info(self.metadata_df.iloc[query_idx]['example_id'])
        }
        
        return distances[0], indices[0], query_info
    
    def search_similar_images(self, query_idx: int, k: int = 5) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Search for the most similar images to a given scan.
        
        Args:
            query_idx: Index of the query scan
            k: Number of similar images to retrieve
            
        Returns:
            Tuple of (distances, indices, query_info)
        """
        # Get the image embedding for the query
        query_embedding = self.image_embeddings[query_idx:query_idx+1].astype('float32')
        
        # Ensure embedding is contiguous for GPU operations
        query_embedding = np.ascontiguousarray(query_embedding)
        
        # Search in image index for most similar images
        print(f"Searching for {k} most similar images on {'GPU' if self.use_gpu else 'CPU'}...")
        distances, indices = self.image_index.search(query_embedding, k)
        
        # Get query information
        query_info = {
            'index': query_idx,
            'scan_path': self.metadata_df.iloc[query_idx]['scan_path'],
            'original_text': self.metadata_df.iloc[query_idx]['text'],
            'example_id': self.metadata_df.iloc[query_idx]['example_id'],
            'original_similarity': self.similarities[query_idx],
            'findings': self.get_findings_info(self.metadata_df.iloc[query_idx]['example_id'])
        }
        
        return distances[0], indices[0], query_info
    
    def print_findings(self, findings: Dict[str, Any], indent: str = ""):
        """
        Print findings information in a formatted way.
        
        Args:
            findings: Dictionary with findings information
            indent: Indentation string for formatting
        """
        if not findings:
            print(f"{indent}No findings information available")
            return
        
        print(f"{indent}Findings:")
        for finding_type, value in findings.items():
            # Clean up the column name for display
            display_name = finding_type.replace('_findings', '').replace('_', ' ').title()
            print(f"{indent}  {display_name}: {value}")
    
    def create_findings_table(self, query_info: Dict[str, Any], distances: np.ndarray, 
                             indices: np.ndarray) -> pd.DataFrame:
        """
        Create a structured DataFrame with findings information for query and results.
        
        Args:
            query_info: Information about the query
            distances: Similarity scores
            indices: Indices of similar items
            
        Returns:
            DataFrame with findings information
        """
        findings_data = []
        
        # Add query row
        query_findings = query_info['findings'].copy()
        query_findings.update({
            'example_id': query_info['example_id'],
            'similarity_score': query_info['original_similarity'],
            'result_type': 'Query',
            'rank': 0
        })
        findings_data.append(query_findings)
        
        # Add result rows
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            similar_item = self.metadata_df.iloc[idx]
            similar_findings = self.get_findings_info(similar_item['example_id']).copy()
            similar_findings.update({
                'example_id': similar_item['example_id'],
                'similarity_score': dist,
                'result_type': f'Result #{i+1}',
                'rank': i+1
            })
            findings_data.append(similar_findings)
        
        # Create DataFrame
        findings_df = pd.DataFrame(findings_data)
        
        # Reorder columns to put metadata first
        metadata_cols = ['rank', 'result_type', 'example_id', 'similarity_score']
        findings_cols = [col for col in findings_df.columns if col not in metadata_cols]
        findings_df = findings_df[metadata_cols + findings_cols]
        
        return findings_df
    
    def print_findings_table(self, findings_df: pd.DataFrame, indent: str = ""):
        """
        Print findings DataFrame as a formatted JSON table.
        
        Args:
            findings_df: DataFrame with findings information
            indent: Indentation string for formatting
        """
        if findings_df.empty or len([col for col in findings_df.columns if col.endswith('_findings')]) == 0:
            print(f"{indent}No findings information available")
            return
        
        print(f"{indent}Findings Comparison Table:")
        print(f"{indent}{'-' * 40}")
        
        # Convert to JSON with columns orientation for better readability
        findings_json = findings_df.to_json(orient='columns', indent=2)
        findings_dict = json.loads(findings_json)
        
        # Pretty print the JSON with custom formatting
        formatted_json = json.dumps(findings_dict, indent=2, ensure_ascii=False)
        
        # Add indentation to each line
        indented_json = '\n'.join([indent + line for line in formatted_json.split('\n')])
        print(indented_json)
        
        # Also provide a summary table view
        print(f"\n{indent}Findings Summary Table:")
        print(f"{indent}{'-' * 40}")
        
        # Create a simplified view focusing on findings columns
        findings_only_cols = ['rank', 'result_type', 'example_id'] + [col for col in findings_df.columns if col.endswith('_findings')]
        summary_df = findings_df[findings_only_cols].fillna('N/A')
        
        # Print as a formatted table
        summary_table = summary_df.to_string(index=False, max_colwidth=20)
        indented_table = '\n'.join([indent + line for line in summary_table.split('\n')])
        print(indented_table)
    
    def print_search_results(self, distances: np.ndarray, indices: np.ndarray, 
                           query_info: Dict[str, Any], show_top_n: int = 3, search_type: str = "reports"):
        """
        Print formatted search results with findings table.
        
        Args:
            distances: Similarity scores
            indices: Indices of similar items
            query_info: Information about the query
            show_top_n: Number of top results to display in detail
            search_type: Type of search ("reports" or "images")
        """
        search_title = "REPORT" if search_type == "reports" else "IMAGE"
        print("=" * 80)
        print(f"{search_title} SIMILARITY SEARCH RESULTS")
        print("=" * 80)
        
        print(f"\nQuery Information:")
        print(f"- Example ID: {query_info['example_id']}")
        print(f"- Original Image-Text Similarity: {query_info['original_similarity']:.4f}")
        
        print(f"\nOriginal Report:")
        print("-" * 50)
        print(f"{query_info['original_text']}")
        print("-" * 50)
        
        # Create and print findings table
        if self.findings_columns:
            print(f"\n📊 FINDINGS COMPARISON")
            print("=" * 50)
            findings_df = self.create_findings_table(query_info, distances, indices)
            self.print_findings_table(findings_df)
        
        print(f"\n📋 DETAILED RESULTS")
        print("=" * 50)
        print(f"Top {show_top_n} Most Similar {search_title.title()}s:")
        
        for i in range(min(show_top_n, len(distances))):
            idx = indices[i]
            similarity = distances[i]
            similar_item = self.metadata_df.iloc[idx]
            
            print(f"\n{i+1}. Similarity Score: {similarity:.4f}")
            print(f"   Example ID: {similar_item['example_id']}")
            print(f"   Report:")
            print(f"   {similar_item['text']}")
            
            if i < len(distances) - 1:
                print("-" * 50)
        
        print("=" * 80)
        
        # Summary of all results
        print(f"\n📝 SUMMARY")
        print("-" * 20)
        print(f"All {len(distances)} results with similarity scores:")
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            similar_item = self.metadata_df.iloc[idx]
            example_id = similar_item['example_id']
            print(f"  {i+1}. Example ID: {example_id}, Similarity: {dist:.4f}")

def main():
    parser = argparse.ArgumentParser(description='Search for most similar reports/images to a given scan')
    parser.add_argument('--faiss-dir', type=str, required=True,
                        help='Directory containing FAISS indices and metadata')
    parser.add_argument('--external-metadata', type=str,
                        help='Path to external metadata CSV with findings columns')
    parser.add_argument('--scan-path', type=str,
                        help='Path to the scan file')
    parser.add_argument('--example-id', type=str,
                        help='Example ID of the scan')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of similar items to retrieve (default: 5)')
    parser.add_argument('--show-top-n', type=int, default=3,
                        help='Number of top results to display in detail (default: 3)')
    parser.add_argument('--search-type', type=str, choices=['reports', 'images', 'both'], default='reports',
                        help='Type of search to perform (default: reports)')
    parser.add_argument('--use-gpu', action='store_true', default=True,
                        help='Use GPU for FAISS search (default: True)')
    parser.add_argument('--cpu-only', action='store_true',
                        help='Force CPU-only search')
    
    args = parser.parse_args()
    
    # Handle CPU-only flag
    if args.cpu_only:
        args.use_gpu = False
    
    # Validate arguments
    if not args.scan_path and not args.example_id:
        parser.error("Either --scan-path or --example-id must be provided")
    
    if args.scan_path and args.example_id:
        parser.error("Please provide either --scan-path or --example-id, not both")
    
    # Find FAISS indices directory if it's a pattern
    if not os.path.exists(args.faiss_dir):
        # Try to find directories matching the pattern
        matching_dirs = glob.glob(args.faiss_dir)
        if matching_dirs:
            args.faiss_dir = matching_dirs[0]
            print(f"Using FAISS directory: {args.faiss_dir}")
        else:
            print(f"Error: FAISS directory not found: {args.faiss_dir}")
            return
    
    try:
        # Initialize searcher
        searcher = ReportSimilaritySearcher(args.faiss_dir, args.external_metadata, args.use_gpu)
        
        # Find query index
        query_idx = None
        if args.scan_path:
            query_idx = searcher.find_index_by_scan_path(args.scan_path)
            if query_idx is None:
                print(f"Error: Scan not found: {args.scan_path}")
                print("Available scan paths (first 10):")
                for i, path in enumerate(searcher.metadata_df['scan_path'].head(10)):
                    print(f"  {path}")
                return
        elif args.example_id:
            query_idx = searcher.find_index_by_example_id(args.example_id)
            if query_idx is None:
                print(f"Error: Example ID not found: {args.example_id}")
                print("Available example IDs (first 10):")
                for example_id in list(searcher.example_id_to_idx.keys())[:10]:
                    print(f"  {example_id}")
                return
        
        # Perform search based on type
        if args.search_type in ['reports', 'both']:
            print("\n" + "="*60)
            print("SEARCHING FOR SIMILAR REPORTS")
            print("="*60)
            distances, indices, query_info = searcher.search_most_similar_report(query_idx, args.k)
            searcher.print_search_results(distances, indices, query_info, args.show_top_n, "reports")
        
        if args.search_type in ['images', 'both']:
            print("\n" + "="*60)
            print("SEARCHING FOR SIMILAR IMAGES")
            print("="*60)
            distances, indices, query_info = searcher.search_similar_images(query_idx, args.k)
            searcher.print_search_results(distances, indices, query_info, args.show_top_n, "images")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()