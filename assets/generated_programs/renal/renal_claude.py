import os
import json
import argparse
import logging
from typing import List, Dict, Optional, Literal
import numpy as np
import pandas as pd
from scipy.ndimage import label
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.mass_size_calculator import MassSizeCalculator
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.logging import write_results_to_a_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants for VLM questions
IMAGING_FEATURES_QUESTIONS = [
    "Does the mass appear homogeneous with thin or imperceptible wall, without mural nodule, septa or calcification?",
    "Does the mass appear heterogeneous with thick or irregular wall, mural nodule, septa or calcification?",
    "Does the mass contain fat (region measuring less than -10 HU)?",
    "Is there any calcification present in the mass?"
]

class RenalMassDiagnosticPipeline:
    """Pipeline for analyzing renal masses in CT scans."""
    
    def __init__(self, output_dir: str, measurement_type: str, reuse_segmentation: bool, verbose: bool):
        """
        Initialize the diagnostic pipeline.
        
        Args:
            output_dir: Directory for storing outputs
            measurement_type: Type of measurement for mass size ('3d', '2d', 'bounding_circle')
            reuse_segmentation: Whether to reuse existing segmentations
            verbose: Whether to enable verbose logging
        """
        self.output_dir = output_dir
        self.measurement_type = measurement_type
        self.reuse_segmentation = reuse_segmentation
        self.verbose = verbose
        self.vlm_model = MerlinCTAbdomenVLM()
        self.results = []
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "segmentations"), exist_ok=True)
        
        if verbose:
            logger.setLevel(logging.DEBUG)

    def process_scan(self, nifti_path: str, age: Optional[int] = None) -> Dict:
        """
        Process a single CT scan for renal mass diagnosis.
        
        Args:
            nifti_path: Path to the NIfTI file
            age: Patient age if available
            
        Returns:
            Dict containing diagnostic results
        """
        logger.info(f"Processing scan: {nifti_path}")
        
        # Get mass segmentations
        segmentation_output = os.path.join(self.output_dir, "segmentations", os.path.basename(nifti_path))
        try:
            seg_results = get_mass_segmentations(
                nifti_file=nifti_path,
                output=segmentation_output,
                reuse_existing_segmentation=self.reuse_segmentation,
                organ="renal"
            )
        except Exception as e:
            logger.error(f"Segmentation failed for {nifti_path}: {str(e)}")
            return self._create_no_mass_result(nifti_path, age)

        # Extract individual masses and calculate sizes
        labeled_array, num_features = label(seg_results["fdata"])
        if num_features == 0 or (labeled_array.max() < 2.0):  # Check for minimum size
            return self._create_no_mass_result(nifti_path, age)

        # Get mass sizes
        mass_sizes = []
        for tumor_label in range(1, num_features + 1):
            mask = (labeled_array == tumor_label)
            size = MassSizeCalculator.calculate(
                mask=mask,
                voxel_spacing=seg_results["voxel_spacing"],
                method=self.measurement_type,
                unit="mm"
            )
            mass_sizes.append(size)

        largest_mass_size = max(mass_sizes)
        
        # Analyze imaging features using VLM
        imaging_features = self._analyze_imaging_features(nifti_path)
        
        # Determine the diagnostic path and recommendation
        decision_path, recommendation = self._determine_diagnostic_path(
            largest_mass_size,
            imaging_features
        )
        
        result = {
            "file_path": nifti_path,
            "final_recommendation": recommendation,
            "decision_path": decision_path,
            "imaging_feature_type": imaging_features["type"],
            "lesion_size": largest_mass_size,
            "age": age,
            "other_patient_information": {
                "number_of_masses": num_features,
                "all_mass_sizes_mm": mass_sizes,
                "imaging_features": imaging_features
            },
            "background_risk": imaging_features.get("high_risk", False)
        }
        
        self.results.append(result)
        return result

    def _analyze_imaging_features(self, nifti_path: str) -> Dict:
        """Analyze imaging features using VLM."""
        responses = self.vlm_model.image_text_matching(
            nifti_image_paths=[nifti_path],
            questions=IMAGING_FEATURES_QUESTIONS
        )
        
        features = {
            "homogeneous": responses[0].get("similarity", 0) > 0.5,
            "heterogeneous": responses[1].get("similarity", 0) > 0.5,
            "contains_fat": responses[2].get("similarity", 0) > 0.5,
            "has_calcification": responses[3].get("similarity", 0) > 0.5
        }
        
        # Determine feature type
        if features["contains_fat"]:
            feature_type = "fat_containing"
        elif features["homogeneous"]:
            feature_type = "homogeneous"
        else:
            feature_type = "heterogeneous"
            
        return {
            "type": feature_type,
            "high_risk": features["heterogeneous"] or features["has_calcification"],
            "details": features
        }

    def _determine_diagnostic_path(self, mass_size: float, imaging_features: Dict) -> tuple:
        """Determine the diagnostic path and recommendation based on mass characteristics."""
        if mass_size < 2.0:  # Convert from mm to cm for comparison
            return ("Findings: NO RENAL MASS DETECTED ON CT; Decision: No further follow-up required",
                   "No further follow-up required")
            
        feature_type = imaging_features["type"]
        
        if feature_type == "fat_containing":
            if imaging_features["details"]["has_calcification"]:
                return (
                    "Non-contrast CT; Incidental renal mass containing fat; Contains calcification; Suspected Renal Cell Carcinoma",
                    "CT or MR WO&W IV contrast"
                )
            else:
                if mass_size >= 40:  # 4cm in mm
                    return (
                        "Non-contrast CT; Incidental renal mass containing fat; No calcification; AML ≥ 4 cm",
                        "Refer for management"
                    )
                else:
                    return (
                        "Non-contrast CT; Incidental renal mass containing fat; No calcification; AML < 4 cm",
                        "No further W/U"
                    )
        
        elif feature_type == "homogeneous":
            if mass_size < 10:  # TSTC threshold
                return (
                    "Non-contrast CT; Incidental renal mass; TSTC, homogeneous; Likely benign cyst",
                    "No further W/U"
                )
            else:
                return (
                    "Non-contrast CT; Incidental renal mass; Homogeneous; 21-69 HU; Indeterminate",
                    "CT with and without IV contrast"
                )
        
        else:  # heterogeneous
            return (
                "Non-contrast CT; Incidental renal mass; Heterogeneous; Indeterminate",
                "CT with and without IV contrast"
            )

    def _create_no_mass_result(self, nifti_path: str, age: Optional[int]) -> Dict:
        """Create a result dictionary for cases with no mass detected."""
        return {
            "file_path": nifti_path,
            "final_recommendation": "No further follow-up required",
            "decision_path": "Findings: NO RENAL MASS DETECTED ON CT; Decision: No further follow-up required",
            "imaging_feature_type": None,
            "lesion_size": 0.0,
            "age": age,
            "other_patient_information": {"number_of_masses": 0},
            "background_risk": False
        }

    def save_results(self):
        """Save all results to JSON file."""
        output_file = os.path.join(self.output_dir, "all_predictions.json")
        df = pd.DataFrame(self.results)
        df.to_json(output_file, orient="records", indent=4)
        logger.info(f"Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Renal Mass Diagnostic Pipeline")
    parser.add_argument("-i", "--input", required=True, help="Input file containing list of NIfTI files")
    parser.add_argument("-o", "--output", required=True, help="Output directory")
    parser.add_argument("-a", "--age-file", help="JSON file containing patient ages")
    parser.add_argument("-r", "--reuse-existing-segmentation", action="store_true", 
                        help="Reuse existing segmentations")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("-m", "--measure-type", choices=["3d", "2d", "bounding_circle"],
                        default="3d", help="Measurement type for mass size")
    
    args = parser.parse_args()
    
    # Load age data if provided
    age_data = {}
    if args.age_file:
        try:
            with open(args.age_file, 'r') as f:
                age_data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load age file: {str(e)}")
    
    # Initialize pipeline
    pipeline = RenalMassDiagnosticPipeline(
        output_dir=args.output,
        measurement_type=args.measure_type,
        reuse_segmentation=args.reuse_existing_segmentation,
        verbose=args.verbose
    )
    
    # Process each scan
    with open(args.input, 'r') as f:
        nifti_files = f.readlines()
    
    for nifti_path in nifti_files:
        nifti_path = nifti_path.strip()
        age = age_data.get(nifti_path)
        pipeline.process_scan(nifti_path, age)
    
    # Save results
    pipeline.save_results()

if __name__ == "__main__":
    main()