#!/usr/bin/env python3

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label

# Local imports from core.integrations
from core.integrations.mass_segmentation import get_mass_segmentations
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.mass_size_calculator import MassSizeCalculator
from core.utils.logging import write_results_to_a_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ct_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants for VLM queries
IMAGING_FEATURES = {
    "benign": [
        "FINDINGS: sharp margin homogeneous low attenuation (less than 20 Hounsfield units [HU]) " 
        "on noncontrast and/or portal venous–phase imaging, characteristic features of hemangiomas, "
        "focal nodular hyperplasia (FNH), focal fatty sparing or deposition, perfusional change"
    ],
    "suspicious": [
        "FINDINGS: ill-defined margins, heterogeneous density, mural thickening or nodularity, "
        "thick septa, intermediate to high attenuation on portal venous–phase imaging "
        "(>20 HU, in the absence of pseudoenhancement), If pre- and postcontrast CT is available, "
        "enhancement >20 HU is a suspicious feature."
    ],
    "flash_filling": [
        "Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase "
        "(including late arterial/early portal venous–phase) postcontrast imaging."
    ]
}

DECISION_PATHS = [
    'Incidental, Asymptomatic, Solid Nodule; Limited life expectancy, comorbidities or age <35 years; '
    'Management depends on clinical scenario;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; Low Risk (<5%); '
    '<6 mm; No further workup;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; Low Risk (<5%); '
    '6–8 mm; CT at 6-12 months; then consider at 18-24 months;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; Low Risk (<5%); '
    '>8 mm; CT at 3 months or PET/CT and/or tissue sampling;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); '
    '<6 mm; No follow-up or CT at 12 months;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); '
    '6–8 mm; CT at 6-12 months; then at 18-24 months;',
    'Incidental, Asymptomatic, Solid Nodule; General population, Age ≥35 years; High Risk (≥5%); '
    '>8 mm; CT at 3 months or PET/CT and/or tissue sampling;',
    'Findings: NO LUNG FINDINGS MASS DETECTED ON CT; Decision: No further follow-up required.'
]

class CTDiagnosticPipeline:
    """Pipeline for analyzing CT scans according to clinical guidelines."""
    
    def __init__(
        self,
        output_dir: str,
        reuse_segmentation: bool = False,
        verbose: bool = False,
        measure_type: str = "3d",
        age_file: Optional[str] = None
    ):
        """
        Initialize the diagnostic pipeline.
        
        Args:
            output_dir: Directory for storing outputs
            reuse_segmentation: Whether to reuse existing segmentations
            verbose: Enable verbose logging
            measure_type: Type of measurement for mass size
            age_file: Optional path to JSON file with patient ages
        """
        self.output_dir = output_dir
        self.reuse_segmentation = reuse_segmentation
        self.verbose = verbose
        self.measure_type = measure_type
        self.vlm_model = MerlinCTAbdomenVLM()
        self.ages = self._load_age_file(age_file) if age_file else {}
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "segmentations"), exist_ok=True)
        
        if verbose:
            logger.setLevel(logging.DEBUG)

    def _load_age_file(self, age_file: str) -> Dict[str, int]:
        """Load patient ages from JSON file."""
        try:
            with open(age_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading age file: {e}")
            return {}

    def get_patient_age(self, file_path: str) -> Optional[int]:
        """Get patient age from age file or return None."""
        return self.ages.get(file_path)

    def analyze_imaging_features(self, nii_file: str) -> Tuple[str, float]:
        """
        Analyze imaging features using VLM model.
        
        Returns:
            Tuple of (feature_type, max_similarity_score)
        """
        features_list = []
        for feature_type in IMAGING_FEATURES:
            features_list.extend(IMAGING_FEATURES[feature_type])
        
        similarities = self.vlm_model.image_text_matching(
            nifti_image_paths=[nii_file],
            questions=features_list
        )
        
        similarity_scores = [x.get("similarity", 0) for x in similarities]
        max_index = np.argmax(similarity_scores)
        
        # Map index back to feature type
        feature_types = list(IMAGING_FEATURES.keys())
        feature_type = feature_types[max_index // len(feature_types[0])]
        
        return feature_type, similarity_scores[max_index]

    def process_scan(self, nii_file: str) -> Dict:
        """
        Process a single CT scan and generate diagnostic recommendations.
        
        Args:
            nii_file: Path to NIfTI file
            
        Returns:
            Dictionary containing analysis results and recommendations
        """
        logger.info(f"Processing scan: {nii_file}")
        
        # Get segmentation results
        seg_output_dir = os.path.join(self.output_dir, "segmentations")
        try:
            segmentation_results = get_mass_segmentations(
                nifti_file=nii_file,
                output=seg_output_dir,
                reuse_existing_segmentation=self.reuse_segmentation,
                organ="lung"
            )
        except Exception as e:
            logger.error(f"Segmentation failed for {nii_file}: {e}")
            return self._create_no_mass_output(nii_file)

        # Calculate mass sizes
        mass_sizes = []
        if segmentation_results.get("fdata") is not None:
            labeled_array, num_features = label(segmentation_results["fdata"])
            
            if num_features > 0:
                for tumor_label in range(1, num_features + 1):
                    mask = labeled_array == tumor_label
                    size = MassSizeCalculator.calculate(
                        mask=mask,
                        voxel_spacing=segmentation_results["voxel_spacing"],
                        method=self.measure_type,
                        unit="mm"
                    )
                    mass_sizes.append(size)

        if not mass_sizes or max(mass_sizes) < 2:  # Less than 2mm threshold
            return self._create_no_mass_output(nii_file)

        # Analyze imaging features
        feature_type, feature_similarity = self.analyze_imaging_features(nii_file)
        
        # Get patient age
        age = self.get_patient_age(nii_file)
        
        # Determine risk level based on imaging features
        is_high_risk = feature_type == "suspicious"
        
        # Get largest mass size
        largest_mass = max(mass_sizes)
        
        # Determine decision path
        decision_path = self._determine_decision_path(
            age=age,
            mass_size=largest_mass,
            is_high_risk=is_high_risk
        )
        
        return {
            "file_path": nii_file,
            "final_recommendation": decision_path,
            "decision_path": decision_path,
            "imaging_feature_type": feature_type,
            "lesion_size": largest_mass,
            "age": age,
            "other_patient_information": {
                "feature_similarity_score": feature_similarity,
                "number_of_masses": len(mass_sizes),
                "all_mass_sizes": mass_sizes,
                "measurement_type": self.measure_type
            },
            "imaging_features_similarities": feature_similarity,
            "background_risk": is_high_risk
        }

    def _create_no_mass_output(self, nii_file: str) -> Dict:
        """Create output dictionary for cases with no mass detected."""
        return {
            "file_path": nii_file,
            "final_recommendation": DECISION_PATHS[-1],
            "decision_path": DECISION_PATHS[-1],
            "imaging_feature_type": None,
            "lesion_size": None,
            "age": self.get_patient_age(nii_file),
            "other_patient_information": {
                "reason": "No mass detected or mass size < 2mm",
                "measurement_type": self.measure_type
            },
            "imaging_features_similarities": None,
            "background_risk": False
        }

    def _determine_decision_path(
        self,
        age: Optional[int],
        mass_size: float,
        is_high_risk: bool
    ) -> str:
        """
        Determine the appropriate decision path based on patient factors.
        
        Args:
            age: Patient age or None if unknown
            mass_size: Size of largest mass in mm
            is_high_risk: Whether patient is high risk
            
        Returns:
            Appropriate decision path string
        """
        # Handle age < 35 or unknown
        if age is not None and age < 35:
            return DECISION_PATHS[0]  # Limited life expectancy path
        
        # Determine size category
        if mass_size < 6:
            size_category = "<6 mm"
        elif mass_size <= 8:
            size_category = "6–8 mm"
        else:
            size_category = ">8 mm"
        
        # Find matching decision path
        for path in DECISION_PATHS:
            if (
                ("High Risk" in path if is_high_risk else "Low Risk" in path)
                and size_category in path
            ):
                return path
                
        # Fallback to no mass detected path
        return DECISION_PATHS[-1]

def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description="CT Diagnostic Pipeline Validator")
    parser.add_argument("-i", "--input", required=True,
                        help="Input file containing list of NIfTI files")
    parser.add_argument("-o", "--output", required=True,
                        help="Output directory for results")
    parser.add_argument("-a", "--age-file",
                        help="JSON file containing patient ages")
    parser.add_argument("-r", "--reuse-existing-segmentation",
                        action="store_true",
                        help="Reuse existing segmentation files")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable verbose logging")
    parser.add_argument("-m", "--measure-type",
                        choices=["3d", "2d", "bounding_circle"],
                        default="3d",
                        help="Method for measuring mass size")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = CTDiagnosticPipeline(
        output_dir=args.output,
        reuse_segmentation=args.reuse_existing_segmentation,
        verbose=args.verbose,
        measure_type=args.measure_type,
        age_file=args.age_file
    )
    
    # Read input file list
    try:
        with open(args.input, 'r') as f:
            nii_files = [line.strip() for line in f if line.strip()]
    except Exception as e:
        logger.error(f"Error reading input file: {e}")
        return
    
    # Process all scans
    results = []
    for nii_file in nii_files:
        # try:
            result = pipeline.process_scan(nii_file)
            results.append(result)
        # except Exception as e:
        #     logger.error(f"Error processing {nii_file}: {e}")
        #     continue
    
    # Save results
    output_file = os.path.join(args.output, "all_predictions.json")
    df = pd.DataFrame(results)
    df.to_json(output_file, orient="records", indent=4)
    
    # Write detailed results
    write_results_to_a_file(results=results,
                           file_path=os.path.join(args.output, "detailed_results.json"))
    
    logger.info(f"Processing complete. Results saved to {output_file}")

if __name__ == "__main__":
    main()