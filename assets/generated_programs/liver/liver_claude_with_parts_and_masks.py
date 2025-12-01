#!/usr/bin/env python3

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label, gaussian_filter

# Local imports from core.integrations
from core.integrations.mass_segmentation import get_mass_segmentations
from core.utils.hu_calibration import calculate_hu_of_a_tumor
from core.integrations.visual_question_answering.CTAbdomenVLM import MerlinCTAbdomenVLM
from core.utils.mass_size_calculator import MassSizeCalculator
from core.utils.logging import write_results_to_a_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants for VLM prompts
BENIGN_IMAGING_FEATURES = [
    "sharp margin", 
    "characteristic features of hemangiomas",
    "hemanignoma",
    "focal nodular hyperplasia",
    "FNH",
    "focal fatty sparing or deposition",
    "perfusional change",
    ]
SUSPICIOUS_IMAGING_FEATURES = [
    "ill-defined margins",
    "heterogeneous density",
    "mural thickening or nodularity", 
    "thick septa"
]
FLASH_FILLING_IMAGING_FEATURES = [
    "Uniform hyperenhancement relative to hepatic parenchyma on arterial-phase (including late arterial/early portal venous–phase) postcontrast imaging."
]

class LiverMassDiagnosticPipeline:
    """Pipeline for analyzing liver masses in CT scans according to clinical guidelines."""
    
    def __init__(
        self,
        output_dir: str,
        age_file: Optional[str] = None,
        measure_type: str = "3d",
        reuse_segmentation: bool = False,
        verbose: bool = False,
        background_file: Optional[str] = None
    ):
        """
        Initialize the diagnostic pipeline.
        
        Args:
            output_dir: Directory to store outputs
            age_file: Optional JSON file with patient ages
            measure_type: Type of mass measurement ('3d', '2d', or 'bounding_circle')
            reuse_segmentation: Whether to reuse existing segmentations
            verbose: Enable verbose logging
        """
        self.output_dir = output_dir
        self.measure_type = measure_type
        self.reuse_segmentation = reuse_segmentation
        self.verbose = verbose
        self.vlm_model = MerlinCTAbdomenVLM()
        self.ages = self._load_age_data(age_file) if age_file else {}
        self.background_file = self._load_age_data(background_file) if background_file else {}
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "segmentations"), exist_ok=True)
        
        if verbose:
            logger.setLevel(logging.DEBUG)

    def _load_age_data(self, age_file: str) -> Dict[str, int]:
        """Load patient age data from JSON file."""
        try:
            with open(age_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading age file: {e}")
            return {}

    def split_masks(self, mass_segmentation: np.ndarray) -> List[np.ndarray]:
        """Split a mass segmentation into individual mass masks."""
        labeled_array, num_features = label(mass_segmentation)
        logger.debug(f"Number of masses detected: {num_features}")
        return [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]

    def blur_mask(self, mask: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Blur a binary mask using Gaussian filter.
        
        Args:
            mask: Binary mask array
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Blurred mask with values between 0 and 1
        """
        # Convert mask to float and apply Gaussian blur
        mask_float = mask.astype(np.float32)
        blurred_mask = gaussian_filter(mask_float, sigma=sigma)
        return blurred_mask

    def create_masked_image(self, nii_file: str, mask: np.ndarray, output_path: str) -> str:
        """Multiply original NIfTI image with blurred mask and save result.
        
        Args:
            nii_file: Path to original NIfTI file
            mask: Blurred mask array
            output_path: Path to save the masked image
            
        Returns:
            Path to the saved masked image
        """
        # Load original NIfTI image
        nii_img = nib.load(nii_file)
        original_data = nii_img.get_fdata()
        
        # Multiply original image with blurred mask
        masked_data = original_data * mask
        
        # Create new NIfTI image with same header
        masked_nii = nib.Nifti1Image(masked_data, nii_img.affine, nii_img.header)
        
        # Save the masked image
        nib.save(masked_nii, output_path)
        logger.info(f"Saved masked image to: {output_path}")
        
        return output_path

    def determine_imaging_features(self, nii_files: List[str], hu_measure: float) -> Tuple[str, float]:
        """
        Determine imaging features type using HU measurements and VLM.
        
        Args:
            nii_files: List of NIfTI file paths (can be original or masked images)
            hu_measure: The HU measurement of the tumor

        Returns:
            Tuple of (feature_type, confidence_score)
        """
        
        # First, check HU-based criteria from the pipeline definitions
        # Benign: ≤20 HU on noncontrast or portal venous–phase imaging
        # Suspicious: >20 HU on portal venous–phase imaging (in the absence of pseudoenhancement)
        
        hu_based_classification = None
        hu_confidence = 1.0  # High confidence for HU-based classification
        
        if hu_measure <= 20:
            hu_based_classification = "benign"
            logger.info(f"HU-based classification: BENIGN (HU = {hu_measure} ≤ 20)")
        elif hu_measure > 20:
            hu_based_classification = "suspicious"
            logger.info(f"HU-based classification: SUSPICIOUS (HU = {hu_measure} > 20)")
        
        # Use VLM for additional morphological features
        questions = [
            BENIGN_IMAGING_FEATURES,
            SUSPICIOUS_IMAGING_FEATURES,
            FLASH_FILLING_IMAGING_FEATURES
        ]
        
        # Flatten questions if they contain lists and track sublist lengths
        flattened_questions = []
        sublist_lengths = []

        for question_group in questions:
            if isinstance(question_group, list):
                sublist_lengths.append(len(question_group))
                flattened_questions.extend(question_group)
            else:
                sublist_lengths.append(1)
                flattened_questions.append(question_group)

        # Use flattened questions for VLM processing
        similarities = self.vlm_model.image_text_matching(
            nifti_image_paths=nii_files,
            questions=flattened_questions
        )
        
        # Reshape similarity scores for batch processing
        num_images = len(nii_files)
        num_questions = len(flattened_questions)
        
        # Convert to numpy array and reshape: (num_images, num_questions)
        similarity_matrix = np.array([x.get("similarity", 0) for x in similarities]).reshape(num_images, num_questions)
        
        # Max across images for each question
        similarity_scores = np.max(similarity_matrix, axis=0)
        
        # Calculate average similarity scores according to sublist lengths
        similarity_scores_reduced = []
        start_idx = 0
        for length in sublist_lengths:
            end_idx = start_idx + length
            avg_score = np.mean(similarity_scores[start_idx:end_idx])
            similarity_scores_reduced.append(avg_score)
            start_idx = end_idx
        
        vlm_max_index = np.argmax(similarity_scores_reduced)
        feature_names = ["benign", "suspicious", "flash_filling"]
        vlm_classification = feature_names[vlm_max_index]
        vlm_confidence = similarity_scores_reduced[vlm_max_index]
        
        # Combine HU-based and VLM classifications using weighted scoring
        # HU classification gets higher weight as it's more objective
        hu_weight = 0.7
        vlm_weight = 0.3
        
        # Create scoring system for each classification type
        classification_scores = {
            "benign": 0.0,
            "suspicious": 0.0,
            "flash_filling": 0.0
        }
        
        # Add HU-based scores
        if hu_based_classification == "benign":
            classification_scores["benign"] += hu_weight * hu_confidence
        elif hu_based_classification == "suspicious":
            classification_scores["suspicious"] += hu_weight * hu_confidence
            
        # Add VLM-based scores
        classification_scores["benign"] += vlm_weight * similarity_scores_reduced[0]
        classification_scores["suspicious"] += vlm_weight * similarity_scores_reduced[1]
        classification_scores["flash_filling"] += vlm_weight * similarity_scores_reduced[2]
        
        # Special boost for flash-filling if VLM confidence is high
        # Flash-filling is a specific pattern that VLM can identify well
        if vlm_classification == "flash_filling" and vlm_confidence > 0.7:
            classification_scores["flash_filling"] += 0.2  # Extra boost
            logger.info(f"Flash-filling pattern detected with high VLM confidence ({vlm_confidence:.3f}), applying boost")
        
        # Determine final classification based on highest score
        final_classification = max(classification_scores, key=classification_scores.get)
        final_confidence = classification_scores[final_classification]
        
        # Log the decision process
        logger.info(f"Classification scores - Benign: {classification_scores['benign']:.3f}, "
                   f"Suspicious: {classification_scores['suspicious']:.3f}, "
                   f"Flash-filling: {classification_scores['flash_filling']:.3f}")
        
        # Handle edge cases and conflicts
        if abs(classification_scores["benign"] - classification_scores["suspicious"]) < 0.1:
            logger.warning(f"Close scores between benign and suspicious classifications. "
                          f"HU: {hu_measure} HU ({hu_based_classification}), "
                          f"VLM: {vlm_classification} (conf: {vlm_confidence:.3f})")
            
            # In case of close scores, be more conservative
            if hu_based_classification == "suspicious":
                final_classification = "suspicious"
                final_confidence = hu_confidence
                logger.info("Defaulting to suspicious classification due to HU criteria and close scores")
        
        logger.info(f"Final classification: {final_classification.upper()} (confidence: {final_confidence:.3f})")
        logger.debug(f"HU classification: {hu_based_classification} (weight: {hu_weight}), "
                    f"VLM classification: {vlm_classification} (weight: {vlm_weight})")
        
        return final_classification, final_confidence

    def determine_risk_level(self, nii_file: str, age: Optional[int], background_information: Optional[str]) -> Tuple[bool, Dict]:
        """
        Determine patient risk level using VLM and age information.
        
        Returns:
            Tuple of (is_high_risk, risk_factors)
        """
        risk_captions = [
            "liver cirrhossis",
            "hepatic dysfunction",
            "liver dysfunction"
            "known liver malignancy with propensity to metastasize"
        ]
        
        normal_captions = [
            "normal liver"
        ]
        
        risk_similarities = self.vlm_model.image_text_matching(
            nifti_image_paths=[nii_file],
            questions=risk_captions
        )
        normal_similarities = self.vlm_model.image_text_matching(
            nifti_image_paths=[nii_file],
            questions=normal_captions
        )
        
        risk_scores = [x.get("similarity", 0) for x in risk_similarities]
        normal_scores = [x.get("similarity", 0) for x in normal_similarities]
        
        # Compare risk vs normal scores
        max_risk_score = max(risk_scores) if risk_scores else 0
        max_normal_score = max(normal_scores) if normal_scores else 0
        
        has_risk_factors = max_risk_score > max_normal_score
        
        # Consider age as a risk factor (if available)
        age_risk = bool((age is not None and int(age) > 40))
        # gt_risk = bool(background_information.lower() == "high")
        gt_risk = False
        
        risk_info = {
            "has_imaging_risk_factors": has_risk_factors,
            "age_related_risk": age_risk if age else None,
            "risk_factors": gt_risk if background_information else None,
            "age": age
        }
        
        return gt_risk, risk_info

    def get_decision_path(
        self,
        mass_size: float,
        is_high_risk: bool,
        imaging_features: str
    ) -> str:
        """Determine the clinical decision path based on mass size and risk factors."""
        
        if mass_size < 0.2:  # Less than 2mm
            return "Findings: NO LIVER MASS DETECTED ON CT; Decision: No further follow-up required."
            
        base_path = "INCIDENTAL LIVER MASS DETECTED ON CT; "
        
        if mass_size < 1.0:
            if is_high_risk:
                return f"{base_path}<1 cm; High-risk patient; Decision: Follow-up MRI in 3-6 months;"
            return f"{base_path}<1 cm; Low-risk patient; Decision: Benign, no further follow-up"
            
        elif 1.0 <= mass_size <= 1.5:
            if imaging_features == "benign":
                return f"{base_path}1.0-1.5 cm; Benign imaging features; Decision: Benign, no further follow-up"
            elif imaging_features == "suspicious":
                return f"{base_path}1.0-1.5 cm; Suspicious imaging features; Decision: Hepatic MRI now"
            else:  # flash_filling
                if is_high_risk:
                    return f'{base_path}1.0-1.5 cm; Flash-filling imaging feature; High-risk patient; Decision: Hepatic MRI now'
                return f'{base_path}1.0-1.5 cm; Flash-filling imaging feature; Low-risk patient; Decision: Benign, no further follow-up'
                
        else:  # > 1.5 cm
            if imaging_features == "benign":
                return f"{base_path}>1.5 cm; Benign imaging features; Decision: Benign, no further follow-up"
            else:  # suspicious or flash_filling
                if is_high_risk:
                    return f'{base_path}>1.5 cm; Suspicious or "Flash-filling" imaging features; High-risk patient; Decision: Hepatic MRI now or biopsy'
                return f'{base_path}>1.5 cm; Suspicious or "Flash-filling" imaging features; Low-risk patient; Decision: Hepatic MRI now'

    def analyze_scan(self, nii_file: str) -> Dict:
        """
        Analyze a single CT scan for liver masses.
        
        Args:
            nii_file: Path to the NIfTI file
            
        Returns:
            Dictionary containing analysis results
        """
        logger.info(f"Analyzing scan: {nii_file}")
        
        # Get age information if available
        age = self.ages.get(nii_file)
        background_in = self.background_file.get(nii_file)
        
        # Get mass segmentations
        segmentation_output_dir = os.path.join(self.output_dir, "segmentations", Path(nii_file).stem)
        segmentation_results = get_mass_segmentations(
            nifti_file=nii_file,
            output=segmentation_output_dir,
            reuse_existing_segmentation=self.reuse_segmentation,
            organ="liver"
        )
        
        # Check if any masses were detected
        if segmentation_results["fdata"].sum() == 0:
            return {
                "final_recommendation": "Findings: NO LIVER MASS DETECTED ON CT; Decision: No further follow-up required.",
                "file_path": nii_file,
                "decision_path": "No mass detected",
                "imaging_feature_type": None,
                "lesion_size": 0,
                "age": age,
                "other_patient_information": {"no_masses_detected": True},
                "imaging_features_similarities": None,
                "background_risk": False
            }
        
        
        # Process individual masses
        individual_masks = self.split_masks(segmentation_results["fdata"])
        mass_sizes = []
        blurred_masks = []
        masked_image_paths = []
        
        # Create directory for masked images
        masked_images_dir = os.path.join(segmentation_output_dir, "masked_images")
        os.makedirs(masked_images_dir, exist_ok=True)
        
        for i, mask in enumerate(individual_masks):
            # Calculate mass size
            size = MassSizeCalculator.calculate(
                mask=mask,
                voxel_spacing=segmentation_results["voxel_spacing"],
                method=self.measure_type,
                unit="cm"
            )
            mass_sizes.append(size)
            
            # Blur the mask
            blurred_mask = self.blur_mask(mask, sigma=1.5)
            blurred_masks.append(blurred_mask)
            
            # Create masked image
            masked_image_path = os.path.join(masked_images_dir, f"mass_{i+1}_masked.nii.gz")
            self.create_masked_image(nii_file, blurred_mask, masked_image_path)
            masked_image_paths.append(masked_image_path)
        
        largest_mass_size = max(mass_sizes) if mass_sizes else 0
        # TODO create a run on each on the lesions seperately and take the most
        # severe
        print("Largest mass size (cm): " + str(round(largest_mass_size,2)))
        largest_mass_index = np.argmax(mass_sizes)
        # hu size of the largest
        hu_unit = round(calculate_hu_of_a_tumor(individual_masks[largest_mass_index],nii_file),2)
        print("Tumor HU: " + str(hu_unit))
        # Determine imaging features using masked images (or original if no masks)
        image_paths_for_analysis = masked_image_paths if masked_image_paths else [nii_file]
        imaging_features_type, feature_confidence = self.determine_imaging_features(image_paths_for_analysis, hu_unit)
        
        # Determine risk level
        is_high_risk, risk_info = self.determine_risk_level(nii_file, age,background_in)
        
        # Get decision path
        decision_path = self.get_decision_path(
            mass_size=largest_mass_size,
            is_high_risk=is_high_risk,
            imaging_features=imaging_features_type
        )
        
        return {
            "final_recommendation": decision_path,
            "file_path": nii_file,
            "decision_path": decision_path,
            "imaging_feature_type": imaging_features_type,
            "lesion_size": largest_mass_size,
            "lesion_hu_attenuation": hu_unit,
            "age": age,
            "other_patient_information": {
                "risk_assessment": risk_info,
                "number_of_masses": len(mass_sizes),
                "all_mass_sizes": mass_sizes,
                "masked_image_paths": masked_image_paths
            },
            "imaging_features_similarities": feature_confidence,
            "background_risk": "high" if is_high_risk else "low"  # that would be better for the accuracy calculation later on
        }

    def run_pipeline(self, input_file: str):
        """
        Run the diagnostic pipeline on all scans listed in the input file.
        
        Args:
            input_file: Text file containing paths to NIfTI files
        """
        results = []
        
        with open(input_file, 'r') as f:
            nii_files = f.read().splitlines()
        
        for nii_file in nii_files:
            # try:
                result = self.analyze_scan(nii_file.strip())
                results.append(result)
            # except Exception as e:
            #     logger.error(f"Error processing {nii_file}: {e}")
            #     continue
        
        # Save results
        output_file = os.path.join(self.output_dir, "all_predictions.json")
        df = pd.DataFrame(results)
        df.to_json(output_file, orient='records', indent=4)
        
        # Write detailed results
        write_results_to_a_file(
            results=results,
            file_path=os.path.join(self.output_dir, "detailed_results.json")
        )
        
        logger.info(f"Pipeline completed. Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Liver Mass Diagnostic Pipeline')
    parser.add_argument('-i', '--input', required=True, help='Input file containing NIfTI file paths')
    parser.add_argument('-o', '--output', required=True, help='Output directory')
    parser.add_argument('-a', '--age-file', help='JSON file containing patient ages')
    parser.add_argument('-b', '--background-file', help='JSON file containing patient ages')
    parser.add_argument('-r', '--reuse-existing-segmentation', action='store_true',
                        help='Reuse existing segmentations')
    parser.add_argument('-v', '--verbose', action='store_true', help='Enable verbose output')
    parser.add_argument('-m', '--measure-type', choices=['3d', '2d', 'bounding_circle'],
                        default='3d', help='Method for measuring mass size')
    
    args = parser.parse_args()
    
    pipeline = LiverMassDiagnosticPipeline(
        output_dir=args.output,
        age_file=args.age_file,
        measure_type=args.measure_type,
        reuse_segmentation=args.reuse_existing_segmentation,
        verbose=args.verbose,
        background_file = args.background_file
    )
    
    pipeline.run_pipeline(args.input)

if __name__ == "__main__":
    main()
