import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

def calibrate_hu_scaling(nifti_path, air_roi=None, water_roi=None):
    """
    Calibrate HU scaling factors using known reference points (air and water).
    
    Parameters:
    -----------
    nifti_path : str or Path
        Path to the NIfTI file
    air_roi : tuple
        Region of interest for air (x_start, y_start, z_slice, width, height)
    water_roi : tuple
        Region of interest for water/fluid (x_start, y_start, z_slice, width, height)
    
    Returns:
    --------
    tuple
        (slope, intercept) for HU scaling
    """
    nifti_img = nib.load(str(nifti_path))
    data = nifti_img.get_fdata()
    
    # Get mean values from ROIs
    if air_roi is None or water_roi is None:
        print("Warning: Using default scaling (slope=1, intercept=0)")
        return 1, 0
        
    air_value = np.mean(data[air_roi[0]:air_roi[0]+air_roi[3],
                            air_roi[1]:air_roi[1]+air_roi[4],
                            air_roi[2]])
    water_value = np.mean(data[water_roi[0]:water_roi[0]+water_roi[3],
                              water_roi[1]:water_roi[1]+water_roi[4],
                              water_roi[2]])
    
    # Known HU values
    air_hu = -1000  # Air should be -1000 HU
    water_hu = 0    # Water should be 0 HU
    
    # Calculate slope and intercept
    # HU = raw * slope + intercept
    # Solve system of equations:
    # -1000 = air_value * slope + intercept
    # 0 = water_value * slope + intercept
    
    slope = (air_hu - water_hu) / (air_value - water_value)
    intercept = water_hu - (water_value * slope)
    
    return slope, intercept

def measure_abdominal_attenuation(nifti_path,
                                roi=None, 
                                fat_threshold=(-190, -30),
                                slope=1,
                                intercept=0,
                                tumor_mask=None):
    """
    Measure low attenuation areas in abdominal CT segments.
    Specifically designed for analyzing adipose tissue regions.
    
    Parameters:
    -----------
    nifti_path : str or Path
        Path to the NIfTI file
    roi : tuple, optional
        Region of interest as (x_start, y_start, z_slice, width, height)
        If None, analyzes the entire slice
    fat_threshold : tuple, optional
        HU range for fat tissue, default is (-190, -30) HU
        Different ranges might be used:
        - Visceral fat: typically (-190, -30) HU
        - Subcutaneous fat: might use slightly different ranges
    slope : float, optional
        Rescale slope if not stored in NIfTI header
    intercept : float, optional
        Rescale intercept if not stored in NIfTI header
    tumor_mask: np.ndarray. A mask of the tumor to slice to
        
    Returns:
    --------
    dict
        Dictionary containing attenuation statistics and analysis
    """
    # Read NIfTI file
    
    if (not isinstance(nifti_path, nib.Nifti1Image)) and (not isinstance(nifti_path, nib.Nifti2Image)):
        nifti_img = nib.load(nifti_path)
    else:
        nifti_img = nifti_path
    pixel_array = nifti_img.get_fdata()
    
    # Try to get scaling factors from header
    try:
        if hasattr(nifti_img, 'scl_slope') and nifti_img.scl_slope is not None:
            slope = nifti_img.scl_slope
        if hasattr(nifti_img, 'scl_inter') and nifti_img.scl_inter is not None:
            intercept = nifti_img.scl_inter
    except:
        pass
    
    # Convert to HU
    hu_values = pixel_array * slope + intercept
    
    # If ROI is specified, extract that region
    if roi is not None:
        x_start, y_start, z_slice, width, height = roi
        hu_values = hu_values[x_start:x_start+width, 
                            y_start:y_start+height, 
                            z_slice]
    
    # Create fat tissue mask
    fat_mask = (hu_values >= fat_threshold[0]) & (hu_values <= fat_threshold[1])
    
    # Calculate statistics for the fat regions
    fat_values = hu_values[fat_mask]
    
    if len(fat_values) > 0:
        stats = {
            'mean_attenuation': float(np.mean(fat_values)),
            'median_attenuation': float(np.median(fat_values)),
            'std_attenuation': float(np.std(fat_values)),
            'min_attenuation': float(np.min(fat_values)),
            'max_attenuation': float(np.max(fat_values)),
            'fat_volume_percentage': float(np.sum(fat_mask) / fat_mask.size * 100),
            'fat_area_mm2': float(np.sum(fat_mask)) * np.prod(nifti_img.header.get_zooms()[:2]),
            'total_pixels_in_range': int(np.sum(fat_mask))
        }
    else:
        stats = {
            'mean_attenuation': None,
            'median_attenuation': None,
            'std_attenuation': None,
            'min_attenuation': None,
            'max_attenuation': None,
            'fat_volume_percentage': 0,
            'fat_area_mm2': 0,
            'total_pixels_in_range': 0
        }
    
    # Create histogram data for the fat range
    hist, bins = np.histogram(fat_values, bins=50, 
                            range=fat_threshold)
    
    stats['histogram'] = {
        'counts': hist.tolist(),
        'bins': bins.tolist()
    }
    
    return stats, fat_mask

def visualize_fat_regions(nifti_path, z_slice=None, roi=None, 
                         fat_threshold=(-190, -30), 
                         save_path=None):
    """
    Visualize fat regions in an abdominal CT slice.
    
    Parameters:
    -----------
    nifti_path : str or Path
        Path to the NIfTI file
    z_slice : int, optional
        Slice to visualize. If None, uses middle slice
    roi : tuple, optional
        Region of interest
    fat_threshold : tuple, optional
        HU range for fat tissue
    save_path : str or Path, optional
        If provided, saves the plot to this path
    """
    # Get data and fat mask
    stats, fat_mask = measure_abdominal_attenuation(
        nifti_path, roi, fat_threshold
    )
    
    # Load original image
    nifti_img = nib.load(str(nifti_path))
    data = nifti_img.get_fdata()
    
    # Select slice
    if z_slice is None:
        z_slice = data.shape[2] // 2
    slice_data = data[:, :, z_slice]
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    # Original image with soft tissue window
    ax1.imshow(slice_data.T, cmap='gray', 
              vmin=-150, vmax=250)  # Soft tissue window
    ax1.set_title('Original CT Slice')
    
    # Fat overlay
    ax2.imshow(slice_data.T, cmap='gray', 
              vmin=-150, vmax=250)
    fat_overlay = np.ma.masked_where(~fat_mask[:,:,0].T, 
                                   np.ones_like(slice_data.T))
    ax2.imshow(fat_overlay, cmap='autumn', alpha=0.5)
    ax2.set_title('Fat Regions Overlay')
    
    # Add stats to the plot
    stats_text = (
        f"Mean attenuation: {stats['mean_attenuation']:.1f} HU\n"
        f"Fat area: {stats['fat_area_mm2']:.1f} mm²\n"
        f"Fat percentage: {stats['fat_volume_percentage']:.1f}%"
    )
    plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                bbox=dict(facecolor='white', alpha=0.8))
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
    
    
    
def verify_hu_calibration(nifti_path_or_image):
    """
    Verify that HU calibration makes sense by checking if the min, max, and mean values
    are within expected ranges for CT imaging.
    
    Expected HU ranges:
    - Air: ~-1000 HU
    - Fat: -190 to -30 HU  
    - Water: ~0 HU
    - Soft tissue: 10-40 HU
    - Muscle: 10-40 HU
    - Blood: 20-50 HU
    - Bone: 700-3000 HU
    - Metal implants: >3000 HU
    
    Parameters:
    -----------
    nifti_path_or_image : str, Path, or nibabel image
        Path to NIfTI file or loaded nibabel image
        
    Returns:
    --------
    dict
        Dictionary with verification results and statistics
    """
    
    # Handle different input types
    if isinstance(nifti_path_or_image, (str, os.PathLike)):
        nii_img = nib.load(nifti_path_or_image)
        image_path = str(nifti_path_or_image)
    elif isinstance(nifti_path_or_image, (nib.Nifti1Image, nib.Nifti2Image)):
        nii_img = nifti_path_or_image
        image_path = "loaded_image"
    else:
        raise ValueError("Input must be a file path or nibabel image")
    
    # Get image data
    raw_data = nii_img.get_fdata()
    
    # Apply HU scaling
    slope = 1.0
    intercept = 0.0
    
    try:
        if hasattr(nii_img, 'scl_slope') and nii_img.scl_slope is not None and nii_img.scl_slope != 0:
            slope = float(nii_img.scl_slope)
        if hasattr(nii_img, 'scl_inter') and nii_img.scl_inter is not None:
            intercept = float(nii_img.scl_inter)
    except:
        pass
    
    # Convert to HU
    hu_data = raw_data * slope + intercept
    
    # Calculate statistics
    min_hu = float(np.min(hu_data))
    max_hu = float(np.max(hu_data))
    mean_hu = float(np.mean(hu_data))
    median_hu = float(np.median(hu_data))
    std_hu = float(np.std(hu_data))
    
    # Count voxels in different tissue ranges
    air_count = np.sum((hu_data >= -1100) & (hu_data <= -900))
    fat_count = np.sum((hu_data >= -190) & (hu_data <= -30))
    water_count = np.sum((hu_data >= -10) & (hu_data <= 10))
    soft_tissue_count = np.sum((hu_data >= 10) & (hu_data <= 100))
    bone_count = np.sum(hu_data >= 150)
    
    total_voxels = hu_data.size
    
    # Verification flags
    verification_results = {
        'image_path': image_path,
        'scaling_factors': {
            'slope': slope,
            'intercept': intercept
        },
        'statistics': {
            'min_hu': min_hu,
            'max_hu': max_hu, 
            'mean_hu': mean_hu,
            'median_hu': median_hu,
            'std_hu': std_hu
        },
        'tissue_distribution': {
            'air_voxels': int(air_count),
            'fat_voxels': int(fat_count),
            'water_voxels': int(water_count),
            'soft_tissue_voxels': int(soft_tissue_count),
            'bone_voxels': int(bone_count),
            'total_voxels': int(total_voxels),
            'air_percentage': float(air_count / total_voxels * 100),
            'fat_percentage': float(fat_count / total_voxels * 100),
            'water_percentage': float(water_count / total_voxels * 100),
            'soft_tissue_percentage': float(soft_tissue_count / total_voxels * 100),
            'bone_percentage': float(bone_count / total_voxels * 100)
        },
        'verification_flags': {}
    }
    
    # Verification checks
    flags = verification_results['verification_flags']
    
    # Check if min HU is reasonable (should include air ~-1000)
    flags['min_hu_reasonable'] = -1100 <= min_hu <= -800
    if not flags['min_hu_reasonable']:
        flags['min_hu_warning'] = f"Min HU ({min_hu:.1f}) unusual - expected around -1000 for air"
    
    # Check if max HU is reasonable (depends on scan, but shouldn't exceed ~3000 unless metal)
    flags['max_hu_reasonable'] = max_hu <= 4000
    if not flags['max_hu_reasonable']:
        flags['max_hu_warning'] = f"Max HU ({max_hu:.1f}) very high - check for metal artifacts"
    
    # Check if mean HU is reasonable (should be negative due to air and fat)
    flags['mean_hu_reasonable'] = -200 <= mean_hu <= 100
    if not flags['mean_hu_reasonable']:
        flags['mean_hu_warning'] = f"Mean HU ({mean_hu:.1f}) unusual for CT abdomen"
    
    # Check for reasonable air content (abdominal scans should have some air)
    flags['air_content_reasonable'] = verification_results['tissue_distribution']['air_percentage'] > 1
    if not flags['air_content_reasonable']:
        flags['air_content_warning'] = "Very low air content - may indicate calibration issue"
    
    # Check for reasonable soft tissue content
    flags['soft_tissue_reasonable'] = verification_results['tissue_distribution']['soft_tissue_percentage'] > 10
    if not flags['soft_tissue_reasonable']:
        flags['soft_tissue_warning'] = "Low soft tissue content - unusual for abdominal CT"
    
    # Overall calibration assessment
    reasonable_checks = [
        flags['min_hu_reasonable'],
        flags['max_hu_reasonable'], 
        flags['mean_hu_reasonable'],
        flags['air_content_reasonable'],
        flags['soft_tissue_reasonable']
    ]
    
    flags['calibration_appears_correct'] = sum(reasonable_checks) >= 4
    
    # Print summary
    print(f"\n=== HU Calibration Verification for {image_path} ===")
    print(f"Scaling: slope={slope}, intercept={intercept}")
    print(f"HU Range: {min_hu:.1f} to {max_hu:.1f} HU")
    print(f"Mean HU: {mean_hu:.1f}, Median HU: {median_hu:.1f}")
    print(f"Tissue Distribution:")
    print(f"  Air (-1100 to -900 HU): {verification_results['tissue_distribution']['air_percentage']:.1f}%")
    print(f"  Fat (-190 to -30 HU): {verification_results['tissue_distribution']['fat_percentage']:.1f}%")
    print(f"  Water (-10 to 10 HU): {verification_results['tissue_distribution']['water_percentage']:.1f}%")
    print(f"  Soft tissue (10 to 100 HU): {verification_results['tissue_distribution']['soft_tissue_percentage']:.1f}%")
    print(f"  Bone (>150 HU): {verification_results['tissue_distribution']['bone_percentage']:.1f}%")
    
    if flags['calibration_appears_correct']:
        print("✓ HU calibration appears CORRECT")
    else:
        print("⚠ HU calibration may have ISSUES:")
        for key, value in flags.items():
            if key.endswith('_warning'):
                print(f"  - {value}")
    
    return verification_results

# Add this to the calculate_hu_of_a_tumor function for automatic verification
def calculate_hu_of_a_tumor(mask: np.ndarray, scan: np.ndarray, verify_calibration: bool = True):
    """Calculate the mean Hounsfield Unit (HU) value of a tumor region in a CT scan.

    Args:
        mask (np.ndarray): Binary mask array indicating tumor region (values > 0 represent tumor)
        scan (np.ndarray): CT scan array containing raw values, or path to NIfTI file, or NIfTI image object
        verify_calibration (bool): Whether to verify HU calibration of the entire image
        
    Returns:
        float: Mean HU value of the tumor region defined by the mask
    """ 
    
    # Handle different input types
    if isinstance(scan, (str, os.PathLike)):
        nii_img = nib.load(scan)
        dicom_image = nii_img.get_fdata()
    elif isinstance(scan, nib.Nifti1Image) or isinstance(scan, nib.Nifti2Image):
        nii_img = scan
        dicom_image = scan.get_fdata()
    else:
        dicom_image = scan
        nii_img = None  # Raw array, no header info available

    # Verify HU calibration if requested and NIfTI image is available
    if verify_calibration and nii_img is not None:
        verification = verify_hu_calibration(nii_img)
        if not verification['verification_flags']['calibration_appears_correct']:
            print("WARNING: HU calibration verification failed - tumor HU values may be inaccurate")

    # Apply HU scaling if NIfTI header is available
    slope = 1.0
    intercept = 0.0
    
    if nii_img is not None:
        try:
            # Try to get scaling factors from header
            if hasattr(nii_img, 'scl_slope') and nii_img.scl_slope is not None and nii_img.scl_slope != 0:
                slope = float(nii_img.scl_slope)
            if hasattr(nii_img, 'scl_inter') and nii_img.scl_inter is not None:
                intercept = float(nii_img.scl_inter)
        except:
            print("Warning: Could not read scaling factors from NIfTI header, using default values")
    
    # Convert raw values to HU
    hu_image = dicom_image * slope + intercept
    
    # Apply mask and calculate mean HU
    tumor_binary_mask = mask > 0
    tumor_hu_values = hu_image[tumor_binary_mask]
    
    if len(tumor_hu_values) == 0:
        print("Warning: No tumor voxels found in mask")
        return 0.0
    
    mean_hu = np.mean(tumor_hu_values)
    
    print(f"Tumor HU statistics: mean={mean_hu:.1f}, std={np.std(tumor_hu_values):.1f}, "
          f"range=[{np.min(tumor_hu_values):.1f}, {np.max(tumor_hu_values):.1f}]")
    
    return float(mean_hu)