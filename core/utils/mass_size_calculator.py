import numpy as np
from typing import Literal, Tuple

class MassSizeCalculator:
    def __init__(self,
                 mask: np.ndarray,
                 voxel_spacing: tuple,
                 method: Literal["3d", "2d", "bounding_circle"],
                 unit: Literal["mm", "cm"] = "mm"):
        """
        Initialize and calculate mass size using specified method.
        
        Args:
            mask (np.ndarray): 3D segmentation mask of the mass
            voxel_spacing (tuple): Spacing of voxels in the scan [x, y, z]
            method (Literal["3d", "2d", "bounding_circle"]): Calculation method to use
            unit (Literal["mm", "cm"]): Unit for output measurements
        """
        self.mask = mask
        self.voxel_spacing = voxel_spacing
        self.method = method
        self.unit = unit
        
    @classmethod
    def calculate(cls, 
                 mask: np.ndarray, 
                 voxel_spacing: tuple,
                 method: Literal["3d", "2d", "bounding_circle"],
                 unit: Literal["mm", "cm"] = "mm") -> float:
        """
        Calculate mass size using specified method.
        
        Args:
            mask (np.ndarray): Segmentation mask of the mass
            voxel_spacing (tuple): Spacing of voxels in the scan [x, y, z]
            method (str): Calculation method - "3d", "2d", or "bounding_circle"
            unit (str): Output unit - "mm" or "cm"
            
        Returns:
            float: Diameter in specified unit
        """
        calculator = cls(mask, voxel_spacing, method, unit)
        return calculator._calculate()
    
    def _convert_to_unit(self, value_mm: float) -> float:
        """Convert value from mm to specified unit."""
        return value_mm if self.unit == "mm" else value_mm / 10.0
    
    def _get_largest_2d_slice(self) -> Tuple[np.ndarray, int]:
        """Get the largest 2D slice and its index."""
        slice_sums = np.sum(self.mask, axis=(1,2))
        max_slice_index = np.argmax(slice_sums)
        return self.mask[max_slice_index], max_slice_index
    
    def _calculate(self) -> float:
        """Calculate size using the specified method."""
        if self.method == "3d":
            voxel_volume = np.prod(self.voxel_spacing)
            mass_volume = np.sum(self.mask) * voxel_volume
            radius_mm = (3 * mass_volume / (4 * np.pi)) ** (1/3)
            diameter_mm = 2 * radius_mm
            
        elif self.method == "2d":
            voxel_area = np.prod(self.voxel_spacing[1:])
            largest_slice, _ = self._get_largest_2d_slice()
            area_mm2 = np.sum(largest_slice) * voxel_area
            radius_mm = np.sqrt(area_mm2 / np.pi)
            diameter_mm = 2 * radius_mm
            
        elif self.method == "bounding_circle":
            largest_slice, _ = self._get_largest_2d_slice()
            y_coords, x_coords = np.where(largest_slice == 1)
            
            # Convert to physical coordinates
            y_mm = y_coords * self.voxel_spacing[1]
            x_mm = x_coords * self.voxel_spacing[2]
            points = np.column_stack((x_mm, y_mm))
            
            if len(points) == 0:
                return 0.0
                
            center = np.mean(points, axis=0)
            distances = np.sqrt(np.sum((points - center) ** 2, axis=1))
            diameter_mm = 2 * np.max(distances)
        
        else:
            raise ValueError(f"Unknown method: {self.method}")
            
        return self._convert_to_unit(diameter_mm)