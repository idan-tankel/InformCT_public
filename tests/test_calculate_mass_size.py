import unittest
import numpy as np
import nibabel as nib

# Import from the appropriate module - update this path as needed
try:
    from core.utils.mass_calculations import calculate_mass_size_cm
except ImportError:
    # Function not yet implemented in core, using placeholder
    def calculate_mass_size_cm(mask, voxel_spacing, origin):
        """Placeholder for calculate_mass_size_cm function"""
        raise NotImplementedError("calculate_mass_size_cm not yet implemented in core module")

class TestCalculateMassSize(unittest.TestCase):
    def test_spherical_mass(self):
        # Create a simple spherical mask
        size = 32
        mask = np.zeros((size, size, size))
        center = size // 2
        r = 8
        x, y, z = np.ogrid[-center:size-center, -center:size-center, -center:size-center]
        sphere = x*x + y*y + z*z <= r*r
        mask[sphere] = 1
        
        voxel_spacing = [1.0, 1.0, 1.0]  # 1mm spacing
        origin = [0, 0, 0]
        
        result = calculate_mass_size_cm(mask, voxel_spacing, origin)
        expected_radius_cm = 0.8  # 8mm = 0.8cm
        self.assertAlmostEqual(result, expected_radius_cm, places=2)

    def test_real_data(self):
        test_filename = "samples/segmentation-14.nii"
        segmentation = nib.load(filename=test_filename)
        data = segmentation.get_fdata()
        mask = (data == 2)
        voxel_spacing = segmentation.header.get_zooms()
        origin = segmentation.affine[:3, 3]
        
        result = calculate_mass_size_cm(mask, voxel_spacing, origin)
        self.assertAlmostEqual(round(result, 1), 1.5)

    def test_empty_mask(self):
        mask = np.zeros((10, 10, 10))
        voxel_spacing = [1.0, 1.0, 1.0]
        origin = [0, 0, 0]
        
        result = calculate_mass_size_cm(mask, voxel_spacing, origin)
        self.assertEqual(result, 0.0)

if __name__ == '__main__':
    unittest.main()
