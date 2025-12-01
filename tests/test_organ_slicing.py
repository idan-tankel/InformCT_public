import unittest
import nibabel as nib
import numpy as np
from core.integrations.organ_slicing import get_organ_slices

class TestOrganSlicing(unittest.TestCase):
    def setUp(self):
        # Create a mock NIfTI file for testing
        self.nifti_file = 'mock_nifti_file.nii'
        self.organ = 'liver'
        # Create a mock NIfTI image
        self.mock_data = nib.Nifti1Image(np.zeros((10, 10, 10)), affine=np.eye(4))
        nib.save(self.mock_data, self.nifti_file)

    def test_get_organ_slices(self):
        # Test the get_organ_slices function
        slices = get_organ_slices(self.nifti_file, self.organ)
        self.assertIsNotNone(slices)
        self.assertIsInstance(slices, list)
        
    def tearDown(self):
        # Clean up the mock NIfTI file
        import os
        os.remove(self.nifti_file)

if __name__ == '__main__':
    unittest.main()
