import numpy as np
import nibabel as nib
import unittest
from scipy.ndimage import label





def calculate_mass_size_cm(mask, voxel_spacing,origin):
    # Calculate the radius of the mass from the segmentation mask
    # Assuming mask is a binary 3D numpy array
    # Get the number of voxels
    voxel_volume = np.prod(voxel_spacing)
    tumor_volume_voxels = np.sum(mask)
    tumor_volume = tumor_volume_voxels * voxel_volume
    radius_mm = (3 * tumor_volume / (4 * np.pi)) ** (1/3)
    # that is out of the formula of V = 4/3 π r³
    radius_cm = radius_mm / 10
    return radius_cm 


def split_masks(mass_segmentation: np.ndarray):
    individual_masks = []
    
    # Iterate over each slice in the mass segmentation
    # the slice segmentation is a Nifti Image,
    image_data = mass_segmentation
    
    labeled_array, num_features = label(image_data)
    print(f"Number of tumors detected: {num_features}")
    individual_masks = [(labeled_array == tumor_label) for tumor_label in range(1, num_features + 1)]
    return individual_masks


class TestSplitMasks(unittest.TestCase):

    def test_single_mass(self):
        mask = np.zeros((10, 10, 10))
        mask[2:5, 2:5, 2:5] = 1
        individual_masks = split_masks(mask)
        self.assertEqual(len(individual_masks), 1)
        self.assertTrue(np.array_equal(individual_masks[0], mask))

    def test_multiple_masses(self):
        mask = np.zeros((10, 10, 10))
        mask[2:5, 2:5, 2:5] = 1
        mask[6:9, 6:9, 6:9] = 1
        individual_masks = split_masks(mask)
        self.assertEqual(len(individual_masks), 2)

    def test_no_mass(self):
        mask = np.zeros((10, 10, 10))
        individual_masks = split_masks(mask)
        self.assertEqual(len(individual_masks), 0)


class TestCalculateMassSize(unittest.TestCase):


    # def test_spherical_mass(self):
    #     # Create a simple spherical mask
    #     size = 32
    #     mask = np.zeros((size, size, size))
    #     center = size // 2
    #     r = 8
    #     x, y, z = np.ogrid[-center:size-center, -center:size-center, -center:size-center]
    #     sphere = x*x + y*y + z*z <= r*r
    #     mask[sphere] = 1
        
    #     voxel_spacing = [1.0, 1.0, 1.0]  # 1mm spacing
    #     origin = [0, 0, 0]
        
    #     result = calculate_mass_size_cm(mask, voxel_spacing, origin)
    #     expected_radius_cm = 0.8  # 8mm = 0.8cm
    #     self.assertAlmostEqual(result, expected_radius_cm, places=2)

    def test_real_data(self):
        test_filename = "samples/segmentation-12.nii"
        segmentation = nib.load(filename=test_filename)
        data = segmentation.get_fdata()
        mass_segmentation = (data == 2)
        # test that the mask values are zeros or ones
        # split the masks to connected components
        self.assertTrue(np.all((mass_segmentation == 0) | (mass_segmentation == 1)))
        splitted_masks = split_masks(mass_segmentation=mass_segmentation)
        
        splitted_masks_flatten = np.stack(splitted_masks).reshape(len(splitted_masks),-1)
        mask_index = np.argmax(np.sum(splitted_masks_flatten,axis=-1))
        mask = splitted_masks[mask_index]
        voxel_spacing = segmentation.header.get_zooms()
        origin = segmentation.affine[:3, 3]
        
        result = calculate_mass_size_cm(mask, voxel_spacing, origin)
        print(result)
        self.assertAlmostEqual(round(result, 1), 0.6083, places=1)

    def test_empty_mask(self):
        mask = np.zeros((10, 10, 10))
        voxel_spacing = [1.0, 1.0, 1.0]
        origin = [0, 0, 0]
        
        result = calculate_mass_size_cm(mask, voxel_spacing, origin)
        self.assertEqual(result, 0.0)

    if __name__ == '__main__':
        unittest.main()
