import nibabel as nib
import os
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
import os
import nibabel as nib


def apply_window(image, window_center, window_width):
    """
    Apply window level and window width to an image.

    Parameters:
    - image: The input image.
    - window_center (WL): The center of the window.
    - window_width (WW): The width of the window.

    Returns:
    - The windowed image.
    """
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    windowed_image = np.clip(image, img_min, img_max)
    windowed_image = (windowed_image - img_min) / (img_max - img_min)
    return windowed_image


def read_nii(file_path):
    """ Read a nii file and return the data and affine matrix """
    nii = nib.load(file_path)
    data = nii.get_fdata()
    affine = nii.affine
    return data, affine


def get_frames(file_path, num_frames=5, output_dir=None, type='axial', window_center=-600, window_width=1500):
    """
    Given a nii file, this function will return a list of frames of the specified type (axial, coronal, sagittal) and save them to the output_dir
    Frames are extracted at equal intervals across the specified axis
    :param file_path: path to the nii file
    :param num_frames: number of frames to extract
    :param output_dir: directory to save the frames
    :param type: type of frames to extract (axial, coronal, sagittal, all)
    :param window_center: Window Center for normalization
    :param window_width: Window Width for normalization
    :return: list of frames of the specified type
    """
    data, affine = read_nii(file_path)
    axial_frames = []
    coronal_frames = []
    sagittal_frames = []
    if type == 'axial' or type == 'all':
        for i in range(0, data.shape[2], max(data.shape[2] // num_frames, 1)):
            frame = apply_window(data[:, :, i], window_center, window_width)
            axial_frames.append(frame)
    if type == 'coronal' or type == 'all':
        for i in range(0, data.shape[1], max(data.shape[1] // num_frames, 1)):
            frame = apply_window(data[:, i, :], window_center, window_width)
            coronal_frames.append(frame)
    if type == 'sagittal' or type == 'all':
        for i in range(0, data.shape[0], max(data.shape[0] // num_frames, 1)):
            frame = apply_window(data[i, :, :], window_center, window_width)
            sagittal_frames.append(frame)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for i, frame in enumerate(axial_frames):
            plt.imsave(os.path.join(output_dir, f'axial_{i}.png'), frame, cmap='gray')
        print(f"Saved {len(axial_frames)} axial frames to {output_dir}")

        for i, frame in enumerate(coronal_frames):
            plt.imsave(os.path.join(output_dir, f'coronal_{i}.png'), frame, cmap='gray')
        print(f"Saved {len(coronal_frames)} coronal frames to {output_dir}")

        for i, frame in enumerate(sagittal_frames):
            plt.imsave(os.path.join(output_dir, f'sagittal_{i}.png'), frame, cmap='gray')
        print(f"Saved {len(sagittal_frames)} sagittal frames to {output_dir}")

    return axial_frames, coronal_frames, sagittal_frames


# main
if __name__ == '__main__':
    # Example usage
    path_to_file = '/Users/guybenyosef/Library/CloudStorage/Box-Box/GuyWork/Grants/2024-NIH_ARPAH/Shared_Eyal/BIMCV_sample/sub-S329487/ses-E59793/mod-rx/sub-S329487_ses-E59793_run-1_bp-chest_ct.nii.gz'

    # data, affine = read_nii(path_to_file)
    # print(data.shape)
    # print(affine)

    output_dir = 'sub-S329487_ses-E59793_run-1_bp-chest_ct_frames2'
    num_frames = 30
    type = 'axial'
    axial_frames, coronal_frames, sagittal_frames = get_frames(path_to_file, num_frames=num_frames, output_dir=output_dir, type=type)
