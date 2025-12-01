import os
import SimpleITK as sitk
import numpy as np
import mayavi.mlab as mlab
import matplotlib.pyplot as plt
from tvtk.util.ctf import ColorTransferFunction, PiecewiseFunction

def load_volume(path_to_dicom_folder: str):
    # Load the CT slices using SimpleITK
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(path_to_dicom_folder)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    # Convert the image to a NumPy array
    image_array = sitk.GetArrayFromImage(image)  # shape (num_slices, height, width)
    # crop each frame
    slice_range = [5, 10]
    image_array = image_array[slice_range[0]:slice_range[1], 175:350, 175:350]
    image_array = np.clip(image_array, -700, 300)
    return image_array

def visualize_frames(image_array, output_folder: str = None):
    # plot frames in one figure and different panels
    #plt.imshow(image_array[5], cmap='gray')
    #plt.show()
    fig, axs = plt.subplots(1, 5, figsize=(20, 5))
    for i in range(5):
        axs[i].imshow(image_array[i], cmap='gray')
        axs[i].axis('off')
    #plt.show()

    if output_folder is not None:
        plt.savefig(os.path.join(output_folder, "frames_view.png"))

def visualize_volume_mesh(image_array, output_folder: str = None):
    # Visualizing using Mayavi
    mlab.pipeline.volume(mlab.pipeline.scalar_field(image_array))

    mlab.show()
    if output_folder is not None:
        mlab.savefig(os.path.join(output_folder, "volume_mesh_view.png"))

def visualize_volume_gray(image_array, output_folder: str = None):
    # Create a figure with a black background
    mlab.figure(bgcolor=(0, 0, 0))  # Set background color to black

    # Visualizing using Mayavi
    src = mlab.pipeline.scalar_field(image_array)

    # Set volume rendering with gray colormap
    vol = mlab.pipeline.volume(src)

    # Configure the transfer function for grayscale
    vol._volume_property.scalar_opacity_unit_distance = 0.05  # Controls transparency
    vol._ctf.range = (image_array.min(), image_array.max())  # Set intensity range
    vol._volume_property.shade = False  # Disable shading for a sharper image

    # Apply grayscale colormap
    from tvtk.util.ctf import ColorTransferFunction

    # Create a grayscale color transfer function
    ctf = ColorTransferFunction()
    ctf.add_rgb_point(image_array.min(), 0, 0, 0)  # Black for lowest intensity
    ctf.add_rgb_point(image_array.max(), 1, 1, 1)  # White for highest intensity
    vol._volume_property.set_color(ctf)

    mlab.show()
    if output_folder is not None:
        mlab.savefig(os.path.join(output_folder, "volume_gray_view.png"))


def visualize_volume_gray2(image_array, output_folder: str = None):
    # Create a figure with a black background
    mlab.figure(bgcolor=(0, 0, 0))  # Set background color to black

    # Visualizing using Mayavi
    src = mlab.pipeline.scalar_field(image_array)

    # Set volume rendering with gray colormap
    vol = mlab.pipeline.volume(src)


    # Set scalar opacity to highlight fine details
    opacity_transfer_function = PiecewiseFunction()
    opacity_transfer_function.add_point(image_array.min(), 0.0)  # Fully transparent at min intensity
    opacity_transfer_function.add_point(image_array.mean(), 0.4)  # Semi-transparent at middle values
    opacity_transfer_function.add_point(image_array.max(), 0.9)  # More opaque at high intensity

    vol._volume_property.set_scalar_opacity(opacity_transfer_function)

    # Create a grayscale color transfer function
    ctf = ColorTransferFunction()
    ctf.add_rgb_point(image_array.min(), 0, 0, 0)  # Black for lowest intensity
    ctf.add_rgb_point(image_array.max(), 1, 1, 1)  # White for highest intensity
    vol._volume_property.set_color(ctf)

    # add light direction:
    # vol._volume_property.ambient = 0.1  # Low ambient light
    # vol._volume_property.diffuse = 0.6  # Diffuse lighting for softer shadows
    # vol._volume_property.specular = 1.0  # Increase specular highlights for shiny appearance
    # vol._volume_property.specular_power = 20  # Control sharpness of specular highlights

    # Increase image sharpness by adjusting the scalar opacity unit distance
    vol._volume_property.scalar_opacity_unit_distance = 0.05  # Reducing this value increases sharpness

    # Disable shading for sharper details
    vol._volume_property.shade = False

    # Save the rendered scene as an image file
    mlab.savefig('enhanced_volume_rendering.png')  # Save as PNG (you can also use .jpg, .tiff, etc.)
    mlab.show()  # Still display the scene if needed

def vol_rendering(path_to_dicom_folder: str, output_folder: str = None):

    image_array = load_volume(path_to_dicom_folder)

    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
    visualize_frames(image_array, output_folder)
    #visualize_volume_mesh(image_array, output_folder)
    visualize_volume_gray2(image_array, output_folder)

# main
if __name__ == "__main__":

    path_to_dicom_folder = "/home/rafi/PycharmProjects/LD_CT_NIH/images/CT-AC/"
    output_folder = "vol_rendering_output"
    vol_rendering(path_to_dicom_folder, output_folder)
