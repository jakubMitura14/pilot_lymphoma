import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import SimpleITK as sitk

"""
goal is to load all the data and preprocess it so basicly resample all to SUV images and save them in a folder
"""
for_tmtv_net_folder = '/home/data/for_tmtv_net'
tmtv_net_output_folder = '/home/data/data/output'

cases_folders = [os.path.join(for_tmtv_net_folder, folder) for folder in os.listdir(for_tmtv_net_folder) if os.path.isdir(os.path.join(for_tmtv_net_folder, folder))]
file_paths = [os.path.join(tmtv_net_output_folder, file) for file in os.listdir(tmtv_net_output_folder) if os.path.isfile(os.path.join(tmtv_net_output_folder, file))]


def associate_folders_with_files(cases_folders, file_paths):
    associations = []

    # Extract folder names from the full folder paths
    folder_names = [os.path.basename(folder) for folder in cases_folders]

    # Iterate over each folder and find the associated file
    for folder, folder_name in zip(cases_folders, folder_names):
        for file_path in file_paths:
            file_name = os.path.basename(file_path)
            if folder_name in file_name:
                associations.append((folder, file_path))
                break  # Assuming one file per folder, break after finding the first match

    return associations



def create_path_dict(file_tuple):
    paths_tuple,file_tmtv = file_tuple
    folder_name = os.path.basename(paths_tuple)
    
    paths_tuple = [os.path.join(paths_tuple, file) for file in os.listdir(paths_tuple) if os.path.isfile(os.path.join(paths_tuple, file))]
    # Initialize the dictionary with the file_tmtv path
    path_dict = {"file_tmtv": file_tmtv}
    path_dict["folder_name"] = folder_name
    
    # Iterate over the paths in the tuple and assign them to the correct keys
    print(paths_tuple)
    for path in paths_tuple:
        if "ct_soft" in path:
            path_dict["ct_soft"] = path
        elif "pet_orig" in path:
            path_dict["pet_orig"] = path
        elif "pet_suvs" in path:
            path_dict["pet_suvs"] = path
    
    return path_dict

def resample_and_save_images(paths_dict, output_folder):
    # Load the images from the paths in the dictionary
    fixed_image_path = paths_dict["pet_suvs"]
    moving_image_paths = [paths_dict["file_tmtv"], paths_dict["pet_orig"], paths_dict["ct_soft"]]
    
    fixed_image = sitk.ReadImage(fixed_image_path)
    
    # Create the output folder if it doesn't exist
    output_folder_path = os.path.join(output_folder, paths_dict["folder_name"])
    os.makedirs(output_folder_path, exist_ok=True)
    
    # Reorient the fixed image to RAS orientation
    fixed_image = sitk.DICOMOrient(fixed_image, 'RAS')
    
    # Resample each moving image to the fixed image
    for moving_image_path in moving_image_paths:
        moving_image = sitk.ReadImage(moving_image_path)
        
        # Reorient the moving image to RAS orientation
        moving_image = sitk.DICOMOrient(moving_image, 'RAS')
        
        resampled_image = sitk.Resample(moving_image, fixed_image, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkBSpline, 0)
        
        # Save the resampled image
        resampled_image_path = os.path.join(output_folder_path, os.path.basename(moving_image_path))
        sitk.WriteImage(resampled_image, resampled_image_path)
    
    # Save the fixed image (pet_suvs) in the output folder
    fixed_image_output_path = os.path.join(output_folder_path, os.path.basename(fixed_image_path))
    sitk.WriteImage(fixed_image, fixed_image_output_path)

new_output_preprocessed="/workspaces/pilot_lymphoma/data/new_preprocessed"
associated_paths=associate_folders_with_files(cases_folders, file_paths)
associated_paths_dicts=list(map(create_path_dict, associated_paths))
associated_paths_dicts[1]
list(map(lambda p:resample_and_save_images(p, new_output_preprocessed),associated_paths_dicts))



# resampled=sitk.Resample(moving_image, fixed_image, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkBSpline, 0)

# associated_paths_dicts[1]


# given a dict with paths encoded as strings resample images from path stored in entries "file_tmtv" ,"pet_orig","ct_soft" to the image that is in the path that you can access from dict by key "pet_suvs".  Here example of the resampling is """resampled=sitk.Resample(moving_image, fixed_image, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkBSpline, 0)
# """ where fixed image would be image loaded from "pet_suvs" and moving image the other one, Hovewer before resampling you need to load each image from path for example like """     fixed_image=sitk.ReadImage(fixed_image_path)
#     moving_image=sitk.ReadImage(moving_image_path)""" In the end save the pet_suvs and resampled images in new folder (create it inside the folder given as argument by path "output_folder") and new folder name will be loaded from the dict under the key "folder_name"



# # ct_soft_pat_6_sudy_0.nii.gz  pet_orig_pat_6_sudy_0.nii.gz  pet_suvs_pat_6_sudy_0.nii.gz



# associated_paths[6]

# cases_folders
# file_paths