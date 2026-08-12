# IMPORT REQUIRED MODULES AND LIBRARIES
import os
import cv2
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds, Window
from rasterio.transform import Affine, rowcol

# VERSIONS OF THE LIBRARIES
'''
Numpy 1.24.3 
Geopandas 0.13.2 
Matplotlib 3.7.5 
Rasterio 1.3.11
'''

# PREPARE FUNCTIONS

# Function to open raster file corresponding to the feature and extract DN values from it
def Clip_Diff(paths_list, year, patch, minx, miny, maxx, maxy, output_shape):
    
    # Find the path of pre and post image corresponding to the feature
    pre_img_path = next((f for f in paths_list if f'{str(year-1)}_{patch}' in os.path.basename(f)), None)
    post_img_path = next((f for f in paths_list if f'{str(year)}_{patch}' in os.path.basename(f)), None)
    
    # Open the image
    pre_img = rasterio.open(pre_img_path)
    post_img = rasterio.open(post_img_path)
    
    # Create bounding box for the feature
    pre_window = from_bounds(minx, miny, maxx, maxy, pre_img.transform)    
    post_window = from_bounds(minx, miny, maxx, maxy, post_img.transform)

    # Extract DN values from the bounding box
    pre_img_ = pre_img.read(window = pre_window, out_shape = (4, *output_shape), resampling = rasterio.enums.Resampling.bilinear).astype(float)
    post_img_ = post_img.read(window = post_window, out_shape = (4, *output_shape), resampling = rasterio.enums.Resampling.bilinear).astype(float)
    
    # Transpose the image so that the dimension would be (Row, Column, Band)
    pre_img = np.transpose(pre_img_, (1, 2, 0)).astype(np.float32)
    post_img = np.transpose(post_img_, (1, 2, 0)).astype(np.float32)
    diff_img = post_img - pre_img
    return pre_img, post_img, diff_img    # Return clipped image


# Function to normalize
def normal(dataset):
    dataset_normal = np.empty_like(dataset)    # Empty array to store normalised values
    
    # Loop through all polygons and normalize their tiles for pre, post, and diff arrays
    for i in range(dataset.shape[0]):    # Loop through each tile
        for b in range(dataset.shape[-1]):    # Loop through each band
        
            b_min = dataset[i, :, :, b].min()    # Take maximum value
            b_max = dataset[i, :, :, b].max()    # Take maximum value
        
            # Normalize the values
            if b_max > b_min: dataset_normal[i, :, :, b] = (dataset[i, :, :, b] - b_min) / (b_max - b_min)
            else: dataset_normal[i, :, :, b] = 0
    
    return dataset_normal

# Function to perform data augmentation
def augment(dataset):
    aug_list = []    # Create a list to store augmented images
    for array in dataset:
        aug_list.append(array)                                  # Original image
        aug_list.append(np.rot90(array, k = 1, axes = (0, 1)))  # 90 degree rotated image
        aug_list.append(np.rot90(array, k = 2, axes = (0, 1)))  # 180 degree rotated image
        aug_list.append(np.rot90(array, k = 3, axes = (0, 1)))  # 270 degree rotated image
        aug_list.append(np.flipud(array))                       # Vertically flipped image
        aug_list.append(np.fliplr(array))                       # Horizontally flipped image
    
    # Stack the list into array and permutate to shuffle the images
    aug_array_ = np.stack(aug_list)
    aug_array = aug_array_[np.random.permutation(aug_array_.shape[0])]

    return aug_array

# READ THE FILES

# Read Landslide Polygons (Prepared manually from study area. Type: Polygon GeoJSON)
polygons_path = "D:\Landslide_Polygons.geojson"
polygons = gpd.read_file(polygons_path)    # Read the polygons
polygon_count = len(polygons)    # Get the number of polygons in it

# Read Non-Landslide Points (Prepared manually from study area. Type: Point GeoJSON)
points_path = "D:\Non-Landslide_Points.geojson"
points = gpd.read_file(points_path)
point_count = len(points)

# Obtain the paths of all satellite images of study area
img_folder = "D:\PlanetScope"
img_paths = []

for root, dir, files in os.walk(img_folder):
    for file in files:
        if file.endswith('.tif'):    # Format: TIF
            img_paths.append(f'{root}\\{file}')

print(point_count, polygon_count)

# PREPARE THE PARAMETERS AND ARRAYS TO STORE DATA

# Define the output mask size and resolution
output_shape = (128, 128)  # rows, columns
pixel = 3  # Pixel size in meters
total_width = output_shape[1] * pixel
total_height = output_shape[0] * pixel

# Arrays to store the mask and tile for each landslide polygon
mask_array_Y = np.zeros((polygon_count, *output_shape, 1), dtype=np.uint8)
pre_img_array_Y = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)
post_img_array_Y = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)
diff_array_Y = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)

# Arrays to store the mask and tile for each non-landslide point
mask_array_N = np.zeros((polygon_count, *output_shape, 1), dtype=np.uint8)
pre_img_array_N = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)
post_img_array_N = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)
diff_array_N = np.zeros((polygon_count, *output_shape, 4), dtype=np.float32)

# DATA EXTRACTION AND MASK CREATION - LANDSLIDES

# Loop through the landslide polygons
for i, polygon in enumerate(polygons.geometry):
    
### Mask Creation ###

    # Create a mask for the polygon centered within the 128x128 array
    bounds = polygon.bounds
    width, height = output_shape
    minx, miny, maxx, maxy = bounds
    polygon_width = maxx - minx
    polygon_height = maxy - miny

    # Adjust bounds to place polygon in the center if it fits within 128x128
    if polygon_width <= width * pixel and polygon_height <= height * pixel:
        center_x = (minx + maxx) / 2
        center_y = (miny + maxy) / 2
        minx = center_x - (width * pixel) / 2
        maxx = center_x + (width * pixel) / 2
        miny = center_y - (height * pixel) / 2
        maxy = center_y + (height * pixel) / 2
    
    # Handle MultiPolygon and Polygon cases separately
    else:
        if polygon.geom_type == 'Polygon':    # For simple polygons, get the highest (topmost) point
            top_edge_y = max(polygon.exterior.coords, key=lambda coord: coord[1])[1]
        
        elif polygon.geom_type == 'MultiPolygon':    # For MultiPolygons, iterate over the individual polygons and find the topmost point
            top_edge_y = max(max(p.exterior.coords, key=lambda coord: coord[1])[1] for p in polygon.geoms) 
           
            # Set bounds for placing the top corner of the polygon at the mask's top edge
            maxy = top_edge_y  # The topmost y-coordinate
            miny = maxy - height * pixel  # Adjust bottom boundary based on mask height
            minx = minx  # Keep the left edge aligned with the polygon's minx
            maxx = minx + width * pixel  # Set the right edge based on mask width

    # Define the transform and window for extracting this region
    transform = Affine.translation(minx, maxy) * Affine.scale(pixel, -pixel)
    
    # Create the binary mask for this polygon
    mask = geometry_mask([polygon], transform = transform, invert = True, out_shape = output_shape, all_touched = True).astype(np.uint8)
    
### Data Extraction ###

    # Take the tile number and year
    tile = polygons.loc[i, 'Tile'];    year = polygons.loc[i, 'Year']

    pre_img_Y, post_img_Y, diff_Y = Clip_Diff(img_paths, year, tile, minx, miny, maxx, maxy, output_shape)
    
    # Save results to the prepared empty arrays
    pre_img_array_Y[i] = pre_img_Y
    post_img_array_Y[i] = post_img_Y
    diff_array_Y[i] = diff_Y
    mask_array_Y[i, :, :, 0] = mask

# Verify shapes
print("Pre Image Array Shape:", pre_img_array_Y.shape)  # Should be (num_polygons, 128, 128, 4)
print("Post Image Array Shape:", post_img_array_Y.shape)  # Should be (num_polygons, 128, 128, 4)
print("Difference Array Shape:", diff_array_Y.shape)  # Should be (num_polygons, 128, 128, 4))
print("Mask Array Shape:", mask_array_Y.shape)  # Should be (num_polygons, 128, 128, 1)

# DATA EXTRACTION - NON LANDSLIDES

# Loop through the landslide polygons
for i, point in enumerate(points.geometry):
    
     # Extract the point coordinates
    mid_x, mid_y = point.x, point.y

    # Calculate the bounding box around the point
    width, height = output_shape
    minx = mid_x - (width * pixel) / 2
    maxx = mid_x + (width * pixel) / 2
    miny = mid_y - (height * pixel) / 2
    maxy = mid_y + (height * pixel) / 2

    # Take the tile number and year
    tile = points.loc[i, 'Patch'];    year = points.loc[i, 'Year']

    pre_img_N, post_img_N, diff_N = Clip_Diff(img_paths, year, tile, minx, miny, maxx, maxy, output_shape)
    
    # Save results to the prepared empty arrays
    pre_img_array_N[i] = pre_img_N
    post_img_array_N[i] = post_img_N
    diff_array_N[i] = diff_N

# Verify shapes
print("Pre Image Array Shape:", pre_img_array_N.shape)  # Should be (num_polygons, 128, 128, 4)
print("Post Image Array Shape:", post_img_array_N.shape)  # Should be (num_polygons, 128, 128, 4)
print("Difference Array Shape:", diff_array_N.shape)  # Should be (num_polygons, 128, 128, 4))
print("Mask Array Shape:", mask_array_N.shape)  # Should be (num_polygons, 128, 128, 1)

# NORMALIZE THE TILES

# Landslides
pre_img_normal_Y = normal(pre_img_array_Y)
post_img_normal_Y = normal(post_img_array_Y)
diff_normal_Y = normal(diff_array_Y)

# Non-Landslides
pre_img_normal_N = normal(pre_img_array_N)
post_img_normal_N = normal(post_img_array_N)
diff_normal_N = normal(diff_array_N)

# SPLIT THE DATA INTO TRAINING AND TEST SETS

# Training data
train_img_Y = post_img_normal_Y[:-20];    train_img_N = post_img_normal_N[:-20]
train_diff_Y = diff_normal_Y[:-20];   train_diff_N = diff_normal_N[:-20] 
train_mask_Y = mask_array_Y[:-20];    train_mask_N = mask_array_N[:-20]

# Test data

test_img_Y = post_img_normal_Y[-20:];    test_img_N = post_img_normal_N[-20:]
test_diff_Y = diff_normal_Y[-20:];   test_diff_N = diff_normal_N[-20:] 
test_mask_Y = mask_array_Y[-20:];    test_mask_N = mask_array_N[-20:]

# STACK THE DATASETS TOGETHER

# Train Data
train_dataset_Y = np.concatenate((train_img_Y, train_diff_Y, train_mask_Y), axis = 3)
train_dataset_N = np.concatenate((train_img_N, train_diff_N, train_mask_N), axis = 3)

# Test Data
test_dataset_Y = np.concatenate((test_img_Y, test_diff_Y, test_mask_Y), axis = 3)
test_dataset_N = np.concatenate((test_img_N, test_diff_N, test_mask_N), axis = 3)

# AUGMENT THE DATASETS

# Train Data
train_aug_Y = augment(train_dataset_Y)
train_aug_N = augment(train_dataset_N)

# Test Data
test_aug_Y = augment(test_dataset_Y)
test_aug_N = augment(test_dataset_N)


# STORE THE AUGMENTED IMAGERY, DIFFERENCES AND MASKS IN SEPARATE ARRAYS

# Train Data
train_img_aug_Y = train_aug_Y[:,:,:,0:4];    train_diff_aug_Y = train_aug_Y[:,:,:,4:8];    train_mask_aug_Y = train_aug_Y[:,:,:,8:9]
train_img_aug_N = train_aug_N[:,:,:,0:4];    train_diff_aug_N = train_aug_N[:,:,:,4:8];    train_mask_aug_N = train_aug_N[:,:,:,8:9]

# Test Data
test_img_aug_Y = test_aug_Y[:,:,:,0:4];    test_diff_aug_Y = test_aug_Y[:,:,:,4:8];    test_mask_aug_Y = test_aug_Y[:,:,:,8:9]
test_img_aug_N = test_aug_N[:,:,:,0:4];    test_diff_aug_N = test_aug_N[:,:,:,4:8];    test_mask_aug_N = test_aug_N[:,:,:,8:9]

# COMBINE DATASETS WITH LANDSLIDES AND WITHOUT LANDSLIDES

# Train Data
train_img_aug_list = [];    train_diff_aug_list = [];    train_mask_aug_list = []

for i in range(train_img_aug_Y.shape[0]):
    train_img_aug_list.append(train_img_aug_Y[i])
    train_img_aug_list.append(train_img_aug_N[i])
    
    train_diff_aug_list.append(train_diff_aug_Y[i])
    train_diff_aug_list.append(train_diff_aug_N[i])

    train_mask_aug_list.append(train_mask_aug_Y[i])
    train_mask_aug_list.append(train_mask_aug_N[i])

train_img_aug_ = np.stack(train_img_aug_list)
train_diff_aug_ = np.stack(train_diff_aug_list)
train_mask_aug_ = np.stack(train_mask_aug_list)

# Test Data
test_img_aug_list = [];    test_diff_aug_list = [];    test_mask_aug_list = []

for i in range(test_img_aug_Y.shape[0]):
    
    test_img_aug_list.append(test_img_aug_Y[i])
    test_img_aug_list.append(test_img_aug_N[i])
    
    test_diff_aug_list.append(test_diff_aug_Y[i])
    test_diff_aug_list.append(test_diff_aug_N[i])

    test_mask_aug_list.append(test_mask_aug_Y[i])
    test_mask_aug_list.append(test_mask_aug_N[i])

test_img_aug_ = np.stack(test_img_aug_list)
test_diff_aug_ = np.stack(test_diff_aug_list)
test_mask_aug_ = np.stack(test_mask_aug_list)

# PERFORM PERMUTATION TO ARRANGE RANDOMLY

# Stack images, differences, and masks together
train_data_ = np.concatenate((train_img_aug_, train_diff_aug_, train_mask_aug_), axis = 3)
test_data_ = np.concatenate((test_img_aug_, test_diff_aug_, test_mask_aug_), axis = 3)

# Perform permutation
train_data = train_data_[np.random.permutation(train_data_.shape[0])]
test_data = test_data_[np.random.permutation(test_data_.shape[0])]

# Store variables in different arrays
train_img_aug = train_data[:,:,:,0:4];    train_diff_aug = train_data[:,:,:,4:8];    train_mask_aug = train_data[:,:,:,8:9]
test_img_aug = test_data[:,:,:,0:4];    test_diff_aug = test_data[:,:,:,4:8];    test_mask_aug = test_data[:,:,:,8:9]

# SAVE THE DATA
np.save('D:\Train_Img.npy', train_img_aug)
np.save('D:\Train_Diff.npy', train_diff_aug)
np.save('D:\Train_Mask.npy', train_mask_aug)
np.save('D:\Test_Img.npy', test_img_aug)
np.save('D:\Test_Diff.npy', test_diff_aug)
np.save('D:\Test_Mask.npy', test_mask_aug)