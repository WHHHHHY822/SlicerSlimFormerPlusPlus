cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(SlimFormerPlusPlus)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/WHHHHHY822/SlicerSlimFormerPlusPlus")
set(EXTENSION_CATEGORY "Segmentation")
set(EXTENSION_CONTRIBUTORS "Yang Hong (University of Exeter)")
set(EXTENSION_DESCRIPTION "Automatic segmentation of 9 abdominal organs in CT with SlimFormer++ (Mamba-free implementation), on the CPU. Trained on AbdomenAtlas 1.0, a public set of 5,195 abdominal CT scans. With 6.0 M parameters and 482 GFLOPs per 128x128x128 input, SlimFormer++ has about a tenth of the parameters and a fifth of the computation of the smallest network it was compared with (STU-Net, nnU-Net ResEnc L, MedNeXt), and the highest mean Dice (85.1 %) on 743 TotalSegmentator CT scans not used for training. The Slicer module is under the Apache License 2.0; the network definition is under the SlimFormer++ Noncommercial Research License 1.0 and the network weights under CC BY-NC-SA 4.0 (noncommercial use only). Not for clinical use.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/WHHHHHY822/SlicerSlimFormerPlusPlus/main/SlimFormerPlusPlus.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/WHHHHHY822/SlicerSlimFormerPlusPlus/main/Screenshots/Screenshot01.png")
set(EXTENSION_DEPENDS "PyTorch NNUNet")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(SlimFormerPlusPlus)
## NEXT_MODULE

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
