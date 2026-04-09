# Virtual Sight: Automated AR Pipeline

This project implements an automated Augmented Reality (AR) pipeline that programmatically detects billboard surfaces in various street scenes and seamlessly blends digital posters onto them, adjusting for perspective and ambient lighting.

## Project Overview

The goal of this project is to simulate real-world applications like dynamic digital-out-of-home (DOOH) advertising. The system identifies target surfaces without relying on hardcoded pixel coordinates and calculates the necessary lighting adjustments to make the inserted poster look natural under different environmental conditions (e.g., sunny days, shaded alleys, evening glare).

## Methodology

The pipeline is divided into three core tasks:
* **Automated Surface Detection:** Utilizes HSV color segmentation to handle varying weather and shadow conditions. Morphological cleaning is applied to ensure a solid mask, and vertices are programmatically extracted using contour approximation.
* **Dynamic Lighting Normalization:** Calculates the mean grayscale luminance of both the background environment and the poster. A dynamic Gamma correction is then applied via vectorized operations so the poster's intensity matches the specific scene.
* **Geometry & Blending:** A custom coordinate sorting mechanism organizes the vertices to compute a precise homography matrix. The digital poster is then perspective-warped and blended into the target scene using bitwise masking.

## Performance Analysis

The algorithm was evaluated across a dataset of diverse background scenarios. The pipeline successfully achieved accurate geometric alignment and realistic lighting integration for all scenes entirely programmatically, completely avoiding the use of manual coordinate hardcoding.

## Technologies

* Python
* OpenCV (Color Space Conversion, Morphological Operations, Geometric Warping)
* NumPy (Matrix Manipulations, Vectorized Statistical Calculations)
