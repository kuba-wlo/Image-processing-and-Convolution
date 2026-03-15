
import numpy as np

# Wykrywanie krawędzi

# Sobel
SOBEL_X = np.array([
    [ 1,  0, -1],
    [ 2,  0, -2],
    [ 1,  0, -1]
])

SOBEL_Y = np.array([
    [ 1,  2,  1],
    [ 0,  0,  0],
    [-1, -2, -1]
])

# Laplace
LAPLACE = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
])

# Scharr
SCHARR_X = np.array([
    [ 3,  0, -3],
    [10,  0,-10],
    [ 3,  0, -3]
])

SCHARR_Y = np.array([
    [ 3, 10,  3],
    [ 0,  0,  0],
    [-3,-10, -3]
])

# Prewitt
PREWITT_X = np.array([
    [ 1,  0, -1],
    [ 1,  0, -1],
    [ 1,  0, -1]
])

PREWITT_Y = np.array([
    [ 1,  1,  1],
    [ 0,  0,  0],
    [-1, -1, -1]
])

# Rozmywanie (Blurring

# Gauss 3x3 ~ 1/16 
GAUSSIAN_BLUR = (1.0 / 16.0) * np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
])

# Wyostrzanie (Sharpening)

SHARPEN = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
])

# Jądra do demozaikowania

DEMOSAIC_KERNEL_G = (1.0 / 4.0) * np.array([
    [0, 1, 0],
    [1, 4, 1],
    [0, 1, 0]
])

DEMOSAIC_KERNEL_RB = (1.0 / 4.0) * np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
])
