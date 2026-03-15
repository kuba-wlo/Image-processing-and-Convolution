
import numpy as np
from convolution import convolve2d
import kernels

def get_bayer_masks(height, width, pattern='RGGB'):
   
    """
    Tworzy binarne maski dla kanałów R, G, B zgodnie ze wzorem Bayera (RGGB).
    Zwraca: (mask_r, mask_g, mask_b) o wymiarach (H, W).
    """
    mask_r = np.zeros((height, width))
    mask_g = np.zeros((height, width))
    mask_b = np.zeros((height, width))

    for i in range(height):
        for j in range(width):
            if i % 2 == 0:              # wiersz parzysty
                if j % 2 == 0:
                    mask_g[i, j] = 1    # G
                else:
                    mask_r[i, j] = 1    # R
            else:                        # wiersz nieparzysty
                if j % 2 == 0:
                    mask_b[i, j] = 1    # B
                else:
                    mask_g[i, j] = 1    # G
    return mask_r, mask_g, mask_b


def demosaic_bayer(raw_image):
   
    """
    Demozaikowanie Bayera:
    - Mnożenie przez maski R/G/B,
    - Interpolacja kanałów przez konwolucję odpowiednimi jądrami,
    - Złożenie kanałów w obraz RGB.
    """
    h, w = raw_image.shape
    mask_r, mask_g, mask_b = get_bayer_masks(h, w)

    r_sparse = raw_image * mask_r
    g_sparse = raw_image * mask_g
    b_sparse = raw_image * mask_b

    r_interp = convolve2d(r_sparse, kernels.DEMOSAIC_KERNEL_RB)
    g_interp = convolve2d(g_sparse, kernels.DEMOSAIC_KERNEL_G)
    b_interp = convolve2d(b_sparse, kernels.DEMOSAIC_KERNEL_RB)

    rgb_image = np.stack([r_interp, g_interp, b_interp], axis=2)
    return rgb_image


def get_fuji_masks(height, width):
    
    """
    Tworzy binarne maski R/G/B dla wzoru Fuji X-Trans 6x6.
    """
    mask_r = np.zeros((height, width))
    mask_g = np.zeros((height, width))
    mask_b = np.zeros((height, width))

    # Wzór 6x6 (X-Trans)
    pattern = [
        "GBRGBR",
        "RGGBGG",
        "BGGRGG",
        "GBRGBR",
        "RGGBGG",
        "BGGRGG"
    ]

    for i in range(height):
        for j in range(width):
            c = pattern[i % 6][j % 6]
            if c == 'R':
                mask_r[i, j] = 1
            elif c == 'G':
                mask_g[i, j] = 1
            elif c == 'B':
                mask_b[i, j] = 1

    return mask_r, mask_g, mask_b


def visualize_mosaic(raw_image, mask_r, mask_g, mask_b):
    
    """
    Wizualizacja mozaiki (R/G/B) z zachowaniem jasności pikseli z surowego obrazu.
    """
    h, w = raw_image.shape
    vis = np.zeros((h, w, 3))

    vis[:, :, 0] = raw_image * mask_r
    vis[:, :, 1] = raw_image * mask_g
    vis[:, :, 2] = raw_image * mask_b

    return vis


def demosaic_fuji(raw_image):
   
    """
    Demozaikowanie Fuji X-Trans (prosta interpolacja uśredniająca 3x3).
    """
    h, w = raw_image.shape
    mask_r, mask_g, mask_b = get_fuji_masks(h, w)

    r_sparse = raw_image * mask_r
    g_sparse = raw_image * mask_g
    b_sparse = raw_image * mask_b

    kernel_fuji = np.ones((3, 3)) / 4.5 
    r_interp = convolve2d(r_sparse, kernel_fuji)
    g_interp = convolve2d(g_sparse, kernel_fuji)
    b_interp = convolve2d(b_sparse, kernel_fuji)

    # Normalizacja kanałów do [0..1]
    def normalize_channel(ch):
        return (ch - ch.min()) / (ch.max() - ch.min() + 1e-5)

    r_interp = normalize_channel(r_interp)
    g_interp = normalize_channel(g_interp)
    b_interp = normalize_channel(b_interp)

    return np.stack([r_interp, g_interp, b_interp], axis=2)
