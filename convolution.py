
import numpy as np

def convolve2d(image, kernel):
    
    """
    Prosta konwolucja 2D z paddingiem zerowym.
    - Działa dla obrazów w skali szarości (2D) i dla RGB (3D).
    - Implementacja kanałowa dla RGB (każdy kanał osobno).
    - Zostawiamy tę samą logikę, co u kolegi, tylko czytelniej sformatowaną.
    """
    # Obsługa obrazów kolorowych (RGB: H x W x 3)
    if image.ndim == 3:
        h, w, channels = image.shape
        output = np.zeros_like(image, dtype=float)
        for ch in range(channels):
            output[:, :, ch] = convolve2d(image[:, :, ch], kernel)
        return output

    # Obraz 2D (szarość)
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape

    # Padding (dla nieparzystych wymiarów kernela)
    pad_h = k_h // 2
    pad_w = k_w // 2

    # Obraz z paddingiem zerowym
    padded = np.zeros((img_h + 2 * pad_h, img_w + 2 * pad_w), dtype=float)
    padded[pad_h:pad_h + img_h, pad_w:pad_w + img_w] = image

    # Wynik konwolucji
    output = np.zeros_like(image, dtype=float)

    # Splot (region * kernel -> suma)
    for i in range(img_h):
        for j in range(img_w):
            region = padded[i:i + k_h, j:j + k_w]
            output[i, j] = np.sum(region * kernel)

    return output


def normalize_image(img):
    
    """
    Normalizuje obraz (2D lub 3D) do zakresu 0..255 i zwraca uint8.
    """
    min_val = img.min()
    max_val = img.max()

    if max_val - min_val == 0:
        return np.zeros_like(img, dtype=np.uint8)

    norm_img = 255.0 * (img - min_val) / (max_val - min_val)
    return norm_img.astype(np.uint8)
