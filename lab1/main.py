import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt


def read_gray_image(image_path):
    img = cv.imread(image_path)
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def to_frequency_domain(image):
    f = np.fft.fft2(image)
    return np.fft.fftshift(f)


def find_noise_points(spectrum, center_radius=2, threshold_factor=3.5):
    log_magnitude = np.log(1 + np.abs(spectrum))
    scaled = (log_magnitude / log_magnitude.max() * 255).astype(np.uint8)
    background = cv.medianBlur(scaled,9)
    difference = scaled.astype(np.float32) - background
    mask = difference > threshold_factor * np.std(difference)

    rows, cols = spectrum.shape
    cy, cx = rows // 2, cols // 2
    mask[cy - center_radius:cy + center_radius + 1, cx - center_radius:cx + center_radius + 1] = False
    ys, xs = np.where(mask)
    return ys, xs


def remove_noise(spectrum, ys, xs):
    clean = spectrum.copy()
    for y, x in zip(ys, xs):
        clean[y, x] = 0
    return clean


def to_spatial_domain(spectrum):
    f = np.fft.ifftshift(spectrum)
    img = np.real(np.fft.ifft2(f))
    return np.clip(img, 0, 255).astype(np.uint8)


def save_image(image, save_path):
    cv.imwrite(save_path, image)


def show_image_with_matplotlib(image, title):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.show()


if __name__ == '__main__':
    for i in range(5):
        path = "slika_" + str(i) + ".png"
        image = read_gray_image(path)
        spectrum = to_frequency_domain(image)
        ys, xs = find_noise_points(spectrum)
        clean_spectrum = remove_noise(spectrum, ys, xs)
        result = to_spatial_domain(clean_spectrum)
        save_image(result, "slika_" + str(i) + "_filtrirana.png")
        show_image_with_matplotlib(result, path + " - filtrirana")