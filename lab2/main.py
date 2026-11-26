import cv2
import numpy as np

def kvantizacija(slika):
    kvantizovana = np.zeros_like(slika)

    for donji in range(0, 256, 32):
        gornji = donji + 31
        nova_vrednost = donji + 16
        maska = (slika >= donji) & (slika <= gornji)
        kvantizovana[maska] = nova_vrednost

    return kvantizovana

img = cv2.imread('ulazna slika.png')

img_gaussian = cv2.GaussianBlur(img, (5, 5), 0)

img_edges = cv2.Canny(img_gaussian, 100, 150)

kernel = np.ones((3, 3), np.uint8)
img_edges_dilated = cv2.dilate(img_edges, kernel, iterations=1)

img_median = cv2.medianBlur(img, 7)

img_final = kvantizacija(img_median)

img_final[img_edges_dilated == 255] = [0, 0, 0]

cv2.imwrite('comic_izlaz.jpg', img_final)

slika_za_prikaz = cv2.resize(img_final, (0, 0), fx=0.5, fy=0.5)

cv2.imshow("Comic Filter", slika_za_prikaz)

cv2.waitKey(0)
cv2.destroyAllWindows()