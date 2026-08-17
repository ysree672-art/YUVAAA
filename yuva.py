import cv2
import numpy as np

# ---- 1. Load original (clean) image ----
IMAGE_PATH = r"C:\Users\Admin\Downloads\keerthi\cute cat.jpg"# Change to your image path

img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

# Check if image is loaded
if img is None:
    print("Error: Could not load image.")
    print("Check the image path and make sure the file exists.")
    exit()

# ---- 2. Add Gaussian noise ----
mean = 0
sigma = 25

gauss_noise = np.random.normal(mean, sigma, img.shape)

noisy_img = img.astype(np.float64) + gauss_noise
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

# ---- 3. Restore using Non-Local Means Denoising ----
restored_img = cv2.fastNlMeansDenoising(
    noisy_img,
    None,
    h=15,
    templateWindowSize=7,
    searchWindowSize=21
)

# ---- 4. Calculate PSNR ----
psnr_noisy = cv2.PSNR(img, noisy_img)
psnr_restored = cv2.PSNR(img, restored_img)

print(f"PSNR of Noisy Image     : {psnr_noisy:.2f} dB")
print(f"PSNR of Restored Image  : {psnr_restored:.2f} dB")

# ---- 5. Save Images ----
cv2.imwrite("Q5_original.jpg", img)
cv2.imwrite("Q5_noisy.jpg", noisy_img)
cv2.imwrite("Q5_restored.jpg", restored_img)

print("Done!")
print("Images saved successfully.")