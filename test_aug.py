import cv2
import matplotlib.pyplot as plt
import albumentations as A
import numpy as np

def read_image_unicode(path):
    try:
        with open(path, "rb") as f:
            img_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return None

augmenter = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.GaussNoise(var_limit=(10.0, 30.0), p=0.3),
    A.Affine(scale=(0.9, 1.1), translate_percent=(0.05, 0.1), rotate=(-10, 10), shear=(-5, 5), p=0.5),
    A.Perspective(scale=(0.02, 0.05), p=0.3),
])

img_path = "dataset/students/20235872/z7975573414844_bb26e6cd2edea8d2378305562c9b6445.jpg"

original_img = read_image_unicode(img_path)

if original_img is not None:
    import matplotlib
    matplotlib.use('Agg')
    
    plt.figure(figsize=(15, 8))
    
    # 1. Vẽ ảnh gốc
    plt.subplot(2, 3, 1)
    plt.imshow(original_img)
    plt.title("Anh goc (Original)")
    plt.axis("off")
    
    # 2. Sinh ra 5 ảnh tăng cường khác nhau
    for i in range(2, 7):
        aug_img = augmenter(image=original_img)["image"]
        plt.subplot(2, 3, i)
        plt.imshow(aug_img)
        plt.title(f"Tang cuong {i-1} (Augmented)")
        plt.axis("off")
        
    plt.tight_layout()
    output_path = "/Users/tahoangviet/.gemini/antigravity/brain/b4feb383-1fd9-4f08-9b57-cec123a1e5cc/augmentation_test.png"
    plt.savefig(output_path)
    print("Saved to", output_path)
else:
    print("Cannot find the image")
