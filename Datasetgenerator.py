import os
import cv2
import numpy as np
import random
from tqdm import tqdm

# Configuration

SAVE_DIR = "dataset"
NUM_IMAGES_PER_DIGIT = 100
IMG_SIZE = 28

# Create folder structure
for split in ["train", "test"]:
    for digit in range(10):
        os.makedirs(
            os.path.join(SAVE_DIR, split, str(digit)),
            exist_ok=True
        )


def generate_digit(digit):
    """
    Generate one handwritten-like digit image.
    """

    # White background
    img = np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 255

    # Random OpenCV font
    font = random.choice([
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_TRIPLEX
    ])

    # Random font size
    font_scale = random.uniform(0.8, 1.4)

    # Random thickness
    thickness = random.randint(1, 3)

    # Calculate text size
    (text_w, text_h), baseline = cv2.getTextSize(
    str(digit),
    font,
    font_scale,
    thickness
    )

    # Reduce font size if it doesn't fit
    while text_w >= IMG_SIZE - 4 or text_h >= IMG_SIZE - 4:
        font_scale *= 0.9
        (text_w, text_h), baseline = cv2.getTextSize(
            str(digit),
            font,
            font_scale,
            thickness
        )

    x = random.randint(
        2,
        IMG_SIZE - text_w - 2
    )

    y = random.randint(
        text_h + 2,
        IMG_SIZE - 2
    )

    # Draw digit
    cv2.putText(
        img,
        str(digit),
        (x, y),
        font,
        font_scale,
        (0,),
        thickness,
        cv2.LINE_AA
    )

    # Random rotation
    angle = random.uniform(-20, 20)

    M = cv2.getRotationMatrix2D(
        (IMG_SIZE / 2, IMG_SIZE / 2),
        angle,
        1.0
    )

    img = cv2.warpAffine(
        img,
        M,
        (IMG_SIZE, IMG_SIZE),
        borderValue=255
    )

    # Add Gaussian noise
    noise = np.random.normal(
        0,
        10,
        (IMG_SIZE, IMG_SIZE)
    )

    img = img.astype(np.float32)
    img += noise

    img = np.clip(img, 0, 255).astype(np.uint8)

    # Random blur
    if random.random() > 0.5:
        img = cv2.GaussianBlur(
            img,
            (3, 3),
            0
        )

    return img


# Generate Dataset


for split, num_images in [
    ("train", int(NUM_IMAGES_PER_DIGIT * 0.9)),
    ("test", int(NUM_IMAGES_PER_DIGIT * 0.1))
]:

    print(f"\nGenerating {split} dataset...")

    for digit in range(10):

        folder = os.path.join(
            SAVE_DIR,
            split,
            str(digit)
        )

        for i in tqdm(
            range(num_images),
            desc=f"{split} Digit {digit}"
        ):

            image = generate_digit(digit)

            filename = os.path.join(
                folder,
                f"digit_{i}.png"
            )

            cv2.imwrite(
                filename,
                image
            )

print("\nDataset Generated Successfully!")