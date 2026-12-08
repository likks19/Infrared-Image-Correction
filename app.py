import numpy as np
import cv2
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from nonuniformity_correction import nonuniformity_correction, inspect_pixels, check_resolution

def pick_file():
    root = tk.Tk()
    root.withdraw()  # hide the main tkinter window
    path = filedialog.askopenfilename(
        title="Select your infrared image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.tiff *.tif *.bmp")]
    )
    root.destroy()
    return path

def pick_save_location():
    root = tk.Tk()
    root.withdraw()
    path = filedialog.asksaveasfilename(
        title="Save corrected image as",
        defaultextension=".png",
        filetypes=[("PNG image", "*.png")]
    )
    root.destroy()
    return path

def run(input_path: str, output_path: str, median_ksize: int = 3):
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        messagebox.showerror("Error", f"Could not open image:\n{input_path}")
        sys.exit(1)

    print(f"Loaded: {input_path}")
    check_resolution(img)

    denoised = cv2.medianBlur(img, median_ksize)
    print(f"Applied median filter (kernel size = {median_ksize})")

    corrected = nonuniformity_correction(denoised)
    corrected_u8 = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    inspect_pixels(img, corrected_u8)

    cv2.imwrite(output_path, corrected_u8)
    print(f"Saved corrected image to: {output_path}")
    messagebox.showinfo("Done!", f"Corrected image saved to:\n{output_path}")


if __name__ == "__main__":
    print("Select your input image...")
    input_path = pick_file()
    if not input_path:
        print("No file selected. Exiting.")
        sys.exit(0)

    print("Choose where to save the corrected image...")
    output_path = pick_save_location()
    if not output_path:
        print("No save location selected. Exiting.")
        sys.exit(0)

    run(input_path, output_path)
