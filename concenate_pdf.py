from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from PIL import Image
import os
import re


def sort_key(filename):
    """Extract numeric page number for proper sorting"""
    basename = os.path.basename(filename)
    # Extract the PDF name and page number
    match = re.search(r"(.+?)\s+page_(\d+)\.png", basename)
    if match:
        pdf_name, page_num = match.groups()
        return (pdf_name, int(page_num))
    return (basename, 0)


def merge_pngs_to_pdf(png_folder, output_path):
    # Get all PNG files from the folder, sorted by PDF name then page number
    png_list = sorted(
        [
            os.path.join(png_folder, f)
            for f in os.listdir(png_folder)
            if f.lower().endswith(".png")
        ],
        key=sort_key,
    )

    if not png_list:
        print(f"No PNGs found in {png_folder}")
        return

    # Create PDF canvas
    c = canvas.Canvas(output_path, pagesize=letter)

    for png_file in png_list:
        print(f"Adding: {png_file}")

        # Get image dimensions
        img = Image.open(png_file)
        img_width, img_height = img.size

        # Scale to fit on letter page (maintaining aspect ratio)
        max_width, max_height = 8.5 * 72, 11 * 72  # Letter size in points
        scale = min(max_width / img_width, max_height / img_height)
        new_width = img_width * scale
        new_height = img_height * scale

        # Center on page
        x = (letter[0] - new_width) / 2
        y = (letter[1] - new_height) / 2

        # Draw image and create new page
        c.drawImage(png_file, x, y, width=new_width, height=new_height)
        c.showPage()

    c.save()
    print(f"PDF saved to: {output_path}")


# Usage
merge_pngs_to_pdf("images2", "images2/cmpe414_full.pdf")

