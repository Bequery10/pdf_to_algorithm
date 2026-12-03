from pdf2image import convert_from_path
import os
import hashlib


def get_file_hash(filepath):
    hasher = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):  # 1MB chunks
                hasher.update(chunk)
        return hasher.hexdigest()
    except (OSError, TimeoutError) as e:
        print(f"Warning: Could not hash {filepath}: {e}")
        return None


def convert():
    pdfs_folder = "pdfs"
    pdfs = [
        os.path.join(pdfs_folder, f)
        for f in os.listdir(pdfs_folder)
        if f.lower().endswith(".pdf")
    ]
    with open("processed_pdfs.txt", "r") as f:
        processed_hashes = {line.split(": ")[1].strip() for line in f.readlines()}
    for pdf_path in pdfs:
        try:
            hash_value = get_file_hash(pdf_path)
            if hash_value is None or hash_value in processed_hashes:
                continue
        except Exception as e:
            print(f"Skipping {pdf_path}: {e}")
            continue
        output_folder = "images/" + os.path.splitext(os.path.basename(pdf_path))[0]
        # Convert PDF to a list of PIL images
        images = convert_from_path(pdf_path)

        # Ensure output folder exists
        os.makedirs(output_folder, exist_ok=True)

        # Save each page as an image
        for i, image in enumerate(images):
            image_path = os.path.join(
                output_folder, f"{os.path.basename(pdf_path)} page_{i+1}.png"
            )
            image.save(image_path, "PNG")
            print(f"Saved: {image_path}")

    f.close()
    with open("processed_pdfs.txt", "w") as f:
        for pdf_path in pdfs:
            file_hash = get_file_hash(pdf_path)
            f.write(f"{pdf_path}: {file_hash}\n")
