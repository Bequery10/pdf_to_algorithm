import pdf_to_images
import ai_utils
import asyncio
import time


async def main():
    pdf_to_images.convert()
    model = ai_utils.AIUtils()
    result = await model.get_algorithms("KMeans")
    print(result)


if __name__ == "__main__":
    start = time.perf_counter()
    try:
        asyncio.run(main())
    finally:
        print(f"Time taken: {time.perf_counter() - start:.2f} seconds")
