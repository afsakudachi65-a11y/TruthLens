import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from PIL import Image, ImageDraw

img = Image.new('RGB', (900, 350), color='#FFFFFF')
draw = ImageDraw.Draw(img)

text = (
    "BREAKING NEWS\n\n"
    "ISRO successfully launched the advanced Earth Observation and climate monitoring satellite\n"
    "from the Sriharikota spaceport today.\n\n"
    "Scientists confirm all initial orbital parameters are nominal and telemetry is healthy.\n"
    "Ground control in Bengaluru confirms successful solar array deployment."
)

draw.text((30, 40), text, fill='#000000')

os.makedirs('reports/screenshots', exist_ok=True)
img_path = os.path.abspath('reports/screenshots/sample_news_image.png')
img.save(img_path)
print("Saved test image to:", img_path)

import ocr_processor
with open(img_path, 'rb') as f:
    res = ocr_processor.extract_text_from_image(f.read(), 'sample_news_image.png')
print("OCR Success:", res["success"])
print("OCR Engine:", res.get("engine"))
print("Extracted Text:\n", res.get("extracted_text"))
