"""
OCR + LLM Invoice Extraction.

Two approaches:
1. Tesseract OCR -> raw text -> GPT extracts structured JSON
2. GPT-4 Vision -> directly reads the image and extracts structured JSON
"""

import argparse
import base64
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


EXTRACTION_PROMPT = """Extract the following fields from this invoice/receipt text and return valid JSON:

{
  "vendor_name": "string",
  "invoice_number": "string or null",
  "date": "YYYY-MM-DD or null",
  "items": [{"description": "string", "amount": number}],
  "total_amount": number,
  "currency": "string (e.g. USD, EUR)"
}

Be precise. If a field is not found, use null. For amounts, use numbers not strings.
"""


def ocr_with_tesseract(image_path: str) -> str:
    """Extract text from image using Tesseract OCR."""
    import pytesseract
    from PIL import Image

    image = Image.open(image_path)
    text = pytesseract.image_to_string(image)
    print(f"--- OCR Output ({len(text)} chars) ---")
    print(text[:500])
    print("---")
    return text


def extract_with_text(client: OpenAI, raw_text: str) -> dict:
    """Send OCR text to GPT for structured extraction."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": f"Invoice text:\n\n{raw_text}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(response.choices[0].message.content)


def extract_with_vision(client: OpenAI, image_path: str) -> dict:
    """Send image directly to GPT-4 Vision for extraction."""
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract invoice data from this image:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{image_b64}"},
                    },
                ],
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(response.choices[0].message.content)


def validate_output(data: dict) -> list[str]:
    """Basic validation of extracted fields."""
    errors = []
    required = ["vendor_name", "total_amount", "currency"]
    for field in required:
        if field not in data or data[field] is None:
            errors.append(f"Missing required field: {field}")
    if "total_amount" in data and data["total_amount"] is not None:
        if not isinstance(data["total_amount"], (int, float)):
            errors.append("total_amount should be a number")
    return errors


def main():
    parser = argparse.ArgumentParser(description="Extract structured data from invoice images")
    parser.add_argument("--image", required=True, help="Path to invoice image")
    parser.add_argument("--use-vision", action="store_true", help="Use GPT-4 Vision instead of Tesseract")
    args = parser.parse_args()

    client = OpenAI()

    if args.use_vision:
        print("Using GPT-4 Vision for direct image extraction...")
        result = extract_with_vision(client, args.image)
    else:
        print("Using Tesseract OCR + GPT extraction...")
        raw_text = ocr_with_tesseract(args.image)
        result = extract_with_text(client, raw_text)

    print("\n=== Extracted Data ===")
    print(json.dumps(result, indent=2))

    errors = validate_output(result)
    if errors:
        print("\n=== Validation Errors ===")
        for e in errors:
            print(f"  - {e}")
    else:
        print("\nValidation passed.")


if __name__ == "__main__":
    main()
