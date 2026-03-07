# OCR & Document Understanding

## What This Does

This project extracts text from scanned documents (images/PDFs) using OCR, then uses an LLM to extract structured data (JSON) from the raw text. This is a common pattern for processing invoices, receipts, contracts, and other business documents.

### Pipeline

1. **OCR** — Extract raw text from an image using Tesseract (local) or AWS Textract (cloud)
2. **LLM Extraction** — Pass the raw text to GPT with a structured prompt to extract fields
3. **Validation** — Verify the extracted JSON has the expected fields and types

### OCR Tools Comparison

| Tool | Pros | Cons |
|------|------|------|
| **Tesseract** | Free, local, no API costs | Lower accuracy on complex layouts |
| **AWS Textract** | High accuracy, table extraction | Costs money, requires AWS account |
| **Azure Document Intelligence** | Pre-built models for invoices, receipts | Costs money, requires Azure account |
| **GPT-4 Vision** | Can "read" images directly, no separate OCR step | Higher cost per request |

## Setup

```bash
# Tesseract OCR (local, free)
brew install tesseract

# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# Extract structured data from a scanned invoice image
python extract_invoice.py --image sample_invoice.png

# Or use GPT-4 Vision directly (no Tesseract needed)
python extract_invoice.py --image sample_invoice.png --use-vision
```

You can use any invoice/receipt image. A sample is not included — take a photo of a receipt or download a sample invoice image.

## Interview Talking Points

- How would you handle low-quality scans or handwritten text?
- When would you use Tesseract vs a cloud OCR service?
- How do you validate LLM-extracted structured data?
- How does your CV/vision experience inform your approach to document processing?
