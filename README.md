# cartoon_identifier

A small Flask web app that identifies cartoon characters from uploaded JPG, PNG, or WEBP photos (up to 12 MB) using Pillow for in-memory image sanitization and Google Gemini (`gemini-3.5-flash-lite`) for structured JSON identification.

## Features

- Upload via button or drag-and-drop with instant local preview
- In-memory Pillow validation, orientation fix, resize (max 1024 px), and JPEG conversion with metadata (EXIF/GPS) stripped
- Structured 12-field JSON output via Pydantic and `google-genai`
- Clear error messages for unsupported files, files over 12 MB, missing API key, rate limits (429), network issues, and unavailable model errors
- Never stores uploaded images on disk and never exposes `GEMINI_API_KEY` to the browser

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Run the app:

```powershell
python app.py
```

Then open http://127.0.0.1:5000 in your browser.
