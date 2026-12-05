"""Quick health check for the Gemini API (google-genai SDK)."""

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key or api_key == "your_gemini_api_key_here":
    raise SystemExit("GEMINI_API_KEY is missing in .env")

client = genai.Client(api_key=api_key)
interaction = client.interactions.create(
    model="gemini-3.8-flash",
    input="Respond with exactly: READY",
)
print(interaction.output_text)
