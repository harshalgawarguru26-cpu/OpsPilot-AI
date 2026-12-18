import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors


# Load environment variables from the .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. Please configure your .env file."
    )

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


def generate_response(prompt: str) -> str:
    """
    Sends a prompt to Gemini and returns the generated text.
    Handles Gemini API errors.
    """
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        return response.text

    except errors.APIError as exc:
        raise RuntimeError(
            f"Gemini API request failed: {exc}"
        ) from exc