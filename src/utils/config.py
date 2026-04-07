import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is not set. Please add it to your .env file."
    )

if not SERPAPI_API_KEY:
    raise ValueError(
        "SERPAPI_API_KEY is not set. Please add it to your .env file."
    )
