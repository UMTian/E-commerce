import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from project root .env
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=str(env_path))

print("Environment variables loaded.")
print("GROQ_API_KEY present:", "Yes" if os.getenv('GROQ_API_KEY') else "No")
