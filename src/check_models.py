import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(".env.test")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

print("Senin API anahtarına açık olan aktif modeller:")
for model in client.models.list().data:
    print("-", model.id)