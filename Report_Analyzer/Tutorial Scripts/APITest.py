import openai
import os
from dotenv import load_dotenv

load_dotenv()

openai.api_key = os.getenv("OPEN_ROUTER_KEY")  # From .env
openai.api_base = "https://openrouter.ai/api/v1"

response = openai.ChatCompletion.create(
    model="deepseek/deepseek-r1:free",
    messages=[
        {"role": "user", "content": "hair loss"}
    ]
)

print(response["choices"][0]["message"]["content"])



