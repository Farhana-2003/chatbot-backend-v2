import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

app = FastAPI()

origins = ["http://localhost:3000"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_name = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

class ChatPayload(BaseModel):
    text: str

# -------------------
# Persistent storage
# -------------------
HISTORY_FILE = "chat_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

chat_history = load_history()

# -------------------
# Routes
# -------------------
@app.get("/history")
async def get_history():
    return {"history": chat_history}

@app.post("/chat")
async def chat(payload: ChatPayload):
    user_msg = payload.text
    chat_history.append({"sender": "user", "message": user_msg})

    input_ids = tokenizer.encode(user_msg + tokenizer.eos_token, return_tensors="pt")
    chat_ids = model.generate(input_ids, max_length=1000, pad_token_id=tokenizer.eos_token_id)
    bot_msg = tokenizer.decode(chat_ids[:, input_ids.shape[-1]:][0], skip_special_tokens=True)

    chat_history.append({"sender": "bot", "message": bot_msg})

    save_history(chat_history)  # save after every message
    return {"history": chat_history}
