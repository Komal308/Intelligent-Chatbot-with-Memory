import json
import os

MEMORY_FILE = "memory.json"

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=4)

def add_memory(user, text):
    memory = load_memory()
    history = memory.get(user, [])
    history.append(text)
    memory[user] = history
    save_memory(memory)

def get_memory(user):
    memory = load_memory()
    return "\n".join(memory.get(user, []))
