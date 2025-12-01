import os
import openai
from memory import add_memory, get_memory
from vectorstore import VectorStore

# Use environment variable for key; leave placeholder otherwise
OPENAI_KEY = os.getenv('OPENAI_API_KEY', 'YOUR_OPENAI_KEY')
openai.api_key = OPENAI_KEY

vs = VectorStore()

def llm(prompt):
    # This function uses OpenAI ChatCompletion as a placeholder.
    # Replace with your preferred LLM or local server.
    res = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return res["choices"][0]["message"]["content"]

def main():
    print("RAG Chatbot Started (type 'exit' to quit)")
    user = "default_user"
    while True:
        msg = input("You: ").strip()
        if msg.lower() in ("exit", "quit"):
            break

        # retrieve memory
        long_term_memory = get_memory(user)

        # retrieve RAG docs
        docs = vs.search(msg)
        context = "\n".join(docs)

        prompt = f"""You are a knowledgeable AI.
Conversation memory:
{long_term_memory}

Relevant info from documents:
{context}

User message: {msg}
Answer clearly.
"""

        try:
            answer = llm(prompt)
        except Exception as e:
            answer = f"[LLM error: {e}]"
        print("AI:", answer)

        # store memory
        add_memory(user, msg)
        add_memory(user, answer)

if __name__ == '__main__':
    main()
