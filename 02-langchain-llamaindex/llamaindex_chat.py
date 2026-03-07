"""
Conversational Chatbot using LlamaIndex.

Demonstrates:
- LlamaIndex's ChatEngine with SimpleChatStore for memory
- Same functionality as the LangChain version for comparison
"""

from dotenv import load_dotenv
from llama_index.core.chat_engine import SimpleChatEngine
from llama_index.llms.openai import OpenAI

load_dotenv()


def main():
    llm = OpenAI(model="gpt-4o-mini", temperature=0.7)

    chat_engine = SimpleChatEngine.from_defaults(
        llm=llm,
        system_prompt="You are a helpful assistant. Be concise and friendly.",
    )

    print("LlamaIndex Chatbot (type 'quit' to exit)")
    print("-" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break

        response = chat_engine.chat(user_input)
        print(f"\nBot: {response}")


if __name__ == "__main__":
    main()
