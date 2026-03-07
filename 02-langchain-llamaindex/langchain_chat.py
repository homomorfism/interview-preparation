"""
Conversational Chatbot using LangChain.

Demonstrates:
- ChatOpenAI model usage
- ConversationBufferMemory for maintaining chat history
- A simple chain combining prompt template + LLM + memory
"""

from dotenv import load_dotenv
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

load_dotenv()


def main():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    memory = ConversationBufferMemory(return_messages=True)

    chain = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=True,  # Shows the full prompt being sent — great for learning
    )

    print("LangChain Chatbot (type 'quit' to exit)")
    print("-" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break

        response = chain.invoke({"input": user_input})
        print(f"\nBot: {response['response']}")


if __name__ == "__main__":
    main()
