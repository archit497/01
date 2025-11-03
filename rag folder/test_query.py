from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

def query_rag(user_input, retriever=None):
    """
    Try retrieving documents from vector store.
    If none are found, fall back to direct Gemini response.
    """
    results = []

    # Try retrieving from retriever (if provided)
    if retriever:
        try:
            results = retriever.similarity_search(user_input, k=3)
        except Exception as e:
            print(f"⚠️ Retriever error: {e}")
            results = []

    # If no docs found, fallback to pure Gemini
    if not results:
        print("⚠️ No similar documents found — using Gemini directly.\n")
        response = llm.invoke(user_input)
        print("🤖 Gemini:", response.content)
        return

    # If documents found, build context and ask Gemini
    context = "\n".join([r.page_content for r in results])
    prompt = (
        f"Use the following context to answer the question clearly and naturally:\n"
        f"{context}\n\n"
        f"Question: {user_input}"
    )
    response = llm.invoke(prompt)
    print("🤖 Gemini:", response.content)


if __name__ == "__main__":
    print("\n=== Manual Query Tester ===")
    print("Type your question below (or type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break

        # Here we don’t have a retriever yet, so just pass None
        query_rag(user_input, retriever=None)
