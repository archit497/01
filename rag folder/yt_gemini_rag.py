import os
from dotenv import load_dotenv
from pymongo import MongoClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage

# ======================
# Load environment
# ======================
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "youtube_rag")

# ======================
# Initialize clients
# ======================
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
client = MongoClient(MONGODB_URI)
db = client[DB_NAME]
collection = db["videos"]

# ======================
# Analyze YouTube video
# ======================
def analyze_youtube_video(url: str):
    """
    Uses Gemini 1.5 Flash to analyze a YouTube video by URL.
    Returns structured summary JSON text.
    """
    prompt = f"""
    Analyze the following YouTube video:
    URL: {url}

    Tasks:
    1. Retrieve or summarize the spoken transcript and main content.
    2. Include video title and description (if accessible).
    3. Extract key phases or sections (like intro, topic1, conclusion).
    4. Return everything in clean JSON format:
    {{
        "title": "...",
        "description": "...",
        "summary": "...",
        "key_phases": ["...", "..."]
    }}
    """

    result = llm.invoke([HumanMessage(content=prompt)])
    return result.content


# ======================
# Store in MongoDB
# ======================
def store_video_data(url, data):
    doc = {"url": url, "gemini_output": data}
    collection.insert_one(doc)
    print(f"✅ Video data saved for {url}")


# ======================
# Retrieve context
# ======================
def get_context(url):
    record = collection.find_one({"url": url})
    if not record:
        return None
    return record["gemini_output"]


# ======================
# Ask Gemini questions
# ======================
def ask_gemini(context, question):
    prompt = f"""
    You are a helpful AI assistant. Use the following video context to answer.

    Context:
    {context}

    Question: {question}

    Answer naturally and clearly.
    """
    result = llm.invoke([HumanMessage(content=prompt)])
    return result.content


# ======================
# CLI App
# ======================
def main():
    print("🎬 YouTube RAG Chat with Gemini 1.5 Flash 🎬")
    print("==============================================")

    url = input("\n🔗 Enter YouTube URL: ").strip()

    existing = collection.find_one({"url": url})
    if existing:
        print("✅ Video already in database.")
        context = existing["gemini_output"]
    else:
        print("⏳ Fetching and analyzing via Gemini...")
        context = analyze_youtube_video(url)
        store_video_data(url, context)

    print("\n🎯 You can now chat with this video!")
    print("Type 'exit' anytime to quit.\n")

    while True:
        q = input("💬 You: ")
        if q.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        answer = ask_gemini(context, q)
        print(f"🤖 Gemini: {answer}\n")


if __name__ == "__main__":
    main()
