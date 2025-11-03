import os
from fastapi import FastAPI
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage
import uvicorn

# =============================
# 1️⃣ Load environment variables
# =============================
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "youtube_rag")

# =============================
# 2️⃣ Initialize clients
# =============================
app = FastAPI()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
client = MongoClient(MONGODB_URI)
db = client[DB_NAME]
collection = db["videos"]

# =============================
# 3️⃣ FastAPI Models
# =============================
class Query(BaseModel):
    question: str

class YouTubeVideo(BaseModel):
    url: str


# =============================
# 4️⃣ Gemini Functions
# =============================
def analyze_youtube_video(url: str):
    """Use Gemini to summarize and extract info from YouTube videos."""
    prompt = f"""
    You are an AI assistant specialized in analyzing YouTube videos.
    Analyze this YouTube video:
    {url}

    Tasks:
    1. Extract video title (if available).
    2. Extract video description.
    3. Summarize the main content.
    4. Identify key themes, topics, or keywords (especially AI-related ones).
    5. Return output as clean JSON in this format:

    {{
        "title": "...",
        "description": "...",
        "summary": "...",
        "keywords": ["...", "..."]
    }}
    """

    result = llm.invoke([HumanMessage(content=prompt)])
    return result.content


def ask_gemini(question: str):
    """Generic Q&A with Gemini."""
    result = llm.invoke([HumanMessage(content=question)])
    return result.content


# =============================
# 5️⃣ MongoDB operations
# =============================
def store_video_data(url, data):
    existing = collection.find_one({"url": url})
    if existing:
        collection.update_one({"url": url}, {"$set": {"gemini_output": data}})
        print(f"🔁 Updated existing entry for {url}")
    else:
        collection.insert_one({"url": url, "gemini_output": data})
        print(f"✅ Saved new video data for {url}")


def get_video_data(url):
    record = collection.find_one({"url": url})
    return record["gemini_output"] if record else None


# =============================
# 6️⃣ API Endpoints
# =============================
@app.post("/ask/")
def ask_api(q: Query):
    answer = ask_gemini(q.question)
    return {"answer": answer}

@app.post("/analyze_youtube/")
def analyze_api(video: YouTubeVideo):
    existing = get_video_data(video.url)
    if existing:
        return {"message": "Already in database", "data": existing}
    summary = analyze_youtube_video(video.url)
    store_video_data(video.url, summary)
    return {"message": "Video analyzed", "data": summary}


# =============================
# 7️⃣ CLI Mode
# =============================
def run_cli():
    print("\n🎬 YouTube AI Video Summarizer & Chat (Gemini 2.5 Flash)")
    print("=========================================================")
    print("Type a question or paste a YouTube URL.")
    print("Type 'exit' anytime to quit.\n")

    while True:
        user_input = input("USER: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        # Check if input looks like a YouTube URL
        if "youtube.com" in user_input or "youtu.be" in user_input:
            url = user_input
            existing = get_video_data(url)
            if existing:
                print("✅ Already analyzed. Fetching from DB...")
                print(f"GEMINI: {existing}\n")
            else:
                print("⏳ Analyzing video via Gemini...")
                try:
                    summary = analyze_youtube_video(url)
                    store_video_data(url, summary)
                    print(f"GEMINI: {summary}\n")
                except Exception as e:
                    print(f"❌ Error analyzing video: {e}\n")
        else:
            # Normal Gemini Q&A
            try:
                response = ask_gemini(user_input)
                print(f"GEMINI: {response}\n")
            except Exception as e:
                print(f"❌ Error: {e}\n")


# =============================
# 8️⃣ Entry point
# =============================
if __name__ == "__main__":
    mode = input("\nRun as (1) API server or (2) CLI chat? [1/2]: ").strip()
    if mode == "1":
        uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    else:
        run_cli()
