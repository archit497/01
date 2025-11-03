from pymongo import MongoClient

uri= "mongodb+srv://architsharma0012_db_user:archit@cluster1.gqm47wk.mongodb.net/youtube_rag?retryWrites=true&w=majority&authSource=admin"
client = MongoClient(uri)

try:
    client.admin.command('ping')
    print("✅ Connected successfully to MongoDB!")
except Exception as e:
    print("❌ Connection failed:", e)