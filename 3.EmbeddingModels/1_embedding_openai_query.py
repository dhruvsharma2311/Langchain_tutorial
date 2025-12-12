from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

# to generate vector embedding of single query
result = embedding.embed_query("Delhi is the capital of India")

print(str(result))

# This is an ( Embedding Model ) --> converts text input into vector embedding (used for semantic search)