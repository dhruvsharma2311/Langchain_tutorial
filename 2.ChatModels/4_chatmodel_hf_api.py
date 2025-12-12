# HuggingFaceEndpoint - used when we want to use the model using API
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# HuggingFaceEndpoint - takes 1) repo_id of the model  2) task to be performed
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

result = model.invoke("What is the capital of India")

print(result.content)

# open source Language models are freely available ( like hugging face )
# can be downloaded , modified , fine-tuned and deployed without restriction from a central provider