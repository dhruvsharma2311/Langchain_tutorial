from langchain_openai import OpenAI
from dotenv import load_dotenv

# .env se api_key laake current file mei load krta hai
load_dotenv()

# choose the model type , temperature , max_tokens etc
llm = OpenAI(model='gpt-3.5-turbo-instruct')

# invoke fuction ke ander ek prompt dena hai in string 
result = llm.invoke("What is the capital of India")

print(result)