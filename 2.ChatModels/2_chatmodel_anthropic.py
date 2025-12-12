from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# choose the model type , temperature , max_tokens etc
model = ChatAnthropic(model='claude-3-5-sonnet-20241022')

result = model.invoke('What is the capital of India')

print(result.content)