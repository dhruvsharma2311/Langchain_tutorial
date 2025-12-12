from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# initialize the model
model = ChatOpenAI()

# sequence of messages as follows: first System Message --> then Human Message --> lastly AI message
messages=[
    SystemMessage(content='You are a helpful ai assistant'),
    HumanMessage(content='Tell me about LangChain')
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)

# 3 types of messages in langchain :
# i)  System Message - Always sent at the beginning of the conversation. Role: Set behavior, rules, and personality of the model. 
# ii)  Human Message - prompt given by the user
# iii)  AI Message - response given by the model