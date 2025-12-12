from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableMap

model = ChatOpenAI(model="gpt-3.5-turbo")

# Prompts for different tasks
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize this text in one sentence."),
    ("human", "{text}")
])
sentiment_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the sentiment as Positive, Negative, or Neutral."),
    ("human", "{text}")
])
keywords_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract 3 important keywords from the text."),
    ("human", "{text}")
])

# RunnableMap
analysis_chain = RunnableMap({
    "summary": summary_prompt | model,
    "sentiment": sentiment_prompt | model,
    "keywords": keywords_prompt | model,
})

# Run
result = analysis_chain.invoke({"text": "LangChain is amazing, but sometimes debugging it can be frustrating."})
print(result)

# Analyze a paragraph to get summary + sentiment + keywords in one go.