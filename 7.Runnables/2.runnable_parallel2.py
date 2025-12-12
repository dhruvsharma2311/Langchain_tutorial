from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

model = ChatOpenAI(model="gpt-3.5-turbo")

# Translation chain
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the following text to French."),
    ("human", "{text}")
])
translate_chain = translate_prompt | model

# Sentiment analysis chain
sentiment_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the sentiment of this text as Positive, Negative, or Neutral."),
    ("human", "{text}")
])
sentiment_chain = sentiment_prompt | model

# Parallel runnable
multi_task = RunnableParallel({
    'translation':translate_chain,
    'sentiment':sentiment_chain
})

# Run
input_text = "I absolutely love using AI, it makes life so much easier!"
result = multi_task.invoke({"text": input_text})

print("French Translation:", result["translation"].content)
print("Sentiment:", result["sentiment"].content)
