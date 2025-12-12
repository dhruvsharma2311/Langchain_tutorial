from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch

model = ChatOpenAI(model="gpt-3.5-turbo")

# Translation chain
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate this text to English."),
    ("human", "{text}")
])
translate_chain = translate_prompt | model

# Branch
branch = RunnableBranch(
    (lambda x: not x["text"].isascii(), translate_chain),  # Non-English → translate
    (lambda x: True, model)  # English → process normally
)

# Run
print("English Input:", branch.invoke({"text": "I love programming!"}))
print("Spanish Input:", branch.invoke({"text": "Hola, cómo estás?"}))
