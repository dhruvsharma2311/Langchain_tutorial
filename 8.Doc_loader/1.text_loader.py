from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

# give path of the text file
loader = TextLoader('cricket.txt', encoding='utf-8')

# load the text file as --> Document
docs = loader.load()

print(type(docs))      # prints list -> list of document objects

print(len(docs))       # prints 1 

print(type(docs[0]))   # prints document object

# document --> has 2 things  1) page_content  2) metadata
print(docs[0].page_content)

print(docs[0].metadata)

chain = prompt | model | parser

print(chain.invoke({'poem':docs[0].page_content}))

# docs will be a list of Document objects

#      loader = TextLoader("sample.txt")
#      docs = loader.load()
#  or  docs = loader.lazy_load() --> for fast loading

