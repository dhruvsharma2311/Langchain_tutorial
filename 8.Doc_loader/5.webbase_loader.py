from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question','text']
)

parser = StrOutputParser()

# link of the single website
url_single = 'https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-sequoia-mc7x4hn-a/p/itmdc5308fa78421'

# links of multiple websites
url_multi = [
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Machine_learning"
]

loader = WebBaseLoader(url_multi)

docs = loader.load()

chain = prompt | model | parser

print(docs[0].page_content[:300])   # preview first 300 chars
print(docs[0].metadata)             # shows URL of the webpage

print(chain.invoke({'question':'What is the prodcut that we are talking about?', 'text':docs[0].page_content}))

# docs will be a list of Document objects

#      loader = TextLoader("sample.txt")
#      docs = loader.load()
#  or  docs = loader.lazy_load()