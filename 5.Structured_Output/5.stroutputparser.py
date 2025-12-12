from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


model = ChatOpenAI()

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

# 2nd prompt -> summary of 5 line
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

# template1 ke prompt ko model mei pass kiya fir model ke O/P ko Parser mei pass kro jo metadata hata dega 
# pass the O/P of parser to template2 ko model mei pass then again apply parser 

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})

# print only the string ouput without any metadata
print(result)
