from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

# format_instruction is an additional instruction send by you to the llm 
# regarding how you want your ouput to be like json ,csv etc
# format_instruction - is a partial variable because yeh hume user nhi bta rha parser bta rha hai
template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser

# without chaining --> prompt = template.invoke()
#                  --> result = model.ivoke(prompt)
#                  --> final = parser.parse(result.content)

result = chain.invoke({'topic':'black hole'})

print(result)
