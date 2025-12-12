from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('dl-curriculum.pdf')

docs = loader.load()

# initalizing the text splitter
splitter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)
# split into documnet objects
result = splitter.split_documents(docs)   # this also returns a list of documents

# Create documents from a list of texts and returns --> a list of documents
result_doc  = splitter.create_documents("Input: a list of texts")

print(result[1].page_content)