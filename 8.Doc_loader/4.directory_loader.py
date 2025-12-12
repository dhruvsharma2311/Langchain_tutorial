from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader 

# Load multiple file types from books folder
pdf_loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

txt_loader = DirectoryLoader(
    path = "books", 
    glob="*.txt",
    loader_cls=TextLoader
)

docs = pdf_loader.lazy_load() + txt_loader.lazy_load()

for document in docs:
    print(document.metadata)
    
# docs will be a list of Document objects

#      loader = TextLoader("sample.txt")
#      docs = loader.load()
#  or  docs = loader.lazy_load()