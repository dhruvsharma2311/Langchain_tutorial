from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Route53.pdf')

# Each page is a Document object
docs = loader.load()

print(len(docs))       # no.of pages in pdf as len

print(docs[0].page_content)
print(docs[0].metadata)

# docs will be a list of Document objects

#      loader = TextLoader("sample.txt")
#      docs = loader.load()
#  or  docs = loader.lazy_load()