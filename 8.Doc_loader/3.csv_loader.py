from langchain_community.document_loaders import CSVLoader

# give csv file path 
loader = CSVLoader(file_path='Social_Ads.csv')

docs = loader.load()

print(len(docs))
print(docs[1])

# docs will be a list of Document objects

#      loader = TextLoader("sample.txt")
#      docs = loader.load()
#  or  docs = loader.lazy_load()