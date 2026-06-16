from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint,HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv
from urllib.parse import urlparse,parse_qs

load_dotenv()

#Document Loader

url = input("Enter YouTube URL: ")
    #parse url in parts
parsed = urlparse(url)
    #fetch the id which is also known as query 
video_id = parse_qs(parsed.query)["v"][0]
try:
    ytobject = YouTubeTranscriptApi()
    transcript_list = ytobject.fetch(video_id,languages=['en','hi'])
    #the newer transcript api gives objects insteas of dictionaries as previous dictionaries

    transcript = " ".join(data.text for data in transcript_list)

except TranscriptsDisabled:
    print("nothing")
    exit()

#Text Splitter

splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap= 16)
splitdata = splitter.create_documents([transcript])#this is used to create list of objects from a single string i.e transcript

# Vector Store

embeddingmodel = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

vectorstore = FAISS.from_documents(
    documents=splitdata,
    embedding=embeddingmodel
)
#vectorstore.save_local("faiss_index")  used to save the vectorstore content


#Retriever

multiretriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_type='similarity',search_kwargs={'k':5}),
    llm=model
)


#Prompt Creation and Augmentation

prompt = PromptTemplate(
    template="""
    You are a healpful assistant.
    Answer only from the provided transcript.
    If the context is insufficient, just say you dont know

    {context}
    Question: {question}
""",
input_variables=['context','question']
)


def content(retrieve_docs):
    content_text = "\n\n ".join(chunks.page_content for chunks in retrieve_docs)
    return content_text

# chains

parser = StrOutputParser()

generationchain = prompt | model | parser

parallelchain = RunnableParallel({
    'context':multiretriever | RunnableLambda(content),
    'question': RunnablePassthrough()
})
finalchain = parallelchain | generationchain

#finalchain.get_graph().print_ascii() to check the chain workflow

#Output Generation

res = finalchain.invoke(input("Enter ur doubt about the Video: "))
print(res)
