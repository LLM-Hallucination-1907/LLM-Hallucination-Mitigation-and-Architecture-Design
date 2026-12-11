import pandas as pd
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Read the 50 test questions we saved in Step 1.3
df = pd.read_csv("ragtruth_sample.csv")

# 2. Connect Python to the two local Ollama models you downloaded:
# - "nomic-embed-text" converts text into numbers (vectors) for searching
# - "llama3.2" reads the retrieved text and writes the answer
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://127.0.0.1:11434"
)
llm = OllamaLLM(
    model="llama3.2",
    temperature=0.3,
    base_url="http://127.0.0.1:11434"
)

# 3. Create the instruction template sent to the AI
prompt = ChatPromptTemplate.from_template("""
Answer the question using the context below.

Context:
{context}

Question: {question}
Answer:
""")

results = []

# 4. Loop through the first 10 questions one by one
print("Running Baseline RAG on 10 sample queries...\n")
for idx, row in df.head(10).iterrows():
    query = str(row["query"])
    raw_context = str(row["context"])

    # Step A: Chop the long reference document into smaller chunks (500 characters each)
    # chunk_overlap=50 keeps 50 characters shared between chunks so sentences aren't cut awkwardly
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.create_documents([raw_context])

    # Step B: Store those chunks in ChromaDB and create a search tool ("retriever")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2}) # "k": 2 means pick the top 2 most relevant chunks

    # Step C: Search for the 2 chunks that best match the user's question
    retrieved_docs = retriever.invoke(query)
    formatted_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Step D: Send the prompt + retrieved chunks + question to Llama 3.2 and get a plain text answer
    chain = prompt | llm | StrOutputParser()
    generated_answer = chain.invoke({"context": formatted_context, "question": query})

    # Print the result on screen
    print(f"Q{idx+1}: {query}")
    print(f"Baseline Answer: {generated_answer}\n" + "-"*50)

    # Save the question, retrieved text, and AI answer into our results list
    results.append({
        "query": query,
        "retrieved_context": formatted_context,
        "baseline_answer": generated_answer
    })

    # Delete the temporary database before moving to the next question so documents don't mix
    vectorstore.delete_collection()

# 5. Export all 10 results to "baseline_outputs.csv"
pd.DataFrame(results).to_csv("baseline_outputs.csv", index=False)
print("Done! Baseline answers saved to baseline_outputs.csv.")
