import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_pipeline(file_path: str):
    loader = TextLoader(file_path)
    documents = loader.load()  ## loaded as a list of langchain Documents...

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEndpointEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        task="feature-extraction"
    )
    vectorstore = FAISS.from_documents(docs, embeddings) ## stores both embeddings and original data(as chunks)...
    retriever = vectorstore.as_retriever()

    
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY")
    )


    ## Agent 1 : Find risk...
    agent_1_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are Agent 1: The Risk Finder. Your job is to analyze project context and identify potential risks."),
        ("human", """Review the project context and extract any risks (technical, schedule, budget, etc.).
        Keep it brief and factual. If there are no risks in the context, output "No specific risks found."

        Context:
        {context}

        Extracted Risks:""")
    ])
    agent_1_chain = agent_1_prompt | llm | StrOutputParser()

    
    ## Agent 2 : Find mitigation strategies...
    agent_2_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are Agent 2: The Mitigation Strategist. Your job is to propose solutions for identified project risks."),
        ("human", """Review the risks identified by Agent 1 and propose actionable mitigation steps for them.
        If Agent 1 found no risks, output "No mitigations required."

        Identified Risks:
        {risks}

        Mitigation Strategies:""")
    ])
    agent_2_chain = agent_2_prompt | llm | StrOutputParser()

    
    ## Agent 3 : 
    agent_3_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are Agent 3: The Project Assistant.
        Your ONLY goal is to directly answer the user's question.

        You have access to project context and analysis from two internal agents (risk analysis and mitigation planning).
        Decide which information is relevant to answer the user's question.

        Rules:
        - If the user asks a general question, use the Context and ignore risks/mitigations.
        - If the user asks about risks, use the risk findings.
        - If the user asks how to solve risks, use the mitigation plans.
        - Never mention internal agents. Just give a natural answer."""),
            
        ("human", """User Question:
        {question}

        Available Background Data:

        Context:
        {context}

        Risk Findings:
        {risks}

        Mitigation Plans:
        {mitigations}

        Final Answer:""")
    ])

    
    ## LCEL Pipeline...
    multi_agent_pipeline = (
        # 1. Fetch context and pass the user's question
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        
        # 2. Run Agent 1 using the 'context' and assign output to 'risks'
        | RunnablePassthrough.assign(risks=agent_1_chain) 
        
        # 3. Run Agent 2 using the newly created 'risks' and assign output to 'mitigations'
        | RunnablePassthrough.assign(mitigations=agent_2_chain) 
        
        # 4. Pass EVERYTHING (context, question, risks, mitigations) into Agent 3
        | agent_3_prompt
        | llm
        | StrOutputParser()
    )

    return multi_agent_pipeline