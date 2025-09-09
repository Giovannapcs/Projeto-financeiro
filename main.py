import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage

# Carrega a chave de API
load_dotenv()


# Lendo o arquivo de markdown gerando no codigo documento_to_markdown
DOCUMENT_PATH = "pdf.md" 
CHROMA_DB_PATH = "./chroma_db"
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
GEMINI_CHAT_MODEL = "gemini-1.5-flash"

#lendo arquivo
def load_markdown_document(file_path):
    """
    Carrega o arquivo Markdown existente e o retorna como um objeto Document.
    """
    print(f"1. Carregando o documento Markdown: {file_path}")
    if not os.path.exists(file_path):
        print(f"Erro: O arquivo '{file_path}' não foi encontrado.")
        return None
    
    with open(file_path, "r", encoding="utf-8") as f:
        markdown_content = f.read()
    
    print("Documento Markdown carregado com sucesso.")
    return Document(page_content=markdown_content)

# cria chunk do documento
def chunk_document(doc):
    """
    Divide o documento em fragmentos (chunks) para processamento.
    """
    print("2. Fragmentando o documento...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents([doc])
    print(f"Documento dividido em {len(splits)} chunks.")
    return splits

# geração de embeddings 
def create_vector_store(splits):
    """
    Gera embeddings para os chunks e os armazena no ChromaDB.
    """
    print("3. Gerando embeddings e criando a base de dados vetorial...")
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=CHROMA_DB_PATH
        )
        print("Base de dados vetorial (ChromaDB) criada e persistida com sucesso.")
        return vectorstore
    except Exception as e:
        print(f"Erro ao criar a base de dados vetorial: {e}")
        return None

# chat
def start_chat_interface(vectorstore):
    """
    Inicia a interface de bate-papo com tecnologia RAG.
    """
    print("4. Iniciando a interface de chat com RAG...")
    llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL)
    retriever = vectorstore.as_retriever()
    
    qa_system_prompt = (
        "Você é um assistente de IA especializado em finanças pessoais. "
        "Use somente as informações fornecidas no CONTEXTO para responder às perguntas.\n\n"
        "Se a resposta não estiver no contexto, diga que não pode ajudar.\n"
        "CONTEXTO: {context}"
    )
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    document_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    chat_history = []
    print("\n--- Assistente de Análise Financeira ---\n")
    print("Pronto para responder a perguntas sobre seus documentos financeiros (digite 'sair' para encerrar).")
    
    while True:
        user_input = input("Sua pergunta: ")
        if user_input.lower() == 'sair':
            print("Encerrando a interação.")
            break
        
        try:
            response = rag_chain.invoke({"input": user_input, "chat_history": chat_history})
            print(f"\nIA: {response['answer']}\n")
            
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(SystemMessage(content=response['answer']))
            
        except Exception as e:
            print(f"Ocorreu um erro ao processar a pergunta: {e}")
            print("Verifique sua chave de API e a conexão com a internet.")

# Execução pipeline
if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        print("Erro: A variável de ambiente 'GOOGLE_API_KEY' não está configurada.")
        print("Crie um arquivo '.env' e adicione 'GOOGLE_API_KEY=\"sua_chave_aqui\"'.")
        exit()
        
    # Carrega o documento Markdown
    markdown_doc = load_markdown_document(DOCUMENT_PATH)
    if not markdown_doc:
        exit()
        
    # Divide o documento em chunks
    document_splits = chunk_document(markdown_doc)
    
    # Cria rag
    vector_store = create_vector_store(document_splits)
    if not vector_store:
        exit()
    
    # Inicia a interface de chat
    start_chat_interface(vector_store)

