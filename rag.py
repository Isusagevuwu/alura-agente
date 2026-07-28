from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from config import GOOGLE_API_KEY

RUTA_PDF = "documentos/ejemplo PDF agente ia.pdf"

def cargar_documento():
    loader = PyPDFLoader(RUTA_PDF)
    paginas = loader.load()
    print(f"Se cargaron {len(paginas)} páginas.")
    print("Contenido de la primera página:\n")
    print(paginas[0].page_content[:500])
    return paginas
from langchain_text_splitters import RecursiveCharacterTextSplitter

def dividir_en_chunks(paginas):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_documents(paginas)
    print(f"Se generaron {len(chunks)} chunks.")
    print("\nEjemplo de un chunk:\n")
    print(chunks[3].page_content)
    return chunks
def crear_vectorstore(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    print("Vectorstore creado y guardado en 'chroma_db'.")
    return vectorstore

if __name__ == "__main__":
    paginas = cargar_documento()
    chunks = dividir_en_chunks(paginas)
    crear_vectorstore(chunks)