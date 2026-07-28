from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY

def cargar_vectorstore():
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY
    )
    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    print("Vectorstore cargado correctamente.")
    return vectorstore

def buscar_chunks_relevantes(vectorstore, pregunta, k=3):
    resultados = vectorstore.similarity_search(pregunta, k=k)
    print(f"\nPregunta: {pregunta}\n")
    print(f"Se encontraron {len(resultados)} fragmentos relevantes:\n")
    for i, doc in enumerate(resultados):
        print(f"--- Fragmento {i+1} ---")
        print(doc.page_content)
        print()
    return resultados

def generar_respuesta(pregunta, chunks_relevantes):
    contexto = "\n\n".join([doc.page_content for doc in chunks_relevantes])

    prompt = f"""Eres un asistente que responde preguntas basándote únicamente en el siguiente contexto extraído de documentos internos de la empresa.

Si la respuesta no se encuentra en el contexto, di claramente que no encontraste esa información en los documentos disponibles. No inventes información.

Contexto:
{contexto}

Pregunta: {pregunta}

Respuesta:"""

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key=GOOGLE_API_KEY
    )
    respuesta = llm.invoke(prompt)

    if isinstance(respuesta.content, str):
        texto_final = respuesta.content
    else:
        texto_final = "".join(
            bloque["text"] for bloque in respuesta.content
            if isinstance(bloque, dict) and bloque.get("type") == "text"
        )

    print("Respuesta del agente:\n")
    print(texto_final)
    return texto_final

if __name__ == "__main__":
    vectorstore = cargar_vectorstore()
    pregunta = "¿Un producto que se cayó está cubierto por la garantía?"
    chunks_relevantes = buscar_chunks_relevantes(vectorstore, pregunta)
    generar_respuesta(pregunta, chunks_relevantes)