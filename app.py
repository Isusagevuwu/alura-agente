import streamlit as st
from consultar import cargar_vectorstore, buscar_chunks_relevantes, generar_respuesta

st.set_page_config(page_title="Alura Agente - BimBam Buy", page_icon="🤖")

st.title("🤖 Agente de Garantías - BimBam Buy")
st.write("Hazme una pregunta sobre el Manual de Garantía de Productos.")

@st.cache_resource
def obtener_vectorstore():
    return cargar_vectorstore()

vectorstore = obtener_vectorstore()

pregunta = st.text_input("Tu pregunta:")

if pregunta:
    with st.spinner("Buscando en los documentos..."):
        chunks_relevantes = buscar_chunks_relevantes(vectorstore, pregunta)
        respuesta = generar_respuesta(pregunta, chunks_relevantes)

    st.subheader("Respuesta:")
    st.write(respuesta)