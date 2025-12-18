# main.py

# --- Importaciones de librerías ---
# Importamos las herramientas necesarias para que nuestro programa funcione.

import os  # Para interactuar con el sistema operativo (crear carpetas, etc.).
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)  # El corazón de nuestra API. Nos permite crear rutas (endpoints) y manejar archivos.
from fastapi.middleware.cors import (
    CORSMiddleware,
)  # Un "guardia de seguridad" que permite que nuestro frontend (en localhost:3000) se comunique con este backend.
from dotenv import (
    load_dotenv,
)  # Para leer variables de entorno, como nuestra clave de API de Google, desde un archivo .env.

# --- Importaciones de LangChain y Google Gemini ---
# Estas son las librerías específicas para la parte de Inteligencia Artificial.

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)  # Para usar los modelos de Google: uno para "entender" texto (Embeddings) y otro para "conversar" (Chat).
from langchain_community.document_loaders import (
    PyPDFLoader,
)  # Para cargar y leer el contenido de archivos PDF.
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)  # Para dividir textos largos (de los PDFs) en trozos más pequeños que el modelo pueda manejar.
from langchain_community.vectorstores import (
    Chroma,
)  # Para crear una "base de datos de vectores" que nos permitirá buscar información relevante en los PDFs de forma ultra-rápida.

# --------------------------
# 1. Configuración de Seguridad y Entorno
# --------------------------

# Carga las variables de entorno del archivo .env.
# Es importante que tengas un archivo llamado ".env" en la misma carpeta que este main.py,
# y que dentro de ese archivo tengas una línea como: GOOGLE_API_KEY="tu_clave_de_api_aqui"
load_dotenv()

# Creamos la aplicación FastAPI. "app" será el objeto principal que gestione toda nuestra API.
app = FastAPI()
# Iniciar servidor: uvicorn main:app --reload

# Definimos los "orígenes" permitidos. En este caso, solo aceptamos peticiones
# que vengan de nuestra aplicación de frontend cuando se ejecuta en local.
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

# Añadimos el middleware de CORS a nuestra aplicación.
# Esto es lo que efectivamente aplica las reglas que definimos arriba.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Solo permite los orígenes de la lista.
    allow_credentials=True,  # Permite enviar cookies o tokens de autorización.
    allow_methods=["*"],  # Permite todos los métodos HTTP (GET, POST, etc.).
    allow_headers=["*"],  # Permite todas las cabeceras en las peticiones.
)

# Definimos el nombre de la carpeta donde guardaremos los archivos PDF que se suban.
UPLOAD_DIR = "uploaded_files"
# Creamos la carpeta si no existe. `exist_ok=True` evita que dé un error si la carpeta ya ha sido creada.
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --------------------------
# 2. Configuración de los Modelos de IA (Gemini)
# --------------------------

# (El ¿Qué?): Este modelo convierte texto en números (vectores).
# Es lo que permite a la IA "buscar" dentro de tus PDFs.
# Usamos un modelo de embeddings más reciente que suele ser más estable en el tier gratuito
gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

# (El ¿Qué?): Este es el modelo que genera las respuestas (el chat).
# Usamos 'gemini-1.5-flash' por ser gratuito, rápido y muy capaz para conversar y resumir.
# 'temperature=0.3' hace que el modelo sea más preciso y menos "creativo" o aleatorio en sus respuestas.
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)

# --------------------------
# 3. Endpoints (Rutas de tu API)
# --------------------------


# Endpoint de bienvenida. Es una ruta simple para comprobar que el servidor está funcionando.
# Cuando accedes a la raíz de la API (http://127.0.0.1:8000/), te devuelve un mensaje.
@app.get("/")
def read_root():
    return {"message": "Servidor RAG con Gemini funcionando."}


# Endpoint para subir archivos PDF.
# Es una ruta que solo acepta peticiones POST.
@app.post("/upload-document/")
async def upload_document(file: UploadFile = File(...)):
    """
    Endpoint para subir y procesar el PDF automáticamente.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos PDF.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        # Guardamos el archivo físicamente (tu código original)
        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)

        # --- NUEVA LÓGICA ---
        # Llamamos a nuestra función de procesamiento para que la IA "lea" el archivo.
        # (El ¿Por qué?): Si no hacemos esto, el archivo solo estará ocupando espacio;
        # al procesarlo, permitimos que la IA pueda buscar información en él.
        process_pdf_to_vector_db(file_path)

    except Exception as e:
        # Imprimimos el error en la consola para que tú, como programador, sepas qué falló.
        print(f"Error procesando PDF: {e}")
        raise HTTPException(
            status_code=500, detail="Error al procesar el documento con IA."
        )

    return {
        "filename": file.filename,
        "message": "Archivo recibido y procesado con éxito. ¡Ya puedes hacerle preguntas!",
    }


# --------------------------
# 4. Lógica de Procesamiento RAG
# --------------------------


def process_pdf_to_vector_db(file_path: str):
    # 1. Cargar el PDF
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    # 2. Dividir el texto
    # (El ¿Qué?): Hacemos los trozos un poco más grandes (1500) para que haya MENOS trozos
    # y así hagamos MENOS llamadas a la API de Google.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(pages)
    print(f"Enviando {len(chunks)} trozos a Google Gemini...")

    # 3. Crear y guardar en ChromaDB
    # IMPORTANTE: Asegúrate de que gemini_embeddings use "models/text-embedding-004"
    vector_db = Chroma.from_documents(
        documents=chunks, embedding=gemini_embeddings, persist_directory="./chroma_db"
    )

    vector_db.persist()
    print("¡Éxito! Conocimiento guardado en la carpeta chroma_db.")
    return vector_db
