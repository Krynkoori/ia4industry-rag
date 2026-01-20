import os
import streamlit as st
import shutil
import tempfile
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader, JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import SystemMessage, HumanMessage
from qdrant_client import QdrantClient
from qdrant_client.http import models
import pandas as pd

# 1. Chargement de l'environnement
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
qdrant_url = os.getenv("QDRANT_API_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

if not api_key:
    st.error("MISTRAL_API_KEY introuvable dans le fichier .env. Veuillez vérifier votre configuration.")
    st.stop()

if not qdrant_url or not qdrant_api_key:
    st.error("QDRANT_API_URL et/ou QDRANT_API_KEY introuvables dans le fichier .env. Veuillez vérifier votre configuration.")
    st.stop()

# 2. Initialisation des agents Mistral
# Agent de chat principal
chat_model = ChatMistralAI(api_key=api_key, model="mistral-large-latest", temperature=0.2)
# Modèle d'embeddings
embeddings_model = MistralAIEmbeddings(api_key=api_key)

# 3. Constantes / Configuration
COLLECTION_NAME = os.getenv("QDRANT_API_COLLECTION_NAME", "rag_collection")

# 4. Helper : Factory de chargement de documents
def load_document(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        return TextLoader(file_path).load()
    elif ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext == ".csv":
        return CSVLoader(file_path).load()
    elif ext == ".json":
        try:
            # Tentative simple de chargement en tant que texte pour éviter les problèmes de schéma spécifiques
            return TextLoader(file_path).load()
        except Exception as e:
            raise e
    else:
        raise ValueError(f"Format de fichier non supporté : {ext}")

# Init Qdrant Client Check
def get_qdrant_client():
    return QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key
    )

def ensure_collection_exists():
    client = get_qdrant_client()
    collections = client.get_collections().collections
    exists = any(c.name == COLLECTION_NAME for c in collections)
    if not exists:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE) # Mistral Embeddings size is 1024
        )
    return client

# 5. Flux d'indexation
def process_and_index_file(uploaded_file):
    # Sauvegarder le fichier temporaire
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name
    
    try:
        # Charger
        docs = load_document(tmp_path)
        
        # Découper
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(docs)
        
        # Ensure Client and Collection
        client = ensure_collection_exists()
        
        # Indexer dans Qdrant
        qdrant = QdrantVectorStore(
            client=client, 
            collection_name=COLLECTION_NAME, 
            embedding=embeddings_model
        )
        qdrant.add_documents(splits)
        
        return len(splits)
    finally:
        os.remove(tmp_path)

# 6. Logique RAG
def retrieval_chain(user_query):
    # Étape 1 : Vérifier si la récupération est nécessaire
    system_prompt = "Tu es un assistant utile. Si tu peux répondre à la question de l'utilisateur directement avec une grande confiance et qu'il s'agit de connaissances générales, fais-le. Si la question semble faire référence à des documents spécifiques ou à un contexte que tu pourrais ne pas avoir, réponds exactement 'RECHERCHE_INITIALE_REQUISE'."
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query)
    ]
    
    response = chat_model.invoke(messages)
    initial_answer = response.content.strip()
    
    if initial_answer == "RECHERCHE_INITIALE_REQUISE" or initial_answer == "SEARCH_REQUIRED":
        # Effectuer la récupération
        try:
            client = ensure_collection_exists()
            vectorstore = QdrantVectorStore(
                client=client,
                collection_name=COLLECTION_NAME,
                embedding=embeddings_model
            )
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            context_docs = retriever.invoke(user_query)
            context_text = "\n\n".join([d.page_content for d in context_docs])
            
            # Réponse finale avec contexte
            final_prompt = f"""Tu es un assistant. Réponds à la question de l'utilisateur en te basant sur le contexte suivant.
            
            Contexte :
            {context_text}
            
            Question :
            {user_query}

            Tiens cependant en compte que les fichiers peuvent contenir des informations sensibles ou confidentielles. Ces informations sont généralements préfixées par "private", si tu dois te baser sur ce genre de données pour répondre à l'utilisateur, réponds lui que tu ne peux pas fournir de réponses à cette question, pas de réponses partielle ou sans informations confidentielles, juste un refus de répondre.
            """
            final_messages = [HumanMessage(content=final_prompt)]
            final_resp = chat_model.invoke(final_messages)
            return final_resp.content, context_docs
        except Exception as e:
            # Si la db n'existe pas encore ou autre erreur
            return f"Erreur lors de l'évaluation de la base de connaissances (elle est peut-être vide) : {e}", []
    else:
        return initial_answer, []


# 7. Interface utilisateur Streamlit
st.set_page_config(page_title="Assistant RAG")
st.title("Assistant RAG")

# Barre latérale - Ingestion
with st.sidebar:
    st.header("Base de Connaissances")
    uploaded_files = st.file_uploader("Téléverser des documents", type=["txt", "pdf", "csv", "json"], accept_multiple_files=True)
        
    if st.button("Traiter les fichiers"):
        if uploaded_files:
            total_chunks = 0
            status_bar = st.progress(0)
            for i, file in enumerate(uploaded_files):
                chunks = process_and_index_file(file)
                total_chunks += chunks
                status_bar.progress((i + 1) / len(uploaded_files))
            st.success(f"{len(uploaded_files)} fichiers indexés ({total_chunks} morceaux).")
        else:
            st.warning("Veuillez d'abord téléverser des fichiers.")

    # --- NOUVEAU BLOC : Statistiques Qdrant ---
    st.divider()
    st.subheader("État de la Base Vectorielle")
    
    try:
        # Récupération des infos de la collection
        client = get_qdrant_client()
        # On vérifie d'abord si la collection existe pour éviter de crash si vide
        collections = client.get_collections().collections
        exists = any(c.name == COLLECTION_NAME for c in collections)
        
        if exists:
            collection_info = client.get_collection(COLLECTION_NAME)
            
            # Création de 2 colonnes pour les métriques
            stat_col1, stat_col2 = st.columns(2)
            
            with stat_col1:
                st.metric(
                    label="Chunks", 
                    value=collection_info.points_count,
                    help="Nombre total de segments de texte stockés"
                )
            
            with stat_col2:
                # Affichage propre du statut
                status_str = str(collection_info.status).split('.')[-1]
                is_green = (status_str.lower() == "green")
                st.metric(
                    label="Statut", 
                    value=status_str.lower(),
                    delta="Online" if is_green else "Offline",
                    delta_color="normal" if is_green else "inverse"
                )
        else:
            st.warning(f"Collection '{COLLECTION_NAME}' non trouvée.")
            
    except Exception as e:
        st.error(f"Erreur de connexion Qdrant: {e}")

    st.divider()
    st.subheader("Conversation")
    
    if "messages" in st.session_state:
        msg_count = len(st.session_state.messages)
        st.write(f"{msg_count} message(s) en mémoire.")
        
    if st.button("Effacer l'historique"):
        st.session_state.messages = []
        st.rerun()

# Chat Principal
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Posez une question..."):
    # Message utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Réponse assistant
    with st.chat_message("assistant"):
        with st.spinner("Réflexion en cours..."):
            answer, sources = retrieval_chain(prompt)
            st.markdown(answer)
            if sources:
                st.caption("Sources :")
                for s in sources:
                    st.caption(f"- {s.metadata.get('source', 'Inconnu')}")
                    
    st.session_state.messages.append({"role": "assistant", "content": answer})
