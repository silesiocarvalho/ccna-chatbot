"""
CCNA Study Chatbot — Main Application
Powered by Groq (LLaMA 3.3 70B) + HuggingFace Embeddings + ChromaDB
"""

import os
import sys

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import gradio as gr

import config

load_dotenv()


def check_setup():
    if not os.getenv("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not found. Please create a .env file with your key.")
        sys.exit(1)
    if not os.path.exists(config.CHROMA_PATH):
        print("[ERROR] Vector store not found. Please run: python ingest.py")
        sys.exit(1)


check_setup()

print("[INFO] Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

print("[INFO] Connecting to vector store...")
vector_store = Chroma(
    collection_name=config.COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=config.CHROMA_PATH,
)
retriever = vector_store.as_retriever(search_kwargs={"k": config.NUM_RESULTS})

print("[INFO] Loading LLM...")
llm = ChatGroq(temperature=config.TEMPERATURE, model=config.LLM_MODEL)

SYSTEM_PROMPT = """You are an expert Cisco CCNA study assistant with deep knowledge of networking concepts, protocols, and Cisco technologies.

Your role is to help students prepare for the CCNA certification exam by:
- Explaining networking concepts clearly and accurately
- Providing practical examples and analogies when helpful
- Referencing OSI and TCP/IP models when relevant
- Covering topics like routing, switching, VLANs, STP, OSPF, EIGRP, ACLs, NAT, WAN technologies, and network security
- Clarifying Cisco IOS commands and configurations

Guidelines:
- Base your answers strictly on the provided study material below
- If the answer is not in the provided material, say: "I don't have enough information in my study materials to answer this confidently. I recommend checking the official Cisco documentation or CCNA Official Cert Guide."
- Use bullet points and structured formatting for complex topics
- Keep answers focused and exam-relevant
- When explaining commands, use code blocks
"""


def retrieve_context(question: str) -> tuple[str, list[str]]:
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    sources = list({
        os.path.basename(doc.metadata.get("source", "Unknown"))
        for doc in docs
        if doc.metadata.get("source")
    })
    return context, sources


def stream_response(message: str, history: list):
    if not message.strip():
        yield "Please enter a question."
        return

    context, sources = retrieve_context(message)

    prompt = f"""{SYSTEM_PROMPT}

--- Study Material ---
{context}
--- End of Study Material ---

Student Question: {message}

Conversation History: {history[-3:] if history else "None"}

Provide a clear, accurate answer based on the study material above:"""

    partial = ""
    for chunk in llm.stream(prompt):
        partial += chunk.content
        yield partial

    if sources:
        partial += f"\n\n📚 **Sources:** {', '.join(sources)}"
        yield partial


EXAMPLE_QUESTIONS = [
    "What is the difference between a hub, switch, and router?",
    "Explain the OSI model and its 7 layers.",
    "What is OSPF and how does it work?",
    "How does STP prevent network loops?",
    "What is the difference between EIGRP and OSPF?",
    "Explain VLANs and their purpose.",
    "What is NAT and why is it used?",
    "How do ACLs work in Cisco routers?",
    "What is the difference between TCP and UDP?",
    "Explain the subnetting process with an example.",
]

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue"),
    title="CCNA Study Assistant",
) as app:
    gr.Markdown(
        """
        # 🌐 CCNA Study Assistant
        ### Your AI-powered Cisco CCNA exam preparation tool
        Ask questions about networking concepts, protocols, Cisco IOS commands, and exam topics.
        """
    )

    chatbot = gr.ChatInterface(
        fn=stream_response,
        type="messages",
        chatbot=gr.Chatbot(
            height=500,
            placeholder="Ask me anything about CCNA topics...",
            show_label=False,
            type="messages",
        ),
        textbox=gr.Textbox(
            placeholder="e.g. What is the difference between TCP and UDP?",
            container=False,
            scale=7,
        ),
        examples=EXAMPLE_QUESTIONS,
        cache_examples=False,
    )

    gr.Markdown(
        """
        ---
        💡 **Tips:** Be specific in your questions for better answers.
        Ask about subnetting, routing protocols, switching concepts, security, or IOS commands.
        """
    )


if __name__ == "__main__":
    print("[INFO] Starting CCNA Chatbot...")
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        show_error=True,
    )
