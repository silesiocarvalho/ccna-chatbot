# 🌐 CCNA Study Assistant

An AI-powered RAG (Retrieval-Augmented Generation) chatbot to help you study for the Cisco CCNA certification exam. Ask questions about networking concepts, protocols, Cisco IOS commands, subnetting, routing, switching, and more.

**Stack:** Groq (LLaMA 3.3 70B) · HuggingFace Embeddings · ChromaDB · LangChain · Gradio

---

## Project Structure

```
ccna-chatbot/
├── app.py              # Main chatbot application
├── ingest.py           # PDF ingestion script
├── config.py           # Configuration settings
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
├── README.md
└── data/               # Place your CCNA PDFs here (not tracked by git)
```

---

## Requirements

- Python 3.10+
- A free [Groq API key](https://console.groq.com)
- CCNA study PDFs (e.g. Wendell Odom's Official Cert Guide)

---

## Setup Instructions

### 1. Clone or download the project

```bash
git clone <repo-url>
cd ccna-chatbot
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and add your Groq API key:

```
GROQ_API_KEY="gsk_your_key_here"
```

Get a free key at [console.groq.com](https://console.groq.com).

### 5. Add your CCNA study materials

Place your CCNA PDF files inside the `data/` folder:

```
data/
├── ccna-official-cert-guide.pdf
├── ccna-200-301-notes.pdf
└── ...
```

Recommended PDFs:
- Cisco CCNA 200-301 Official Cert Guide (Wendell Odom)
- Cisco official documentation
- Any CCNA notes or study guides in PDF format

### 6. Ingest the PDFs into the vector database

```bash
python ingest.py
```

This splits the PDFs into chunks, generates embeddings, and stores them in ChromaDB.  
**Only needs to run once** (or again when you add new PDFs).

Expected output:
```
==================================================
  CCNA Chatbot — Document Ingestion
==================================================
[INFO] Found 2 PDF(s): ccna-guide.pdf, ccna-notes.pdf
[INFO] Loading PDF documents...
[INFO] Loaded 1200 pages.
[INFO] Splitting documents into chunks...
[INFO] Created 4850 chunks.
[INFO] Building vector store...
[SUCCESS] Vector store saved to 'chroma_db/'.
[DONE] Ingestion complete. You can now run: python app.py
```

### 7. Start the chatbot

```bash
python app.py
```

Open your browser and go to: **http://localhost:7861**

---

## Configuration

Edit `config.py` to customize the chatbot behavior:

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Characters per text chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `NUM_RESULTS` | 8 | Number of chunks retrieved per query |
| `TEMPERATURE` | 0.2 | LLM creativity (lower = more factual) |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |

---

## Example Questions

- What is the difference between a hub, switch, and router?
- Explain the OSI model and its 7 layers.
- How does OSPF calculate the best path?
- What is STP and how does it prevent loops?
- How do VLANs work and why are they used?
- What is NAT and what problem does it solve?
- How do standard and extended ACLs differ?
- Walk me through subnetting a /24 network into 8 subnets.
- What is the difference between EIGRP and OSPF?
- Explain the three-way handshake in TCP.

---

## Re-ingesting After Adding New PDFs

When you add new PDFs to `data/`:

```bash
python ingest.py   # rebuilds the vector store from scratch
python app.py      # restart the chatbot
```

---

## Troubleshooting

**`GROQ_API_KEY not found`**
→ Make sure `.env` exists and contains your key.

**`Vector store not found`**
→ Run `python ingest.py` before `python app.py`.

**`No PDF files found`**
→ Add at least one `.pdf` file to the `data/` folder.

**`DependencyError: cryptography>=3.1 is required for AES algorithm`**
→ Your PDFs are encrypted. Install the missing package: `pip install cryptography`

**`pip` dependency conflict on install**
→ Make sure you are using the exact versions in `requirements.txt`. The pinned versions of `langchain-groq` and `langchain-huggingface` are intentionally older (0.3.x / 0.1.x) to stay compatible with the `langchain-core 0.3.x` ecosystem used by the rest of the stack.

**Chatbot gives wrong or incomplete answers**
→ Add more comprehensive PDFs to `data/` and re-run `python ingest.py`.
→ Try increasing `NUM_RESULTS` in `config.py`.

---

## License

MIT
