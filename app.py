"""
DocuMind v4.2 - Advanced PDF RAG with Ollama
===========================================

Improvements:
✅ Strong structured prompting
✅ Question-type aware answers
✅ Better synthesis across chunks
✅ Cleaner retrieval context
✅ Unicode-safe PDF handling
"""

import os
import re
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

# ============================================================
# CONFIG
# ============================================================

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"
COLLECTION_NAME = "documind_pdf"

print("=" * 60)
print("🚀 DocuMind v4.2 - Advanced PDF RAG with Ollama")
print("=" * 60)
print("✅ 100% Local | No API limits | Interview-ready\n")

# ============================================================
# INITIALIZE MODELS
# ============================================================

print("📦 Initializing components...")

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
_ = embeddings.embed_query("test")
print("  ✅ Embeddings ready")

llm = ChatOllama(model=LLM_MODEL, temperature=0.25)
print(f"  ✅ LLM ready ({LLM_MODEL})")

vector_store = None

# ============================================================
# TEXT CLEANING (UNICODE SAFE)
# ============================================================

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    text = ''.join(c for c in text if c.isprintable() or c in '\n ')
    text = re.sub(r'[^\x00-\x7F\u00C0-\u017F]+', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

# ============================================================
# QUESTION TYPE CLASSIFIER
# ============================================================

def classify_question(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["flow", "process", "step", "how does"]):
        return "PROCESS"
    if any(w in q for w in ["what is", "define", "explain"]):
        return "DEFINITION"
    if any(w in q for w in ["why", "benefit", "advantage"]):
        return "REASONING"
    if any(w in q for w in ["example", "scenario"]):
        return "USE_CASE"
    return "GENERAL"

# ============================================================
# CONVERSATION HISTORY
# ============================================================

class ConversationHistory:
    def __init__(self, max_history=8):
        self.history = []
        self.max_history = max_history

    def add(self, role, content):
        self.history.append({"role": role, "content": content})
        self.history = self.history[-self.max_history:]

    def formatted(self):
        if not self.history:
            return "No previous conversation."
        return "\n".join(
            f"{'User' if h['role']=='user' else 'Assistant'}: {h['content'][:200]}"
            for h in self.history
        )

    def clear(self):
        self.history = []
        print("🗑️ Conversation history cleared")

conversation = ConversationHistory()

# ============================================================
# PDF LOADING
# ============================================================

def load_pdf(path: str):
    global vector_store

    if not os.path.exists(path):
        print("❌ File not found")
        return

    print(f"\n📄 Loading PDF: {path}")
    loader = PyPDFLoader(path)
    pages = loader.load()

    docs = []
    for p in pages:
        cleaned = clean_text(p.page_content)
        if len(cleaned) > 50:
            docs.append(Document(page_content=cleaned, metadata=p.metadata))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=180
    )
    chunks = splitter.split_documents(docs)

    print(f"  ✅ Pages: {len(docs)} | Chunks: {len(chunks)}")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME
    )

    conversation.clear()
    print("🎉 PDF loaded successfully")

# ============================================================
# SEARCH
# ============================================================

def search(question, k=4):
    return vector_store.similarity_search_with_relevance_scores(question, k=k)

# ============================================================
# ASK (IMPROVED RAG)
# ============================================================

def ask(question: str):
    if vector_store is None:
        print("❌ Load a PDF first")
        return

    q_type = classify_question(question)

    results = search(question)
    results = sorted(results, key=lambda x: x[1], reverse=True)[:3]

    context = "\n\n".join(
        f"[Source {i+1} - Page {doc.metadata.get('page')} | {score:.0%}]\n{doc.page_content}"
        for i, (doc, score) in enumerate(results)
    )

    structure_hint = ""
    if q_type == "PROCESS":
        structure_hint = """
Answer strictly in this format:
1. Overview
2. Step-by-step processing
3. Final outcome
"""

    prompt = f"""
You are an expert AI assistant analyzing a technical document.

CONVERSATION HISTORY:
{conversation.formatted()}

DOCUMENT CONTEXT:
{context}

INSTRUCTIONS:
1. Answer ONLY using the document.
2. Combine information across sections logically.
3. Do NOT say "not found" if partial info exists.
4. Be confident, structured, and precise.
5. Cite sources like [Source 1 - Page X].

QUESTION TYPE: {q_type}
{structure_hint}

QUESTION:
{question}

FINAL ANSWER:
"""

    print("\n💭 Generating answer...\n")
    response = llm.invoke(prompt)
    answer = response.content

    conversation.add("user", question)
    conversation.add("assistant", answer)

    print("=" * 60)
    print("📝 ANSWER")
    print("=" * 60)
    print(answer)
    print("=" * 60)

# ============================================================
# CLI
# ============================================================

def help_menu():
    print("""
Commands:
load <path>  - Load PDF
history      - Show conversation history
clear        - Clear history
help         - Show menu
quit         - Exit
""")

if __name__ == "__main__":
    help_menu()
    while True:
        try:
            user_input = input("\n❓ You: ").strip()
            if not user_input:
                continue
            if user_input == "quit":
                break
            elif user_input == "help":
                help_menu()
            elif user_input == "history":
                print(conversation.formatted())
            elif user_input == "clear":
                conversation.clear()
            elif user_input.startswith("load "):
                load_pdf(user_input[5:].strip().strip('"'))
            else:
                ask(user_input)
        except KeyboardInterrupt:
            break
