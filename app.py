from __future__ import annotations
import hashlib, io, os, re
from pathlib import Path
import numpy as np
import streamlit as st
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader

APP_TITLE="DocuMind AI"
EMBEDDING_MODEL=os.getenv("GEMINI_EMBEDDING_MODEL","gemini-embedding-001")
GENERATION_MODEL=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite")
MAX_FILES,MAX_FILE_MB,MAX_CHUNKS,MAX_QUESTIONS=5,12,300,20
CHUNK_SIZE,OVERLAP,TOP_K=1100,180,5
st.set_page_config(page_title=APP_TITLE,page_icon="🧠",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#e9edf5;--muted:#9aa7bb;--line:rgba(160,180,210,.16);--accent:#9b8cff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 80% 0%,#1d2850 0%,#0b1220 45%,#080d17 100%);color:var(--ink)}
.block-container{padding-top:2rem;max-width:1320px}
[data-testid="stSidebar"]{background:#0b1321;border-right:1px solid var(--line)}
.hero{padding:1.6rem 1.8rem;border:1px solid var(--line);border-radius:22px;background:linear-gradient(120deg,rgba(44,57,96,.72),rgba(19,29,47,.82));margin-bottom:1.3rem}
.eyebrow{color:#b5aaff;font:500 .72rem 'DM Mono',monospace;letter-spacing:.14em;text-transform:uppercase}
.hero h1{font-size:2.35rem;letter-spacing:-.05em;margin:.35rem 0;color:#f4f6ff}
.hero p{color:#b5c0d2;margin:0;max-width:760px}
.pill{display:inline-block;border:1px solid rgba(181,170,255,.35);color:#d5ceff;background:rgba(155,140,255,.12);border-radius:99px;padding:.28rem .65rem;font:.7rem 'DM Mono',monospace;margin:.8rem .35rem 0 0}
.metric{border:1px solid var(--line);background:rgba(17,26,42,.78);border-radius:15px;padding:1rem 1.1rem}
.metric .n{font-size:1.35rem;font-weight:800;color:#f4f6ff}.metric .l{color:var(--muted);font-size:.76rem}
.stButton>button{border-radius:11px;border:1px solid rgba(181,170,255,.38);background:linear-gradient(110deg,#7968e9,#5b75d8);color:white;font-weight:700}
[data-testid="stChatMessage"]{background:rgba(17,26,42,.78);border:1px solid var(--line);border-radius:16px}
.small-note{color:#93a0b5;font-size:.78rem}
</style>
""",unsafe_allow_html=True)

def get_api_key():
    try: return st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
    except Exception: return os.getenv("GOOGLE_API_KEY")

def extract_text(upload):
    raw=upload.getvalue(); name=upload.name.lower()
    if name.endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
    if name.endswith(".docx"):
        return "\n".join(p.text for p in Document(io.BytesIO(raw)).paragraphs)
    if name.endswith((".txt",".md")): return raw.decode("utf-8",errors="ignore")
    raise ValueError("Unsupported file. Upload PDF, DOCX, TXT or Markdown.")

def chunk_text(text):
    text=re.sub(r"[ \t]+"," ",text.replace("\x00"," "))
    paragraphs=[p.strip() for p in re.split(r"\n\s*\n",text) if p.strip()]
    chunks=[]; current=""
    for para in paragraphs:
        pieces=[para[i:i+CHUNK_SIZE] for i in range(0,len(para),CHUNK_SIZE)] if len(para)>CHUNK_SIZE else [para]
        for piece in pieces:
            if current and len(current)+len(piece)+2>CHUNK_SIZE:
                chunks.append(current); current=(current[-OVERLAP:]+"\n"+piece).strip()
            else: current=(current+"\n\n"+piece).strip()
    if current: chunks.append(current)
    return chunks

def embed_texts(client,texts,task_type):
    vectors=[]
    for start in range(0,len(texts),24):
        response=client.models.embed_content(model=EMBEDDING_MODEL,contents=texts[start:start+24],
            config=types.EmbedContentConfig(task_type=task_type,output_dimensionality=768))
        vectors.extend(item.values for item in response.embeddings)
    matrix=np.asarray(vectors,dtype=np.float32)
    return matrix/np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)

def build_index(client,uploads):
    records=[]
    for upload in uploads:
        text=extract_text(upload).strip()
        for number,chunk in enumerate(chunk_text(text),1):
            records.append({"text":chunk,"source":upload.name,"chunk":number})
    if not records: raise ValueError("No readable text found. Scanned PDFs may need OCR first.")
    records=records[:MAX_CHUNKS]
    return records,embed_texts(client,[r["text"] for r in records],"RETRIEVAL_DOCUMENT")

def retrieve(client,question,records,vectors):
    query=embed_texts(client,[question],"RETRIEVAL_QUERY")[0]
    scores=vectors@query
    return [{**records[int(i)],"score":float(scores[int(i)])} for i in np.argsort(scores)[::-1][:TOP_K]]

def answer_question(client,question,history,hits):
    context="\n\n".join("[Source: "+h["source"]+" | Chunk "+str(h["chunk"])+" | Similarity "+format(h["score"],".3f")+"]\n"+h["text"] for h in hits)
    prior="\n".join(m["role"].upper()+": "+m["content"] for m in history[-6:])
    prompt="""You are DocuMind, a careful document-grounded assistant.
Answer using ONLY the supplied retrieved context. If the answer is not supported, say you could not find it in the uploaded documents. Never invent facts or citations. Cite factual claims inline using [filename, chunk N]. Be concise.

RECENT CONVERSATION:
"""+(prior or "(none)")+"\n\nRETRIEVED CONTEXT:\n"+context+"\n\nUSER QUESTION:\n"+question
    response=client.models.generate_content(model=GENERATION_MODEL,contents=prompt)
    return (response.text or "I couldn't generate an answer. Please try again.").strip()

def load_sample(client):
    path=Path(__file__).parent/"sample_data"/"northstar_handbook.txt"
    class Sample:
        name=path.name
        def getvalue(self): return path.read_bytes()
    return build_index(client,[Sample()])

def init_state():
    defaults={"messages":[],"records":[],"vectors":None,"questions_used":0}
    for key,value in defaults.items():
        if key not in st.session_state: st.session_state[key]=value
init_state()
api_key=get_api_key()

with st.sidebar:
    st.markdown("### 🧠 DocuMind AI"); st.caption("Document intelligence, grounded in your files"); st.markdown("---")
    st.markdown("**Your knowledge base**")
    uploads=st.file_uploader("Add documents",type=["pdf","docx","txt","md"],accept_multiple_files=True,help="Up to 5 files · 12 MB each") or []
    valid=[f for f in uploads[:MAX_FILES] if f.size<=MAX_FILE_MB*1024*1024]
    if len(uploads)>MAX_FILES: st.warning("Only the first 5 files are considered.")
    if len(valid)!=len(uploads): st.warning("Files over 12 MB are skipped.")
    if st.button("⚡ Build knowledge base",use_container_width=True,disabled=not api_key or not valid):
        try:
            with st.spinner("Extracting, chunking and embedding documents…"):
                records,vectors=build_index(genai.Client(api_key=api_key),valid)
                st.session_state.records,st.session_state.vectors=records,vectors
                st.session_state.messages=[]
            st.success("Indexed "+str(len(records))+" chunks from "+str(len(valid))+" file(s).")
        except Exception as exc: st.error("Indexing failed: "+str(exc))
    if st.button("📘 Load sample handbook",use_container_width=True,disabled=not api_key):
        try:
            with st.spinner("Embedding sample handbook…"):
                records,vectors=load_sample(genai.Client(api_key=api_key))
                st.session_state.records,st.session_state.vectors=records,vectors
                st.session_state.messages=[]
            st.success("Sample ready · "+str(len(records))+" chunks")
        except Exception as exc: st.error("Could not load sample: "+str(exc))
    if st.button("Clear session",use_container_width=True):
        st.session_state.records=[]; st.session_state.vectors=None; st.session_state.messages=[]; st.session_state.questions_used=0; st.rerun()
    st.markdown("---"); st.markdown("**Pipeline**")
    for step in ["01  Document parsing","02  Semantic chunking","03  Gemini embeddings","04  Vector similarity search","05  Grounded Gemini response"]: st.caption(step)
    st.markdown("---")
    st.markdown('<p class="small-note">Demo limits: 5 files · 12 MB/file · 20 questions/session. Documents and embeddings stay in session memory, not a permanent database.</p>',unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<div class="eyebrow">GEN AI · RETRIEVAL AUGMENTED GENERATION</div>
<h1>Ask your documents.<br>Get answers with receipts.</h1>
<p>Upload your knowledge, retrieve relevant passages, and get grounded answers with transparent source citations.</p>
<div><span class="pill">Gemini</span><span class="pill">Semantic search</span><span class="pill">Source citations</span><span class="pill">Multi-turn chat</span></div>
</div>
""",unsafe_allow_html=True)
records=st.session_state.records
docs=len(set(r["source"] for r in records))
cols=st.columns(4)
for col,num,label in zip(cols,[len(records),docs,str(st.session_state.questions_used)+"/"+str(MAX_QUESTIONS),"Ready" if api_key else "Setup needed"],["Indexed chunks","Documents","Questions used","Gemini connection"]):
    with col: st.markdown('<div class="metric"><div class="n">'+str(num)+'</div><div class="l">'+label+'</div></div>',unsafe_allow_html=True)

if not api_key:
    st.warning("Gemini API key not configured. Add GOOGLE_API_KEY to Streamlit secrets to enable the demo.")
elif not records:
    st.info("Load the sample handbook from the sidebar, or upload your own documents and build a knowledge base.")
    st.markdown("**Try these questions after loading the sample:**\n- How many days of annual leave do employees receive?\n- What is the learning allowance?\n- What is the reimbursement process for travel?")
else:
    st.markdown("### Conversation")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("🔎 Retrieved source passages"):
                    for src in message["sources"]:
                        st.markdown("**"+src["source"]+" · Chunk "+str(src["chunk"])+"** — similarity "+format(src["score"],".3f"))
                        st.caption(src["text"][:650]+("…" if len(src["text"])>650 else ""))
    question=st.chat_input("Ask a question about your documents…",disabled=st.session_state.questions_used>=MAX_QUESTIONS)
    if question:
        st.session_state.messages.append({"role":"user","content":question})
        with st.chat_message("user"): st.markdown(question)
        with st.chat_message("assistant"):
            try:
                client=genai.Client(api_key=api_key)
                with st.spinner("Searching your knowledge base and composing an answer…"):
                    hits=retrieve(client,question,records,st.session_state.vectors)
                    answer=answer_question(client,question,st.session_state.messages[:-1],hits)
                st.markdown(answer)
                with st.expander("🔎 Retrieved source passages"):
                    for src in hits:
                        st.markdown("**"+src["source"]+" · Chunk "+str(src["chunk"])+"** — similarity "+format(src["score"],".3f"))
                        st.caption(src["text"][:650]+("…" if len(src["text"])>650 else ""))
                st.session_state.messages.append({"role":"assistant","content":answer,"sources":hits})
                st.session_state.questions_used+=1
            except Exception as exc:
                st.error("Something went wrong: "+str(exc))
                st.session_state.messages.append({"role":"assistant","content":"I ran into an error. Please check the API configuration and try again."})
st.markdown("---")
left,right=st.columns([3,2])
with left: st.markdown("**Built with**"); st.caption("Python · Streamlit · Google Gemini API · Gemini Embeddings · NumPy cosine similarity")
with right: st.markdown("**Designed for transparent answers**"); st.caption("If the answer isn't in retrieved context, DocuMind says so.")
