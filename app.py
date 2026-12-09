"""
Smart Email Drafting & Sending Agent
Gmail API + Gemini + Streamlit

Flow: instruction -> fetch past emails with recipient (context) -> Gemini drafts
      -> you review/edit -> save as Gmail draft or send (only after confirmation)
"""

import os
import time
import json
import base64
from email.mime.text import MIMEText

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

load_dotenv()

# ---------------------------------------------------------------- config
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
]
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
MY_NAME = os.getenv("MY_NAME", "Nikita Chavan")

SIGNATURE = """Best Regards,
Nikita Chavan
GenAI Engineer | Generative AI | Python | LLMs | Prompt Engineering
📧 Email: chavannikita301@gmail.com
🔗 LinkedIn: linkedin.com/in/nikita-chavan-20b3b2211"""

PROFILE = """Nikita Chavan, B.Tech Computer Science graduate (2024), currently pursuing an
Advanced Certification in GenAI & Multi-Agent Systems.
Looking for GenAI/AI Engineering internship or entry-level job opportunities.
Interests: LLMs, RAG, prompt engineering, embeddings, vector databases, multi-agent systems.
Technical skills: Python, LangChain, LangGraph, CrewAI/AutoGen, FastAPI, Hugging Face,
FAISS/Pinecone, OpenAI & Gemini APIs."""

JOB_TEMPLATE = """Hi,

I'm Nikita Chavan, a B.Tech Computer Science graduate (2024) currently pursuing an Advanced Certification in GenAI & Multi-Agent Systems.

I'm actively looking for GenAI/AI Engineering internship or entry-level job opportunities where I can apply my skills in LLMs, RAG, prompt engineering, embeddings, vector databases, and multi-agent systems.

My technical skills include Python, LangChain, LangGraph, CrewAI/AutoGen, FastAPI, Hugging Face, FAISS/Pinecone, OpenAI & Gemini APIs.

Thank you for your time. I'd be happy to share my resume and project details."""

SYSTEM_PROMPT = f"""You draft emails on behalf of {MY_NAME}.
Rules:
- Write concise, clear, polite emails in the requested tone.
- You may use facts from the PROFILE below. Do not invent any other facts, dates, numbers or commitments.
- Use the PAST EMAILS (if provided) only to match tone and recall details.
- If something essential is missing, put a short placeholder like [confirm time].
- Do NOT say a resume or file is attached (this app cannot attach files). Offer to share it instead.
- Do NOT write a sign-off or signature (no "Best regards", no name at the end). It is added automatically.
- Return ONLY JSON with keys: "subject" (string), "body" (string).

PROFILE:
{PROFILE}
"""


# ---------------------------------------------------------------- gmail
@st.cache_resource
def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as f:
            f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


def _extract_text(payload) -> str:
    """Pull plain-text body out of a Gmail message payload."""
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", "ignore")
    for part in payload.get("parts", []) or []:
        text = _extract_text(part)
        if text:
            return text
    return ""


def fetch_past_emails(service, address: str, max_results: int = 3) -> str:
    """Return recent emails exchanged with `address` as context for the LLM."""
    if not address:
        return ""
    res = service.users().messages().list(
        userId="me", q=f"from:{address} OR to:{address}", maxResults=max_results
    ).execute()
    chunks = []
    for m in res.get("messages", []):
        msg = service.users().messages().get(userId="me", id=m["id"], format="full").execute()
        headers = {h["name"]: h["value"] for h in msg["payload"]["headers"]}
        body = _extract_text(msg["payload"])[:800]  # keep context short
        chunks.append(
            f"From: {headers.get('From','')}\nTo: {headers.get('To','')}\n"
            f"Subject: {headers.get('Subject','')}\n{body}\n---"
        )
    return "\n".join(chunks)


def _build_raw(to: str, subject: str, body: str) -> dict:
    msg = MIMEText(body)
    msg["to"] = to
    msg["subject"] = subject
    return {"raw": base64.urlsafe_b64encode(msg.as_bytes()).decode()}


def create_draft(service, to, subject, body) -> str:
    d = service.users().drafts().create(
        userId="me", body={"message": _build_raw(to, subject, body)}
    ).execute()
    return d["id"]


def send_email(service, to, subject, body) -> str:
    sent = service.users().messages().send(
        userId="me", body=_build_raw(to, subject, body)
    ).execute()
    return sent["id"]


# ---------------------------------------------------------------- llm
def generate_draft(instruction: str, tone: str, context: str, email_type: str) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    if email_type == "Job application / introduction":
        style = (
            "EMAIL TYPE: job application / introduction.\n"
            "Follow the structure and wording style of this example closely "
            "(short greeting, who I am, what I am looking for, my skills, polite close). "
            "Adapt it to the instruction (role, company, recipient name) when given:\n\n"
            f"{JOB_TEMPLATE}\n"
        )
    else:
        style = "EMAIL TYPE: general email.\n"
    prompt = (
        f"{style}\nTONE: {tone}\n\nINSTRUCTION: {instruction}\n\n"
        f"PAST EMAILS WITH RECIPIENT:\n{context or '(none)'}"
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        temperature=0.4,
    )
    temporary = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL")
    last_error = None
    # Try the main model 3 times, then the fallback model 2 times
    for model_name, attempts in ((MODEL, 3), (FALLBACK_MODEL, 2)):
        for attempt in range(attempts):
            try:
                resp = client.models.generate_content(
                    model=model_name, contents=prompt, config=config
                )
                return json.loads(resp.text)
            except Exception as e:
                last_error = e
                if not any(code in str(e) for code in temporary):
                    raise  # real error (bad key, bad model name...) - do not retry
                time.sleep(2 * (attempt + 1))  # wait 2s, 4s, 6s
    raise RuntimeError(
        "Gemini is busy right now. Please try again in a minute. "
        f"Last error: {last_error}"
    )


# ---------------------------------------------------------------- ui
st.set_page_config(page_title="Smart Email Agent", page_icon="✉️")
st.title("✉️ Smart Email Agent")

service = get_gmail_service()

with st.form("instruction_form"):
    to = st.text_input("Recipient email", placeholder="rahul@example.com")
    instruction = st.text_area(
        "What should the email say?",
        placeholder="Tell Rahul I can meet on Thursday afternoon and ask for the agenda.",
    )
    email_type = st.selectbox(
        "Email type", ["Job application / introduction", "General email"]
    )
    tone = st.selectbox("Tone", ["Professional", "Friendly", "Formal", "Firm but polite"])
    use_context = st.checkbox("Use past emails with this person for context", value=True)
    submitted = st.form_submit_button("Generate draft")

if submitted:
    if not to or not instruction:
        st.warning("Please enter both a recipient and an instruction.")
    else:
        with st.spinner("Reading past emails and drafting..."):
            try:
                context = fetch_past_emails(service, to) if use_context else ""
                draft = generate_draft(instruction, tone, context, email_type)
                # Writing to the widget keys makes a new draft replace the old one
                st.session_state["to_edit"] = to
                st.session_state["subj_edit"] = draft.get("subject", "")
                st.session_state["body_edit"] = draft.get("body", "").rstrip() + "\n\n" + SIGNATURE
                st.session_state["draft_ready"] = True
            except Exception as e:
                st.error(f"Could not generate draft: {e}")

if st.session_state.get("draft_ready"):
    st.subheader("Review and edit")
    to_final = st.text_input("To", key="to_edit")
    subject_final = st.text_input("Subject", key="subj_edit")
    body_final = st.text_area("Body", height=300, key="body_edit")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save as Gmail draft"):
            try:
                draft_id = create_draft(service, to_final, subject_final, body_final)
                st.success(f"Draft saved (id: {draft_id}).")
            except Exception as e:
                st.error(f"Could not save draft: {e}")
    with col2:
        confirm = st.checkbox("I have reviewed this email and want to send it")
        if st.button("🚀 Send", disabled=not confirm):
            try:
                msg_id = send_email(service, to_final, subject_final, body_final)
                st.success(f"Email sent (id: {msg_id}).")
                for k in ("to_edit", "subj_edit", "body_edit", "draft_ready"):
                    st.session_state.pop(k, None)
            except Exception as e:
                st.error(f"Could not send email: {e}")