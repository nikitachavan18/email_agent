"""
Smart Email Drafting & Sending Agent
Gmail API + Gemini + Streamlit

Flow: instruction -> fetch past emails with recipient (context) -> Gemini drafts
      -> you review/edit -> save as Gmail draft or send (only after confirmation)
"""

import os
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
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MY_NAME = os.getenv("MY_NAME", "Your Name")

SYSTEM_PROMPT = f"""You draft emails on behalf of {MY_NAME}.
Rules:
- Write concise, clear, polite emails in the requested tone.
- Use the PAST EMAILS (if provided) only to match tone and recall details.
- NEVER invent dates, numbers, commitments or facts not given in the instruction or context.
- If something essential is missing, put a short placeholder like [confirm time].
- Sign off with the name: {MY_NAME}.
- Return ONLY JSON with keys: "subject" (string), "body" (string).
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
def generate_draft(instruction: str, tone: str, context: str) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        f"TONE: {tone}\n\nINSTRUCTION: {instruction}\n\n"
        f"PAST EMAILS WITH RECIPIENT:\n{context or '(none)'}"
    )
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    return json.loads(resp.text)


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
                draft = generate_draft(instruction, tone, context)
                st.session_state["to"] = to
                st.session_state["subject"] = draft.get("subject", "")
                st.session_state["body"] = draft.get("body", "")
            except Exception as e:
                st.error(f"Could not generate draft: {e}")

if "body" in st.session_state:
    st.subheader("Review and edit")
    st.session_state["to"] = st.text_input("To", value=st.session_state["to"], key="to_edit")
    st.session_state["subject"] = st.text_input("Subject", value=st.session_state["subject"], key="subj_edit")
    st.session_state["body"] = st.text_area("Body", value=st.session_state["body"], height=300, key="body_edit")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save as Gmail draft"):
            draft_id = create_draft(
                service, st.session_state["to"], st.session_state["subject"], st.session_state["body"]
            )
            st.success(f"Draft saved (id: {draft_id}).")
    with col2:
        confirm = st.checkbox("I have reviewed this email and want to send it")
        if st.button("🚀 Send", disabled=not confirm):
            msg_id = send_email(
                service, st.session_state["to"], st.session_state["subject"], st.session_state["body"]
            )
            st.success(f"Email sent (id: {msg_id}).")
            for k in ("to", "subject", "body"):
                st.session_state.pop(k, None)