# Smart Email Agent

An AI agent that drafts emails in your tone using Gemini, lets you review and edit them, and sends them through the Gmail API only after your approval.

## Features
- Drafts emails from a one-line instruction
- Reads past emails with the recipient to match tone and context
- Tone control: professional, friendly, formal, firm
- Human approval before sending
- Saves drafts directly to Gmail

## Tech Stack
Python, Streamlit, Gemini API, Gmail API (OAuth)

## Setup
1. Clone the repo and install dependencies:
   pip install -r requirements.txt
2. Create a Google Cloud project, enable the Gmail API, and save the OAuth file as `credentials.json`.
3. Create a `.env` file with `GEMINI_API_KEY`, `GEMINI_MODEL` and `MY_NAME`.
4. Run:
   streamlit run app.py

## Safety
- Emails are never sent without explicit confirmation
- Secrets are kept out of the repo via `.gitignore`

