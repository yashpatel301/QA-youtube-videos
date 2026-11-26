# QA-youtube-videos

A Streamlit app that answers questions about a YouTube video from its transcript. You enter a video ID, pick the transcript language and the language of your question, and the app retrieves the relevant parts of the transcript and answers with GPT-3.5-turbo.

## What it does

- Fetches the video transcript with `youtube-transcript-api` in the language you select (`en`, `es`, `hi`, `fr`, `de`, `it`, `pt`, `ru`).
- Splits the transcript into chunks and embeds them with OpenAI `text-embedding-3-small`. Embeddings are stored in a local FAISS index under `faiss_index/<video_id>/` and reused on later questions for the same video.
- Retrieves the five most similar chunks for your question.
- If your question is in a different language from the transcript, translates the question into the transcript language before retrieval.
- Answers with `gpt-3.5-turbo`, then translates the answer into English for display.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with your OpenAI key:

```
OPENAI_API_KEY=your_key_here
```

## Run

```bash
streamlit run main.py
```
