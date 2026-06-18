# AskVid — AI-Powered YouTube Video Chatbot

AskVid is a Retrieval-Augmented Generation (RAG) application that allows users to chat with any YouTube video using its transcript. Simply provide a YouTube URL, and AskVid fetches the transcript, creates a FAISS vector database, and enables intelligent question-answering powered by Llama 3.3 70B through Groq.

## Features

* 🎥 Load any YouTube video using URL or Video ID
* 📝 Automatic transcript extraction
* 🔍 Semantic search using FAISS vector database
* 🤖 AI-powered question answering with Llama 3.3 70B
* ⚡ Fast inference via Groq API
* 💬 Interactive chat interface
* 🎨 Modern cyberpunk-inspired Streamlit UI
* 📚 Retrieval-Augmented Generation (RAG) architecture

## Tech Stack

* **Frontend:** Streamlit
* **LLM:** Llama 3.3 70B (Groq)
* **Embeddings:** all-MiniLM-L6-v2
* **Vector Database:** FAISS
* **Framework:** LangChain
* **Transcript Source:** YouTube Transcript API

## How It Works

1. User enters a YouTube URL or Video ID.
2. Transcript is fetched from YouTube.
3. Transcript is split into chunks.
4. Embeddings are generated using MiniLM.
5. FAISS creates a searchable vector index.
6. Relevant transcript chunks are retrieved for each query.
7. Llama 3.3 generates context-aware answers.

## Installation

```bash
git clone https://github.com/yourusername/askvid.git
cd askvid

pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

Run the application:

```bash
streamlit run app.py
```

## Example Questions

* What is the main topic of this video?
* Summarize the video in 5 points.
* What are the key takeaways?
* Explain the concept discussed at the beginning.
* What tools or technologies are mentioned?

## Project Structure

```text
AskVid/
│
├── app.py
├── .env
├── requirements.txt
└── README.md
```

## Future Improvements

* Support videos without transcripts using speech-to-text.
* Multi-video knowledge base.
* Chat history persistence.
* Source citations for answers.
* Video timestamp references.
* PDF export of conversations.

## Author

Developed by HMS as an AI-powered YouTube RAG Chatbot leveraging modern LLM and vector search technologies.
