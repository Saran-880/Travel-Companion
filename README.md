# NiVU – AI Travel Companion ✈️

NiVU is an AI-powered travel companion that helps users explore destinations, discover events, and get travel-related information through text and voice conversations.

## Features

- AI-powered travel assistance using Groq LLM.
- RAG-based responses using travel and event data.
- Voice interaction with Speech-to-Text and Text-to-Speech.
- Multilingual support.
- Travel destination and event discovery.
- Chat history and search.
- Role-based access with Super Admin, Admin, and Client.
- Multi-tenant data management.

## Technologies Used

- Python
- FastAPI
- LangChain
- Groq
- Hugging Face Embeddings
- ChromaDB
- SQLite
- HTML, CSS, JavaScript
- AudicLabs

## Project Structure

```text
NiVU/
├── db.py
├── main.py
├── rag.py
├── nivu_index.html
├── nivu_travel_data.csv
├── nivu_events.csv
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd NiVU
```

2. Create and activate a virtual environment:

```bash
python -m venv myenv
myenv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file and add your API keys:

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
AUDICLABS_API_KEY=your_audiclabs_api_key
```

5. Run the application:

```bash
uvicorn main:app --reload
```

6. Open in your browser:

```text
http://127.0.0.1:8000/nivu
```
