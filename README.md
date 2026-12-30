---
title: Video Streaming Assistant API
emoji: 🎥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Video Streaming Assistant

Video Streaming Assistant is a full-stack YouTube discovery and video Q&A application. It turns a natural-language learning request into ranked YouTube recommendations, then lets you select a video and ask questions using nearby video frames and its transcript.

The backend is built with FastAPI and Python. The frontend is built with React, TypeScript, and Vite.

## Features

- Search YouTube for videos using natural-language prompts
- Generate related search queries with an LLM
- Rank videos using semantic retrieval and cross-encoder ranking
- Filter and rank results by metadata such as duration and popularity
- Play the selected YouTube video in the browser
- Ask questions about a selected video at the current playback timestamp
- Use YouTube captions or a Whisper-generated fallback transcript
- Analyze the relevant video frames with Google Gemini

## Technology

| Area | Technologies |
| --- | --- |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| AI and retrieval | LangChain, Sentence Transformers, FAISS, Cross Encoders |
| Video processing | yt-dlp, OpenCV, Whisper, ffmpeg |
| YouTube data | YouTube Data API, YouTube Transcript API |
| Frontend | React 19, TypeScript, Vite |

## Project Structure

```text
Video-Streaming-Assistant/
├── main.py                    # FastAPI application and API routes
├── Backend/
│   └── models.py              # Request and response schemas
├── src/
│   ├── main.py                # Search and video-Q&A orchestration
│   ├── frame_extractor.py     # Frame, audio, and transcript extraction
│   ├── prompt_preprocessor.py # Query preprocessing
│   ├── videoID_retrieval.py   # Semantic video retrieval
│   ├── searching_ranking.py   # Result ranking
│   └── helper/                # Dataset, models, prompts, and index helpers
└── frontend/
    ├── src/App.tsx            # Main React interface
    └── package.json           # Frontend scripts and dependencies
```

## Prerequisites

Install the following before running the project:

- Python 3.10 or newer
- Node.js 20.19 or newer
- npm
- ffmpeg, available on your system `PATH`
- A YouTube Data API key
- An OpenAI API key
- A Google API key for Gemini
- Optional: a Hugging Face token for private or rate-limited model downloads

### Obtain API keys

- **YouTube Data API:** Create a project in the [Google Cloud Console](https://console.cloud.google.com/), enable **YouTube Data API v3**, and create an API key.
- **OpenAI:** Create an API key in the [OpenAI Platform](https://platform.openai.com/api-keys).
- **Google Gemini:** Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
- **Hugging Face:** Create a token at [Hugging Face](https://huggingface.co/settings/tokens) if you need authenticated model access.

ffmpeg can be installed with a system package manager. For example:

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# macOS with Homebrew
brew install ffmpeg

# Windows with Chocolatey
choco install ffmpeg
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/abhijay029/Video-Streaming-Assistant.git
cd Video-Streaming-Assistant
```

### 2. Configure environment variables

Create a `.env` file in the repository root:

```dotenv
YOUTUBE_API_KEY=your_youtube_data_api_key
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_gemini_api_key
HF_TOKEN=your_optional_hugging_face_token
```

`HF_TOKEN` is optional and can be omitted when public Hugging Face models are accessible without authentication.

### 3. Set up the Python backend

Create and activate a virtual environment:

```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the backend dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn
```

The backend dependencies will download the required machine-learning models the first time they are used. Internet access is therefore required for initial startup and searches.

Start the API from the repository root:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive API documentation is available at `http://localhost:8000/docs`.

### 4. Set up the React frontend

Open a second terminal and install the frontend dependencies:

```bash
cd frontend
npm install
npm run dev
```

Vite will print the local frontend URL, normally `http://localhost:5173`.

Keep both terminals running: the frontend sends search and question requests to `http://localhost:8000`.

## Usage

1. Open `http://localhost:5173`.
2. Enter a learning or video topic in the search field.
3. Choose the number of results and start the search.
4. Select a ranked video.
5. Ask a question while using the YouTube player or its current timestamp.

## API Endpoints

### Health check

```bash
curl http://localhost:8000/health
```

### Retrieve ranked videos

```bash
curl -X POST http://localhost:8000/retrieve/ \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Learn FastAPI backend development","k":10}'
```

### Ask about a video

```bash
curl -X POST http://localhost:8000/videoquery/ \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "0:00:30",
    "url": "https://www.youtube.com/watch?v=VIDEO_ID",
    "query": "What is the main idea explained here?",
    "context_seconds": 3,
    "fps_sample": 1
  }'
```

## Local Development Commands

Backend:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Frontend:

```bash
cd frontend
npm run dev
npm run build
npm run lint
npm run preview
```

## Troubleshooting

- **Backend import or missing package:** Confirm that the virtual environment is active and run `python -m pip install -r requirements.txt`.
- **YouTube API errors:** Verify `YOUTUBE_API_KEY`, confirm YouTube Data API v3 is enabled, and check your API quota.
- **Gemini errors:** Verify `GOOGLE_API_KEY` and that Gemini API access is enabled for the key.
- **OpenAI query-generation errors:** Verify `OPENAI_API_KEY` and ensure the configured model is available to the account.
- **Model download failures:** Check internet access and set `HF_TOKEN` if the Hugging Face download requires authentication.
- **No captions and Whisper fallback fails:** Confirm ffmpeg is installed and available on `PATH`.
- **CORS errors:** The frontend is permitted by the backend at `http://localhost:5173` and `http://localhost:3000`.
- **Windows and dataset paths:** Some source files use Windows-style backslash paths. If running on Linux or macOS, the dataset path references may need to be made platform-independent before the search endpoint can run.

## Contributing

Contributions are welcome. Before submitting a pull request:

1. Create a focused branch.
2. Keep API changes synchronized between FastAPI models and the React client.
3. Run the frontend lint and build checks.
4. Test any affected backend endpoint through `/docs` or `curl`.

## License

No license is currently specified by this repository. Copyright terms should be clarified before reuse or redistribution.
