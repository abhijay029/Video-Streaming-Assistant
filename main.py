from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from Backend import models

from src import main

#Initialization of features
retriever = None
query_responder = None

app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/retrieve/", response_model = models.RetrieveResponse)
def retrieve(request: models.RetrieveRequest):

    global retriever

    if retriever is None:
        retriever = main.RankedVideos()
        
    ranked_videos = retriever.get_ranked_videos(prompt = request.prompt, k = request.k)
    return {"ranked_videos": ranked_videos}

@app.post("/videoquery/", response_model = models.VideoQueryResponse)
def videoquery(request: models.VideoQueryRequest):

    global query_responder
    
    if query_responder is None:
        query_responder = main.VideoQuery()

    llm_response = query_responder.get_response(
        userquery = request.query,
        youtube_url = request.url,
        timestamp = request.timestamp.total_seconds(),
        context_seconds = request.context_seconds,
        fps_sample = request.fps_sample)

    answer = llm_response[0].get("text", "")
    return {"answer": answer}