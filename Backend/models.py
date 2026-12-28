from pydantic import BaseModel, HttpUrl, Field, AfterValidator
from datetime import timedelta
from typing import Annotated

# Video Retrieve Feature

class RetrieveRequest(BaseModel):
    prompt: str
    k: int = 10

class VideoDetails(BaseModel):
    video_id: str
    title: str = "Untitled"
    channel: str = "Unknown"
    url: str
    embed_url: str
    views: int = 0
    likes: int = 0
    comments: int = 0
    duration: str = "N/A"
    topic: str = "N/A"
    year: str | int = "N/A"
    like_ratio: float = 0.0
    engagement: float = 0.0
    recency: float = 0.0
    popularity: float = 0.0
    like_view_ratio: float = 0.0
    score: float = 0.0

class RetrieveResponse(BaseModel):
    ranked_videos: list[VideoDetails]


# Video Querying Feature

HttpUrlStr = Annotated[HttpUrl, AfterValidator(str)]
class VideoQueryRequest(BaseModel):
    timestamp: timedelta = Field(description = "Represents a point in video, it is in seconds", gt=timedelta(seconds=0))
    url: HttpUrlStr
    query: str
    context_seconds: int = 3
    fps_sample: int = 1

class VideoQueryResponse(BaseModel):
    answer: str