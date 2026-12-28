from src.prompt_preprocessor import PromptPreprocessor
from src.videoID_retrieval import VideoIDRetriever
from pprint import pprint
from src.frame_extractor import FrameExtractor
from src.video_query_responder import VideoAssistant
from src.rag_to_url import RAGFetcher
from src.searching_ranking import VideoRanker
import sys
from datetime import datetime
from src.helper.data_generator import create_dataset
from src.helper.faiss_index_creation import create_index
import pandas as pd

class RankedVideos:
    
    def __init__(self):
        
        self.preprocessor = PromptPreprocessor()
        
        self.ranker = VideoRanker()
        
        print("DEBUG: LINE 25, RankedVideos CONSTRUCTOR EXECUTED. \n")

    def handle_dataframe(self):

        self.df["tags"] = self.df["tags"].apply(
                    lambda x: ", ".join(map(str, x)) 
                    if isinstance(x, list)else str(x) 
                    if pd.notna(x) else "")

        self.df["published_at"] = pd.to_datetime(self.df["published_at"], errors="coerce")

    def get_ranked_videos(self, prompt: str, k = 5):

        #Preprocessing of the user Query
        meta, vec, duration = self.preprocessor.preprocess(prompt)

        duration_name = list(duration.keys())[0]
        duration_score = duration.get(duration_name, 0)

        duration_filter = duration_name if duration_score > 0 else None

        #Creation of the yt_videos.csv video_index.faiss
        self.df = create_dataset(prompt = meta["raw_prompt"])

        #Handle Dataset Column types requirements
        self.handle_dataframe()

        # Creating video vector database
        self.index, _ = create_index(df = self.df)

        #Retrieve the relevant video IDS from the Vector DB based on user's prompt 
        print("")
        
        print("Prompt vector: ", vec.shape)

        self.retriever = VideoIDRetriever(dataframe = self.df, index = self.index)
        results = self.retriever.get_videoIDs(meta["raw_prompt"], vec, max((k * 3), 50))

        print("")

        print("Video IDs Retrieved: ", len(results.keys()))
        
        cross_scores = [item[1]["cross"] for item in results.items()]
        
        videoIDs = list(results.keys())
        
        #get the url of the videoIDs retrieved
        self.url_fetcher = RAGFetcher(dataframe = self.df, cross_scores = cross_scores, videoIDs = videoIDs)
        result = self.url_fetcher.get_rag_results()

        #rank the videos and return the ranked videos.
        
        ranked_videos = self.ranker.rank(rag_results = result, weights = meta["weights"], duration = duration_filter)

        self.ranker.display_results(ranked_videos)

        return ranked_videos[:k]

class VideoQuery:
    
    def __init__(self):
        
        self.extractor = FrameExtractor()

        self.responder = VideoAssistant()

        print("DEBUG: LINE 87, VideoQuery CONSTRUCTOR EXECUTED. \n")
        
    def get_response(self, userquery, youtube_url, timestamp, context_seconds = 3, fps_sample = 2):

        context = self.extractor.build_video_context(
            youtube_url = youtube_url, 
            timestamp = timestamp, 
            context_seconds = context_seconds,
            fps_sample = fps_sample
            )

        if context is None:
            raise RuntimeError(
                "Failed to build video context. "
            )

        frames = context['frames']
        transcript = context['transcript']
        
        answer = self.responder.answer_question(frames = frames, transcript = transcript, question = userquery)

        return answer


def test_feature_1():
    
    print("Enter Prompt: " )
    # prompt = sys.stdin.read()

    prompt = "I want to learn FastAPI Backend development."
    
    video_fetcher = RankedVideos()

    ranked = video_fetcher.get_ranked_videos(prompt = prompt)


def test_feature_2(url):

    user_Query = "what is the character name in the wallpaper?"
    
    print("Enter Prompt: " )
    prompt = sys.stdin.read()

    print("Enter time like hours:minutes:seconds : ")
    timestamp = sys.stdin.read()

    time_parts = [x.strip() for x in timestamp.split(":")]

    hour, minute, second = 0, 0, 0

    if len(time_parts) == 3:
        hour, minute, second = map(int, time_parts)
        second += (hour * 3600) + (minute * 60)

    elif len(time_parts) == 2:
        minute, second = map(int, time_parts)
        second += minute * 60

    elif len(time_parts) == 1:
        second = int(time_parts[0])

    else:
        raise ValueError("Please enter the time in proper time format.")


    # youtube_url = "https://youtu.be/nVyD6THcvDQ"  # Example URL
    
    youtube_url = url

    timestamp = second

    vq = VideoQuery()
    answer = vq.get_response(userquery = prompt, youtube_url = youtube_url, timestamp = timestamp)

    print(type(answer))
    pprint(answer)


if __name__ == "__main__":

    url = "https://www.youtube.com/watch?v=29ZQ3TDGgRQ"
    # test_feature_1()
    test_feature_2(url)