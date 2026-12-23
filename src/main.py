from prompt_preprocessor import PromptPreprocessor
from videoID_retrieval import VideoIDRetriever
from pprint import pprint
from frame_extractor import FrameExtractor
from video_frame_intrpreter import FrameInterpreter
from video_query_responder import VideoAssistant
from rag_to_url import RAGFetcher
from searching_ranking import VideoRanker
from helper.dataset import Dataset
import sys
from datetime import datetime

class RankedVideos:
    
    def __init__(self):
        
        self.VEC_DB_PATH = "Dataset\\video_index.faiss"
        self.df = Dataset.get_dataframe()

        print("DEBUG: LINE 18, DATAFRAME LOADED. \n")
        
        self.preprocessor = PromptPreprocessor()
        self.retriever = VideoIDRetriever(vecDB_path = self.VEC_DB_PATH, dataframe = self.df)
        self.ranker = VideoRanker()
        
        print("DEBUG: LINE 25, RankedVideos CONSTRUCTOR EXECUTED. \n")

    def get_ranked_videos(self, prompt: str, k = 5):

        meta, vec, duration = self.preprocessor.preprocess(prompt)

        duration_name = list(duration.keys())[0]
        duration_score = duration.get(duration_name, 0)

        duration_filter = duration_name if duration_score > 0 else None

        print("")
        
        print("Prompt vector: ", vec.shape)

        results = self.retriever.get_videoIDs(meta["raw_prompt"], vec, k)

        print("")

        print("Video IDs Retrieved: ", len(results.keys()))
        
        cross_scores = [item[1]["cross"] for item in results.items()]
        
        videoIDs = list(results.keys())
        
        #get the url
        self.url_fetcher = RAGFetcher(dataframe = self.df, cross_scores = cross_scores, videoIDs = videoIDs)
        result = self.url_fetcher.get_rag_results()

        #rank the videos and return the ranked videos.
        
        ranked_videos = self.ranker.rank(rag_results = result, weights = meta["weights"], duration = duration_filter)

        self.ranker.display_results(ranked_videos)

        return ranked_videos

class VideoQuery:
    
    def __init__(self):
        
        self.extractor = FrameExtractor()

        self.interpretor = FrameInterpreter()

        self.responder = VideoAssistant()
    
    def get_response(self, userquery, youtube_url, timestamp, context_seconds = 3, fps_sample = 2):

        context = self.extractor.build_video_context(
            youtube_url = youtube_url, 
            timestamp = timestamp, 
            context_seconds = context_seconds,
            fps_sample = fps_sample
            )
        
        frames = context['frames']
        transcript = context['transcript']

        interpretaion = self.interpretor.interpret_frames(frames = frames, transcript = transcript)

        answer = self.responder.answer_question(question = userquery, context = interpretaion)

        return answer


def test_feature_1():
    
    print("Enter Prompt: " )
    # prompt = sys.stdin.read()

    prompt = "Recent Popular short form videos."
    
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

    pprint(answer)

if __name__ == "__main__":

    url = "https://www.youtube.com/watch?v=29ZQ3TDGgRQ"
    test_feature_1()
    # test_feature_2(url)