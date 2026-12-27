
import os
import cv2
import glob
import base64
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, parse_qs

import yt_dlp
import whisper_timestamped as whisper

from yt_dlp.utils import download_range_func
from youtube_transcript_api import YouTubeTranscriptApi


class FrameExtractor:

    def __init__(self):

        self.frames = None
        self.transcript = None

        # Load Whisper only when captions are unavailable.
        self.whisper_model = None

    # --------------------------------------------------
    # 1. Extract YouTube video ID
    # --------------------------------------------------

    def get_video_id(self, youtube_url):

        parsed = urlparse(youtube_url)

        if parsed.hostname in ("youtu.be", "www.youtu.be"):
            return parsed.path.lstrip("/")

        if parsed.hostname and parsed.hostname.endswith("youtube.com"):

            if parsed.path == "/watch":
                return parse_qs(parsed.query).get("v", [None])[0]

            parts = parsed.path.strip("/").split("/")

            if len(parts) >= 2 and parts[0] in (
                "shorts", "embed", "live"
            ):
                return parts[1]

        raise ValueError("Invalid YouTube URL")

    # --------------------------------------------------
    # 2. Download only the required video segment
    # --------------------------------------------------

    def download_video_segment(
        self,
        youtube_url,
        video_path,
        start_time,
        end_time
    ):

        print(
            f"Downloading video segment: "
            f"{start_time:.2f}s - {end_time:.2f}s"
        )

        ydl_opts = {

            # Prefer a low-quality progressive format
            # containing both video and audio.
            'format': 'worst[ext=mp4]/worst',

            'outtmpl': video_path,

            'quiet': True,
            'no_warnings': True,
            'noplaylist': True,

            # Download only the requested time range.
            'download_ranges': download_range_func(
                None,
                [(start_time, end_time)]
            ),

            # Merge formats into MP4 if required.
            'merge_output_format': 'mp4',

            "remote_components": ["ejs:github"],
            "js_runtimes": {"deno": {}},
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            ydl.download([youtube_url])

        # Find the actual downloaded file.
        # Its extension can vary depending on the selected format.

        downloaded_files = glob.glob(
            video_path.replace(".%(ext)s", ".*")
        )

        downloaded_files = [
            path for path in downloaded_files
            if os.path.isfile(path)
            and not path.endswith((".part", ".ytdl"))
        ]

        if not downloaded_files:
            raise RuntimeError(
                "Video segment download failed."
            )

        return downloaded_files[0]

    # --------------------------------------------------
    # 3. Extract selected frames
    # --------------------------------------------------

    def extract_frames(
        self,
        video_path,
        timestamp,
        segment_start,
        context_seconds=3,
        fps_sample=1
    ):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open downloaded video")

        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if video_fps <= 0:
            cap.release()
            raise ValueError("Invalid video FPS")

        # Convert absolute YouTube timestamps into
        # timestamps relative to the downloaded segment.

        absolute_timestamps = []

        for i in range(
            int(context_seconds * fps_sample) + 1
        ):

            ts = timestamp - (i / fps_sample)

            if ts >= segment_start:
                absolute_timestamps.append(ts)

        absolute_timestamps = sorted(
            set(absolute_timestamps)
        )

        extracted_frames = []

        for absolute_ts in absolute_timestamps:

            local_ts = absolute_ts - segment_start

            frame_idx = int(local_ts * video_fps)

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_idx
            )

            ret, frame = cap.read()

            if ret:
                extracted_frames.append(frame)

        cap.release()

        return extracted_frames

    # --------------------------------------------------
    # 4. Encode frames
    # --------------------------------------------------

    def encode_frames_to_base64(self, frames):

        base64_frames = []

        for frame in frames:

            _, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            encoded = base64.b64encode(
                buffer
            ).decode("utf-8")

            base64_frames.append(encoded)

        return base64_frames

    # --------------------------------------------------
    # 5. Fetch only relevant YouTube transcript segments
    # --------------------------------------------------

    def get_transcript_from_youtube(
        self,
        video_id,
        start_time,
        end_time
    ):

        try:

            transcript = YouTubeTranscriptApi().fetch(
                video_id = video_id, languages = ["en"]
            )

            selected_segments = []

            for segment in transcript:

                segment_start = segment.start

                segment_end = (
                    segment_start + segment.duration
                )

                # Keep only overlapping transcript segments.

                if (
                    segment_start < end_time
                    and segment_end > start_time
                ):

                    selected_segments.append(
                        segment.text
                    )

            return " ".join(selected_segments)

        except Exception as e:

            print(
                "YouTube transcript unavailable:",
                e
            )

            return None

    # --------------------------------------------------
    # 6. Extract audio from the downloaded segment
    # --------------------------------------------------

    def extract_audio_segment(
        self,
        video_path,
        audio_path
    ):

        print("Extracting audio from selected video segment")

        subprocess.run(
            [
                "ffmpeg",
                "-y",

                "-i", video_path,

                "-vn",

                "-ac", "1",
                "-ar", "16000",

                "-c:a", "pcm_s16le",

                audio_path
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        return audio_path

    # --------------------------------------------------
    # 7. Load Whisper lazily
    # --------------------------------------------------

    def load_whisper(self):

        if self.whisper_model is None:

            print("Loading Whisper tiny model")

            self.whisper_model = whisper.load_model(
                "tiny"
            )

        return self.whisper_model

    # --------------------------------------------------
    # 8. Transcribe only selected audio
    # --------------------------------------------------

    def extract_transcript_whisper(
        self,
        audio_path
    ):

        model = self.load_whisper()

        print("Generating transcript using Whisper")

        result = whisper.transcribe(
            model,
            audio_path,
            language="en"
        )

        transcript = " ".join(
            segment["text"]
            for segment in result["segments"]
        )

        return transcript

    # --------------------------------------------------
    # 9. Build video context using parallel execution
    # --------------------------------------------------

    def build_video_context(
        self,
        youtube_url,
        timestamp,
        context_seconds=6,
        fps_sample=1
    ):

        video_id = self.get_video_id(
            youtube_url
        )

        # Requested video window:
        #
        # Start: timestamp - context_seconds
        # End:   timestamp + 2 seconds

        segment_start = max(
            0,
            timestamp - context_seconds
        )

        segment_end = timestamp + 2

        video_context = {
            "frames": [],
            "transcript": "",
            "timestamp": timestamp
        }

        with tempfile.TemporaryDirectory() as tmpdir:

            video_path = os.path.join(
                tmpdir,
                "video.%(ext)s"
            )

            audio_path = os.path.join(
                tmpdir,
                "audio.wav"
            )

            # ------------------------------------------
            # Run video downloading and caption retrieval
            # concurrently.
            # ------------------------------------------

            with ThreadPoolExecutor(
                max_workers=2
            ) as executor:

                video_future = executor.submit(
                    self.download_video_segment,
                    youtube_url,
                    video_path,
                    segment_start,
                    segment_end
                )

                transcript_future = executor.submit(
                    self.get_transcript_from_youtube,
                    video_id,
                    segment_start,
                    segment_end
                )

                # Wait for both independent operations.

                downloaded_video = video_future.result()

                transcript = transcript_future.result()

            # ------------------------------------------
            # Extract frames from downloaded segment
            # ------------------------------------------

            frames = self.extract_frames(
                video_path=downloaded_video,
                timestamp=timestamp,
                segment_start=segment_start,
                context_seconds=context_seconds,
                fps_sample=fps_sample
            )

            video_context["frames"] = (
                self.encode_frames_to_base64(frames)
            )

            # ------------------------------------------
            # Whisper fallback
            # ------------------------------------------

            if not transcript:

                print(
                    "No YouTube captions found. "
                    "Using Whisper fallback."
                )

                # Extract audio only from the downloaded
                # partial video.

                self.extract_audio_segment(
                    downloaded_video,
                    audio_path
                )

                # Whisper processes only this audio file.
                # No full-video transcription is performed.

                transcript = self.extract_transcript_whisper(
                    audio_path
                )

            video_context["transcript"] = (
                transcript or ""
            )

        return video_context


# ------------------------------------------------------
# Standalone testing
# ------------------------------------------------------

if __name__ == "__main__":

    youtube_url = (
        "https://www.youtube.com/watch?v=hDKCxebp88A"
    )

    timestamp = 60.0

    extractor = FrameExtractor()

    print("Starting optimized VideoQuery extraction")

    context = extractor.build_video_context(
        youtube_url=youtube_url,
        timestamp=timestamp,
        context_seconds=5,
        fps_sample=1
    )

    print("\n--- Extracted Video Context ---")

    print("Timestamp:", context["timestamp"])

    print(
        "Number of frames:",
        len(context["frames"])
    )

    print(
        "Transcript:",
        context["transcript"]
    )