import os
import subprocess
import shutil
from typing import Optional

def extract_frames(video_path: str, output_dir: str) -> None:
    """
    Extracts frames from a video file using FFmpeg.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory to save the extracted frames.
    
    Raises:
        FileNotFoundError: If video_path does not exist.
        RuntimeError: If FFmpeg fails.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # Extract frames
    # -i: input file
    # %06d.png: output pattern (6 digits, png)
    cmd = [
        "ffmpeg",
        "-i", video_path,
        os.path.join(output_dir, "%06d.png")
    ]

    print(f"Extracting frames from {video_path} to {output_dir}...")
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg failed to extract frames: {e.stderr.decode()}")

def assemble_video(frames_dir: str, output_path: str, fps: float) -> None:
    """
    Assembles frames into a video file using FFmpeg.

    Args:
        frames_dir: Directory containing the frames.
        output_path: Path to the output video file.
        fps: Frame rate of the output video.
    
    Raises:
        RuntimeError: If FFmpeg fails.
    """
    if os.path.exists(output_path):
        os.remove(output_path)

    # Assemble video
    # -framerate: input frame rate
    # -i: input pattern
    # -c:v: video codec (libx264)
    # -pix_fmt: pixel format (yuv420p for compatibility)
    cmd = [
        "ffmpeg",
        "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "%06d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-y", # Overwrite output file
        output_path
    ]

    print(f"Assembling video to {output_path} at {fps} fps...")
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg failed to assemble video: {e.stderr.decode()}")

def get_video_fps(video_path: str) -> float:
    """
    Gets the frame rate of a video file using ffprobe.

    Args:
        video_path: Path to the video file.

    Returns:
        Frame rate of the video.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    
    try:
        result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        fps_str = result.stdout.decode().strip()
        num, den = map(int, fps_str.split('/'))
        return num / den
    except Exception as e:
        print(f"Warning: Could not determine FPS using ffprobe ({e}). Defaulting to 30.0.")
        return 30.0
