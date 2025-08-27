import cv2
import os
from mage_ai.data_preparation.decorators import data_loader, transformer, data_exporter

VIDEO_FOLDER = "/content/drive/MyDrive/Graduation  Group 3/training_data"
OUTPUT_BASE_FOLDER = "/content/drive/MyDrive/extracted_frames"

@data_loader
def load_video_paths(*args, **kwargs):
    if not os.path.exists(VIDEO_FOLDER):
        raise FileNotFoundError(f"Video folder does not exist: {VIDEO_FOLDER}")

    video_files = [
        os.path.join(VIDEO_FOLDER, f)
        for f in os.listdir(VIDEO_FOLDER)
        if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.flv'))
    ]
    return video_files


@transformer
def calculate_video_metadata(video_files, *args, **kwargs):
    metadata_list = []
    for video_path in video_files:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_path}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration_seconds = total_frames / fps if fps > 0 else 0

        metadata_list.append({
            'path': video_path,
            'name': os.path.splitext(os.path.basename(video_path))[0],
            'total_frames': total_frames,
            'fps': fps,
            'duration_seconds': duration_seconds
        })
        cap.release()
    return metadata_list


@data_exporter
def extract_frames(metadata_list, *args, **kwargs):
    os.makedirs(OUTPUT_BASE_FOLDER, exist_ok=True)

    for meta in metadata_list:
        video_path = meta['path']
        video_name = meta['name']
        fps = meta['fps']
        duration = int(meta['duration_seconds'])
        total_extracted_frames = duration * 30  # Target: 30 frames per second

        output_folder = os.path.join(OUTPUT_BASE_FOLDER, video_name)
        os.makedirs(output_folder, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_name}")
            continue

        frame_number = 0
        saved_frame_count = 0
        frame_step = int(fps // 30) if fps >= 30 else 1

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1
            if frame_number % frame_step == 0:
                frame_filename = f"{video_name}_frame{saved_frame_count:04d}.jpg"
                frame_path = os.path.join(output_folder, frame_filename)
                cv2.imwrite(frame_path, frame)
                saved_frame_count += 1

            if saved_frame_count >= total_extracted_frames:
                break

        cap.release()
        print(f"✅ Saved {saved_frame_count} frames from {video_name} into {output_folder}")
