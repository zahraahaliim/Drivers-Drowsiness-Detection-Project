import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from mage_ai.data_preparation.decorators import data_loader, transformer, data_exporter
import matplotlib.pyplot as plt

@data_loader
def load_frame_folders(frame_folders: list, *args, **kwargs):
    # Expecting a list of subfolders containing frames for each video
    return frame_folders

@transformer
def extract_features(frame_folders: list, *args, **kwargs):
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

    def calculate_ear(landmarks, eye_indices):
        A = np.linalg.norm(landmarks[eye_indices[1]] - landmarks[eye_indices[5]])
        B = np.linalg.norm(landmarks[eye_indices[2]] - landmarks[eye_indices[4]])
        C = np.linalg.norm(landmarks[eye_indices[0]] - landmarks[eye_indices[3]])
        return (A + B) / (2.0 * C)

    def calculate_mar(landmarks):
        A = np.linalg.norm(landmarks[13] - landmarks[19])
        B = np.linalg.norm(landmarks[14] - landmarks[18])
        C = np.linalg.norm(landmarks[15] - landmarks[17])
        D = np.linalg.norm(landmarks[12] - landmarks[16])
        return (A + B + C) / (3.0 * D)

    def get_head_pose(landmarks, image_shape):
        image_points = np.array([
            landmarks[1], landmarks[152], landmarks[263],
            landmarks[33], landmarks[287], landmarks[57]
        ], dtype="double")

        model_points = np.array([
            [0.0, 0.0, 0.0],
            [0.0, -63.6, -12.5],
            [43.3, 32.7, -26],
            [-43.3, 32.7, -26],
            [28.9, -28.9, -24.1],
            [-28.9, -28.9, -24.1],
        ])

        focal_length = image_shape[1]
        center = (image_shape[1] / 2, image_shape[0] / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs
        )
        rmat, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        return angles  # pitch, yaw, roll

    all_data = []

    for folder_path in frame_folders:
        video_name = os.path.basename(folder_path)
        for frame_file in tqdm(sorted(os.listdir(folder_path)), desc=f"Processing {video_name}"):
            frame_path = os.path.join(folder_path, frame_file)
            image = cv2.imread(frame_path)
            if image is None:
                continue

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_image)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                h, w = image.shape[:2]
                landmark_points = np.array([(lm.x * w, lm.y * h) for lm in landmarks.landmark])

                left_eye_indices = [362, 385, 387, 263, 373, 380]
                right_eye_indices = [33, 160, 158, 133, 153, 144]
                left_ear = calculate_ear(landmark_points, left_eye_indices)
                right_ear = calculate_ear(landmark_points, right_eye_indices)
                ear = (left_ear + right_ear) / 2.0

                mar = calculate_mar(landmark_points)
                pitch, yaw, roll = get_head_pose(landmark_points, image.shape)

                all_data.append({
                    'video': video_name,
                    'frame': frame_file,
                    'EAR': ear,
                    'MAR': mar,
                    'Pitch': pitch,
                    'Yaw': yaw,
                    'Roll': roll
                })

    df = pd.DataFrame(all_data)
    ear_threshold = df['EAR'].mean() - df['EAR'].std()
    mar_threshold = df['MAR'].mean() + df['MAR'].std()

    def assign_label(row):
        if row['MAR'] > mar_threshold:
            return 'yawning'
        elif row['EAR'] < ear_threshold:
            return 'drowsy'
        else:
            return 'awake'

    df['Label'] = df.apply(assign_label, axis=1)
    return df

@data_exporter
def export_feature_csv(df: pd.DataFrame, *args, **kwargs):
    output_folder = "/content/drive/MyDrive/extracted_Training data"
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, "Training_dataa_EAR_MAR.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ Feature CSV saved to: {output_path}")
    return output_path
