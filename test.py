import sys

from common import APP_ROOT
sys.path.append('../')
import os
import joblib
import pandas as pd
import numpy as np
from dataset import prepare_data
import torch

from whisper_ddk_model import DDKWhisperModel



MODEL_DIR = os.path.join(APP_ROOT, 'checkpoints')


if __name__ == "__main__":
    # scaler = joblib.load(os.path.join(APP_ROOT, "scaler.save"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DDKWhisperModel.load_from_checkpoint(os.path.join(MODEL_DIR, "/path/to/home/jhjang/whisper_ddk_all_task/checkpoints/whisper_epoch=49_macro_acc=0.0000.ckpt")).to(device).eval()

    df = pd.read_csv("/path/to/home/jhjang/whisper_ddk_all_task/data/test_all.csv")
    # df['task'] = df['task'].zfill(3)
    # 3) merged_df에 대해서만 반복문 수행
    results = []
    for idx, row in df.iterrows():
        print(idx)
        id = row['speaker_id']

        # 첫 두 컬럼(id, task_id)를 제외하고 나머지를 선택
        task_2_path = row['002_path']
        task_3_path = row['003_path']
        task_4_path = row['004_path']
        task_5_path = row['005_path']
        # 나머지 값을 PyTorch 텐서로 변환
        audio_input = prepare_data(audio_path)
        audio_input = audio_input.to(device)  # Move to the correct device
        input_features = model.feature_extractor(audio_input.tolist(), return_tensors="pt", sampling_rate=model.sample_rate).input_features
        input_features = input_features.to(audio_input.device) # Move to the correct device

        # Pass through Whisper encoder
        # WhisperModel's encoder forward method expects input_features
        # The output `last_hidden_state` will have shape (batch_size, sequence_length, hidden_size)
        whisper_output = model.whisper_model.encoder(input_features).last_hidden_state
        
        # Post-Whisper layers
        # Transpose for BatchNorm1d (B, D, T)
        whisper_output = model.post_whisper_layer(whisper_output)
        whisper_output = whisper_output.transpose(1,2) # (B, D, T)
        whisper_output = model.post_whisper_batchnorm(whisper_output)
        whisper_output = whisper_output.transpose(1,2) # (B, T, D)
        whisper_output = model.relu(whisper_output)
        whisper_output = model.post_whisper_dropout(whisper_output)
    
        # Mean Pool
        out = torch.mean(whisper_output, dim=1)  # (B, D)
        
        # Final output
        out = model.final_layer(out)
        severity = torch.argmax(out, dim=-1)[0]
        severity = int(severity)

        # 결과 저장
        results.append({'id': id, 'task_id': task_id, 'severity': severity})
        if task_id == 2:
            task_002_results.append({'id': id, 'task_id': task_id, 'severity': severity})
        elif task_id == 3:
            task_003_results.append({'id': id, 'task_id': task_id, 'severity': severity})
        elif task_id == 4:
            task_004_results.append({'id': id, 'task_id': task_id, 'severity': severity})
        elif task_id == 5:
            task_005_results.append({'id': id, 'task_id': task_id, 'severity': severity})

    # 결과를 DataFrame으로 변환
    results_df = pd.DataFrame(results)
    task_002_df = pd.DataFrame(task_002_results)
    task_003_df = pd.DataFrame(task_003_results)
    task_004_df = pd.DataFrame(task_004_results)
    task_005_df = pd.DataFrame(task_005_results)
    # 결과 DataFrame을 CSV 파일로 저장
    results_df.to_csv(os.path.join(APP_ROOT, 'epoch2_logs/test_preds.csv'), index=False)
    
    task_002_df.to_csv(os.path.join(APP_ROOT, 'epoch2_logs/test_002_preds.csv'), index=False)
    task_003_df.to_csv(os.path.join(APP_ROOT, 'epoch2_logs/test_003_preds.csv'), index=False)
    task_004_df.to_csv(os.path.join(APP_ROOT, 'epoch2_logs/test_004_preds.csv'), index=False)
    task_005_df.to_csv(os.path.join(APP_ROOT, 'epoch2_logs/test_005_preds.csv'), index=False)