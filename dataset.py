from get_features import get_features, my_padding
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
import glob

def prepare_data(wav, pad_size = 15):
    """
    First time setup of the dataset
    """

    y, sr = torchaudio.load(wav)  # type:ignore
    
    if sr != 16000:
        y = torchaudio.functional.resample(y, orig_freq=sr, new_freq=16000)
    
    y = y.mean(0)
    
    y = my_padding(y, 16000*pad_size)

    return y

class DDKDataset(Dataset):
    def __init__(self, csv_path) :
        """
        csv_path   : CSV 파일 경로
        label_col  : 라벨(타겟)로 사용할 컬럼명 (str)
        ddk_path   : DDK 음성 파일들 경로
        autumn_path: 가을문단 음성 파일들 경로
        """
        # CSV 로드
        df = pd.read_csv(csv_path)
        self.task_002_paths = df['002_path'].to_list()
        self.task_003_paths = df['003_path'].to_list()
        self.task_004_paths = df['004_path'].to_list()
        self.task_005_paths = df['005_path'].to_list()
        # self.labels = df['severity'].to_list()
        # features, label 분리
        
        self.y = df['severity'].values     # (N,)
        
        # torch 텐서로 변환 (float형, long형 등 선택)
        # 보통 회귀라면 float, 분류라면 int/long
        
        # 분류 예시: 라벨이 int인 경우 long으로 변환
        # 회귀라면 float로 유지
        self.y = torch.tensor(self.y, dtype=torch.long)


    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # idx 번째 샘플
        
        task_002_path = self.task_002_paths[idx]
        task_003_path = self.task_003_paths[idx]
        task_004_path = self.task_004_paths[idx]
        task_005_path = self.task_005_paths[idx]
        label = self.y[idx]
        audio1 = prepare_data(task_002_path)
        audio2 = prepare_data(task_003_path)
        audio3 = prepare_data(task_004_path)
        audio4 = prepare_data(task_005_path)

        return audio1, audio2, audio3, audio4, label
    