# 애플리케이션 루트 디렉토리
import os

# .env 파일 로드
from dotenv import load_dotenv
load_dotenv()

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_ROOT, 'checkpoints')

AUDIO_DATA_HOME = os.getenv("AUDIO_DATA_HOME", os.path.join(APP_ROOT, 'data'))