#!/usr/bin/env python3
"""
메인 리포지토리에서 배포 리포지토리로 파일을 동기화하는 스크립트

사용법:
    python sync_to_public.py
"""

import os
import shutil
import re
from pathlib import Path
from datetime import datetime

# 경로 설정
MAIN_REPO = Path("/path/to/XAI_Integration_Model")
PUBLIC_REPO = Path("/path/to/XAI_Dysarthria_Multitask")

# 복사할 파일 매핑 (소스 → 대상)
FILE_MAPPINGS = {
    # 모델 파일들 (여러 모델 지원 - 필요한 것만 주석 해제)
    "training/multi_task_fusion/whisper_multitask_shared_encoder.py": "src/models/multitask_shared_encoder.py",
    # "training/multi_task_fusion/whisper_multitask_speaker_fusion_adaptive.py": "src/models/multitask_adaptive.py",
    # "training/multi_task_fusion/whisper_multitask_speaker_fusion_independent_encoders.py": "src/models/multitask_independent_encoders.py",

    # 공통 소스 코드
    "model_components.py": "src/model_components.py",
    "dataset.py": "src/dataset.py",
    "training_utils.py": "src/training_utils.py",
    "common.py": "src/common.py",
    "get_features.py": "src/get_features.py",

    # 문서
    "docs/model_architecture_multitask_shared_encoder.md": "docs/MODEL_ARCHITECTURE.md",
    "docs/METHODOLOGY.md": "docs/METHODOLOGY.md",
    "docs/TASK_DEFINITION.md": "docs/TASK_DEFINITION.md",

    # 설정
    "pyproject.toml": "pyproject.toml",
}

# Import 경로 변환 규칙
IMPORT_REPLACEMENTS = [
    (r'^from dataset import', 'from src.dataset import'),
    (r'^from model_components import', 'from src.model_components import'),
    (r'^from training_utils import', 'from src.training_utils import'),
    (r'^from common import', 'from src.common import'),
    (r'^from get_features import', 'from src.get_features import'),
    (r'^import dataset$', 'import src.dataset as dataset'),
    (r'^import model_components$', 'import src.model_components as model_components'),
    (r'^import training_utils$', 'import src.training_utils as training_utils'),
    (r'^import common$', 'import src.common as common'),
    (r'^import get_features$', 'import src.get_features as get_features'),
]

# 절대 경로 치환
PATH_REPLACEMENTS = [
    (r'/path/to/XAI_Integration_Model', '.'),
    (r'${AUDIO_DATA_ROOT}/v1\.9\.2', './data/v1.9.2'),
]


def copy_file(src_path: Path, dst_path: Path):
    """파일 복사"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)
    print(f"✓ 복사: {src_path.name} → {dst_path.relative_to(PUBLIC_REPO)}")


def transform_python_file(content: str) -> str:
    """Python 파일의 import 경로 변환"""
    lines = content.split('\n')
    transformed_lines = []

    for line in lines:
        # Import 구문 변환
        for pattern, replacement in IMPORT_REPLACEMENTS:
            if re.match(pattern, line.strip()):
                line = re.sub(pattern, replacement, line)
                break

        # 절대 경로 치환
        for pattern, replacement in PATH_REPLACEMENTS:
            line = re.sub(pattern, replacement, line)

        transformed_lines.append(line)

    return '\n'.join(transformed_lines)


def transform_markdown_file(content: str) -> str:
    """Markdown 파일의 경로 변환"""
    for pattern, replacement in PATH_REPLACEMENTS:
        content = re.sub(pattern, replacement, content)
    return content


def sync_files():
    """파일 동기화 실행"""
    print(f"{'='*60}")
    print(f"배포 리포지토리 동기화 시작")
    print(f"시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # 파일 복사 및 변환
    for src_rel, dst_rel in FILE_MAPPINGS.items():
        src_path = MAIN_REPO / src_rel
        dst_path = PUBLIC_REPO / dst_rel

        if not src_path.exists():
            print(f"⚠ 경고: {src_path} 파일을 찾을 수 없습니다.")
            continue

        # 파일 읽기
        with open(src_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 파일 타입별 변환
        if src_path.suffix == '.py':
            content = transform_python_file(content)
        elif src_path.suffix == '.md':
            content = transform_markdown_file(content)

        # 파일 쓰기
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✓ 변환: {src_rel} → {dst_rel}")

    print(f"\n{'='*60}")
    print(f"동기화 완료!")
    print(f"배포 위치: {PUBLIC_REPO}")
    print(f"{'='*60}\n")

    # 다음 단계 안내
    print("다음 단계:")
    print(f"1. cd {PUBLIC_REPO}")
    print("2. git status  # 변경사항 확인")
    print("3. git add .")
    print('4. git commit -m "sync: Update from main repository"')
    print("5. git push")


if __name__ == "__main__":
    try:
        sync_files()
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
