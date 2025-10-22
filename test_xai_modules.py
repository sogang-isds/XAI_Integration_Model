"""
XAI 모듈 테스트 스크립트

모든 XAI 모듈이 정상적으로 import되고 기본 기능이 동작하는지 확인
"""

import sys
import os

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

print("="*60)
print("XAI 모듈 테스트")
print("="*60 + "\n")

# 1. Import 테스트
print("1️⃣ Import 테스트...")
try:
    from xai import AttentionBasedXAI, PerturbationBasedXAI, GradientBasedXAI, XAIVisualizer
    print("✅ 모든 XAI 모듈 import 성공\n")
except Exception as e:
    print(f"❌ Import 실패: {e}\n")
    sys.exit(1)

# 2. 모델 파일 존재 확인
print("2️⃣ 모델 파일 확인...")
try:
    from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
    print("✅ 모델 클래스 import 성공\n")
except Exception as e:
    print(f"❌ 모델 import 실패: {e}\n")
    sys.exit(1)

# 3. 모델에 새로운 메서드 존재 확인
print("3️⃣ 모델 메서드 확인...")
try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_classes", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--max_paragraph_segments", type=int, default=None)
    parser.add_argument("--max_word_windows", type=int, default=None)
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--is_train", action="store_true")
    parser.add_argument("--is_multi_task", type=bool, default=True)
    parser.add_argument("--model_architecture", type=str, default="multitask_with_word")

    args = parser.parse_args([])

    # 모델 인스턴스 생성 (setup은 호출하지 않음)
    model = MultiTaskAllTasksSpeakerFusionModel(args)

    # forward_with_task_mask 메서드 존재 확인
    assert hasattr(model, 'forward_with_task_mask'), "forward_with_task_mask 메서드가 없습니다"
    print("✅ forward_with_task_mask 메서드 존재 확인\n")

    # forward의 return_explanations 파라미터 확인
    import inspect
    forward_signature = inspect.signature(model.forward)
    assert 'return_explanations' in forward_signature.parameters, "forward에 return_explanations 파라미터가 없습니다"
    print("✅ forward 메서드에 return_explanations 파라미터 존재 확인\n")

except Exception as e:
    print(f"❌ 모델 메서드 확인 실패: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. XAI 클래스 초기화 테스트
print("4️⃣ XAI 클래스 초기화 테스트...")
try:
    attention_xai = AttentionBasedXAI(model)
    print("✅ AttentionBasedXAI 초기화 성공")

    perturbation_xai = PerturbationBasedXAI(model)
    print("✅ PerturbationBasedXAI 초기화 성공")

    gradient_xai = GradientBasedXAI(model)
    print("✅ GradientBasedXAI 초기화 성공")

    visualizer = XAIVisualizer(output_dir='test_xai_output')
    print("✅ XAIVisualizer 초기화 성공\n")

except Exception as e:
    print(f"❌ XAI 클래스 초기화 실패: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 5. 스크립트 파일 존재 확인
print("5️⃣ 분석 스크립트 파일 확인...")
scripts = [
    'xai_global_analysis.py',
    'xai_instance_analysis.py'
]

all_scripts_exist = True
for script in scripts:
    if os.path.exists(script):
        print(f"✅ {script} 존재")
    else:
        print(f"❌ {script} 없음")
        all_scripts_exist = False

if not all_scripts_exist:
    sys.exit(1)

print()

# 6. XAI 모듈 파일 확인
print("6️⃣ XAI 모듈 파일 확인...")
xai_modules = [
    'xai/__init__.py',
    'xai/attention_xai.py',
    'xai/perturbation_xai.py',
    'xai/gradient_xai.py',
    'xai/visualization.py'
]

all_modules_exist = True
for module in xai_modules:
    if os.path.exists(module):
        print(f"✅ {module} 존재")
    else:
        print(f"❌ {module} 없음")
        all_modules_exist = False

if not all_modules_exist:
    sys.exit(1)

print()

# 7. README 파일 확인
print("7️⃣ 문서 파일 확인...")
if os.path.exists('XAI_README.md'):
    print("✅ XAI_README.md 존재\n")
else:
    print("❌ XAI_README.md 없음\n")

# 최종 결과
print("="*60)
print("✅ 모든 XAI 모듈 테스트 통과!")
print("="*60 + "\n")

print("📌 다음 단계:")
print("1. 학습된 모델 체크포인트 준비")
print("2. Global analysis 실행:")
print("   source .venv/bin/activate && python xai_global_analysis.py \\")
print("     --checkpoint_path <your_checkpoint.ckpt> \\")
print("     --run_loto --run_gradient --run_attention")
print()
print("3. Instance-level analysis 실행:")
print("   source .venv/bin/activate && python xai_instance_analysis.py \\")
print("     --checkpoint_path <your_checkpoint.ckpt> \\")
print("     --num_random_samples 5")
print()
