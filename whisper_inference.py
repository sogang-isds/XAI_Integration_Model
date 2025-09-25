#!/usr/bin/env python3
"""
Whisper 음성인식 결과 출력 스크립트

기존 DDKWhisperModel 코드를 참고하여 Whisper 모델을 사용한 음성 인식 결과를 출력합니다.
"""

import torch
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from pathlib import Path
import argparse
import os


class WhisperInference:
    def __init__(self, model_name="openai/whisper-small", device="cuda" if torch.cuda.is_available() else "cpu"):
        """
        Whisper 음성인식 추론 클래스

        Args:
            model_name (str): 사용할 Whisper 모델명 (기본: openai/whisper-small)
            device (str): 사용할 디바이스 (cuda 또는 cpu)
        """
        self.device = device
        self.model_name = model_name

        print(f"Loading Whisper model: {model_name}")
        print(f"Using device: {device}")

        # Whisper 모델과 프로세서 로드
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
        self.processor = WhisperProcessor.from_pretrained(model_name)

        print("Model loaded successfully!")

    def load_audio(self, audio_path, target_sr=16000):
        """
        오디오 파일을 로드하고 전처리

        Args:
            audio_path (str): 오디오 파일 경로
            target_sr (int): 목표 샘플링 레이트 (기본: 16000)

        Returns:
            torch.Tensor: 전처리된 오디오 텐서
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # torchaudio로 오디오 로드
        waveform, sample_rate = torchaudio.load(audio_path)

        # 모노로 변환 (채널이 여러 개인 경우)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 리샘플링 (필요한 경우)
        if sample_rate != target_sr:
            resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
            waveform = resampler(waveform)

        # numpy 배열로 변환하고 1차원으로 변환
        audio_array = waveform.squeeze().numpy()

        return audio_array

    def transcribe(self, audio_path, language="korean", return_timestamps=False):
        """
        오디오 파일을 음성인식하여 텍스트로 변환

        Args:
            audio_path (str): 오디오 파일 경로
            language (str): 언어 설정 (기본: "korean")
            return_timestamps (bool): 타임스탬프 반환 여부

        Returns:
            dict: 인식 결과 (text, segments 등)
        """
        # 오디오 로드
        audio_array = self.load_audio(audio_path)

        # Whisper 전처리
        inputs = self.processor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt"
        )

        # GPU로 이동
        input_features = inputs.input_features.to(self.device)

        # 언어 토큰 설정
        if language == "korean":
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="ko", task="transcribe")
        else:
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=language, task="transcribe")

        # 추론 실행
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_length=448,
                num_beams=5,
                return_dict_in_generate=return_timestamps,
                output_scores=return_timestamps
            )

        # 결과 디코딩
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)

        result = {
            "text": transcription[0],
            "language": language,
            "audio_path": audio_path
        }

        return result

    def transcribe_batch(self, audio_paths, language="korean"):
        """
        여러 오디오 파일을 배치로 처리

        Args:
            audio_paths (list): 오디오 파일 경로 리스트
            language (str): 언어 설정

        Returns:
            list: 각 오디오의 인식 결과 리스트
        """
        results = []

        for i, audio_path in enumerate(audio_paths):
            print(f"Processing {i+1}/{len(audio_paths)}: {os.path.basename(audio_path)}")
            try:
                result = self.transcribe(audio_path, language)
                results.append(result)
                print(f"✓ Transcription: {result['text']}")
            except Exception as e:
                print(f"✗ Error processing {audio_path}: {str(e)}")
                results.append({
                    "text": "",
                    "language": language,
                    "audio_path": audio_path,
                    "error": str(e)
                })
            print("-" * 50)

        return results


def main():
    parser = argparse.ArgumentParser(description="Whisper 음성인식 결과 출력")
    parser.add_argument("--audio_path", type=str, required=True,
                        help="인식할 오디오 파일 경로 또는 디렉토리")
    parser.add_argument("--model", type=str, default="openai/whisper-small",
                        help="사용할 Whisper 모델 (기본: openai/whisper-small)")
    parser.add_argument("--language", type=str, default="korean",
                        help="언어 설정 (기본: korean)")
    parser.add_argument("--output", type=str, default=None,
                        help="결과 저장할 파일 경로 (옵션)")
    parser.add_argument("--device", type=str, default="auto",
                        help="사용할 디바이스 (auto, cpu, cuda)")

    args = parser.parse_args()

    # 디바이스 설정
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    # Whisper 추론 객체 생성
    whisper = WhisperInference(model_name=args.model, device=device)

    # 오디오 파일/디렉토리 처리
    audio_path = Path(args.audio_path)

    if audio_path.is_file():
        # 단일 파일 처리
        print(f"Processing single file: {audio_path}")
        result = whisper.transcribe(str(audio_path), args.language)

        print("\n" + "="*60)
        print("TRANSCRIPTION RESULT")
        print("="*60)
        print(f"Audio: {result['audio_path']}")
        print(f"Language: {result['language']}")
        print(f"Text: {result['text']}")
        print("="*60)

        results = [result]

    elif audio_path.is_dir():
        # 디렉토리 내 모든 오디오 파일 처리
        audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.wma'}
        audio_files = [
            str(f) for f in audio_path.rglob('*')
            if f.suffix.lower() in audio_extensions
        ]

        if not audio_files:
            print(f"No audio files found in directory: {audio_path}")
            return

        print(f"Found {len(audio_files)} audio files in directory: {audio_path}")
        results = whisper.transcribe_batch(audio_files, args.language)

        # 결과 요약 출력
        print("\n" + "="*60)
        print("BATCH TRANSCRIPTION RESULTS")
        print("="*60)
        for i, result in enumerate(results, 1):
            if "error" in result:
                print(f"{i}. {os.path.basename(result['audio_path'])}: ERROR - {result['error']}")
            else:
                print(f"{i}. {os.path.basename(result['audio_path'])}: {result['text']}")
        print("="*60)

    else:
        print(f"Invalid path: {audio_path}")
        return

    # 결과를 파일로 저장 (옵션)
    if args.output:
        import json
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()