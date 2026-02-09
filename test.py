"""
NVIDIA Streaming Sortformer Diarizer 테스트 스크립트
- 모델: nvidia/diar_streaming_sortformer_4spk-v2
- 최대 4명의 화자를 실시간으로 구분하는 Speaker Diarization 모델
"""

from nemo.collections.asr.models import SortformerEncLabelModel
import os

def test_diarization_with_file(audio_path: str):
    """
    오디오 파일을 사용한 화자 분리 테스트
    
    Args:
        audio_path: WAV 오디오 파일 경로 (16kHz 권장)
    """
    print("모델 로드 중...") 
    
    # HuggingFace에서 모델 로드
    diar_model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
    diar_model.eval()
    
    # 스트리밍 설정 (80ms 프레임 단위)
    # - chunk_len: 처리 청크의 프레임 수
    # - chunk_right_context: 청크 뒤에 붙는 미래 프레임 수 
    # - fifo_len: 청크 앞에 붙는 이전 프레임 수
    # - spkcache_update_period: 화자 캐시 업데이트 주기
    diar_model.sortformer_modules.chunk_len = 340
    diar_model.sortformer_modules.chunk_right_context = 40
    diar_model.sortformer_modules.fifo_len = 40
    diar_model.sortformer_modules.spkcache_update_period = 300
    
    print(f"오디오 파일 처리 중: {audio_path}")
    
    # 화자 분리 실행
    predicted_segments = diar_model.diarize(audio=[audio_path], batch_size=1)
    
    print("\n=== 화자 분리 결과 ===")
    print("시작시간, 종료시간, 화자ID")
    for segment in predicted_segments[0]:
        print(segment)
    
    return predicted_segments


def test_diarization_with_numpy():
    """
    Numpy 배열을 사용한 화자 분리 테스트 (더미 오디오)
    """
    import numpy as np
    
    print("모델 로드 중...")
    diar_model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
    diar_model.eval()
    
    # 스트리밍 설정
    diar_model.sortformer_modules.chunk_len = 340
    diar_model.sortformer_modules.chunk_right_context = 40
    diar_model.sortformer_modules.fifo_len = 40
    diar_model.sortformer_modules.spkcache_update_period = 300
    
    # 10초 길이의 더미 오디오 생성 (16kHz)
    sample_rate = 16000
    duration_sec = 10
    audio_array = np.random.randn(sample_rate * duration_sec).astype(np.float32)
    
    print(f"더미 오디오 처리 중: {duration_sec}초, {sample_rate}Hz")
    
    # numpy 배열 사용 시 sample_rate 명시 필수!
    predicted_segments, predicted_probs = diar_model.diarize(
        audio=[audio_array], 
        batch_size=1, 
        sample_rate=sample_rate,
        include_tensor_outputs=True
    )
    
    print("\n=== 화자 분리 결과 ===")
    for segment in predicted_segments[0]:
        print(segment)
    
    print(f"\n화자 확률 텐서 shape: {predicted_probs[0].shape}")
    
    return predicted_segments, predicted_probs


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # 오디오 파일 경로가 주어진 경우
        audio_file = sys.argv[1]
        if os.path.exists(audio_file):
            test_diarization_with_file(audio_file)
        else:
            print(f"파일을 찾을 수 없습니다: {audio_file}")
    else:
        # 인자가 없으면 numpy 배열로 테스트
        print("사용법: python test.py [오디오파일.wav]")
        print("오디오 파일이 없으면 더미 오디오로 테스트합니다.\n")
        test_diarization_with_numpy()
