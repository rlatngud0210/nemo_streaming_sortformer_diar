# ============================================================
# NVIDIA Streaming Sortformer - 실시간 스트리밍 화자분리 
# ============================================================
# Google Colab에서 실행!
# GPU 런타임 필수: Runtime > Change runtime type > T4 GPU

# %% [1] NeMo 설치 (첫 실행 필수!)
# !pip install nemo-toolkit[asr] --quiet
# 설치 후 Runtime > Restart runtime

# %% [2] 모델 로드
from nemo.collections.asr.models import SortformerEncLabelModel
import numpy as np
import scipy.io.wavfile as wav
import torch
import os

print("="*60)
print("NVIDIA Streaming Sortformer - 실시간 화자분리")
print("="*60)

# 모델 로드
print("\n[1/4] 모델 로드 중...")
diar_model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
diar_model.eval()

# GPU 사용 가능하면 GPU로 이동
if torch.cuda.is_available():
    diar_model = diar_model.cuda()
    print("✅ GPU 사용 중!")
else:
    print("⚠️ CPU 사용 중 (느릴 수 있음)")

# %% [3] 스트리밍 설정
print("\n[2/4] 스트리밍 설정 중...")

# 스트리밍 파라미터 (80ms 프레임 단위)
# - chunk_len: 처리할 청크 크기 (340 * 80ms = 27.2초 지연)
# - chunk_right_context: 미래 컨텍스트 (40 * 80ms = 3.2초)
# - fifo_len: 과거 컨텍스트 FIFO 큐 크기
# - spkcache_update_period: 화자 캐시 업데이트 주기
# - spkcache_len: 화자 캐시 총 크기

# 낮은 지연(Low Latency) 설정
diar_model.sortformer_modules.chunk_len = 50           # 4초 청크
diar_model.sortformer_modules.chunk_right_context = 10 # 0.8초 미래 컨텍스트
diar_model.sortformer_modules.fifo_len = 40            # 3.2초 FIFO
diar_model.sortformer_modules.spkcache_update_period = 50
diar_model.sortformer_modules.spkcache_len = 1000

print(f"  - 청크 크기: {diar_model.sortformer_modules.chunk_len * 80}ms")
print(f"  - 미래 컨텍스트: {diar_model.sortformer_modules.chunk_right_context * 80}ms")
print(f"  - 입력 버퍼 지연: {(diar_model.sortformer_modules.chunk_len + diar_model.sortformer_modules.chunk_right_context) * 80}ms")
print("✅ 스트리밍 설정 완료!")

# %% [4] 스트리밍 시뮬레이션 함수
def simulate_streaming_diarization(audio_path, chunk_duration_sec=5.0):
    """
    오디오 파일을 청크 단위로 처리하여 스트리밍을 시뮬레이션합니다.
    
    Args:
        audio_path: WAV 파일 경로
        chunk_duration_sec: 청크 크기 (초)
    """
    # 오디오 로드
    sample_rate, audio = wav.read(audio_path)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    
    total_duration = len(audio) / sample_rate
    chunk_samples = int(chunk_duration_sec * sample_rate)
    
    print(f"\n📊 오디오 정보:")
    print(f"  - 샘플레이트: {sample_rate}Hz")
    print(f"  - 총 길이: {total_duration:.2f}초")
    print(f"  - 청크 크기: {chunk_duration_sec}초")
    
    all_segments = []
    
    # 청크 단위로 처리
    for start_idx in range(0, len(audio), chunk_samples):
        end_idx = min(start_idx + chunk_samples, len(audio))
        chunk = audio[start_idx:end_idx]
        
        # 현재 청크의 시간 위치
        chunk_start_time = start_idx / sample_rate
        chunk_end_time = end_idx / sample_rate
        
        print(f"\n⏱️ 처리 중: {chunk_start_time:.1f}s - {chunk_end_time:.1f}s")
        
        # 청크를 임시 파일로 저장 후 처리
        temp_path = "/tmp/chunk_audio.wav"
        chunk_int16 = (chunk * 32767).astype(np.int16)
        wav.write(temp_path, sample_rate, chunk_int16)
        
        # 화자분리 실행
        segments = diar_model.diarize(
            audio=[temp_path],
            batch_size=1,
            verbose=False
        )
        
        # 결과 출력 (시간 오프셋 적용)
        for seg in segments[0]:
            # seg 형식: "[start, end, speaker]" 문자열
            parts = seg.strip("[]").split(",")
            if len(parts) >= 3:
                seg_start = float(parts[0]) + chunk_start_time
                seg_end = float(parts[1]) + chunk_start_time
                speaker = parts[2].strip()
                
                result = f"  🎤 화자 {speaker}: {seg_start:.2f}s - {seg_end:.2f}s"
                print(result)
                all_segments.append((seg_start, seg_end, speaker))
    
    print(f"\n" + "="*60)
    print(f"✅ 스트리밍 시뮬레이션 완료! 총 {len(all_segments)}개 세그먼트 감지")
    
    return all_segments

# %% [5] 테스트용 오디오 생성 (여러 "화자" 시뮬레이션)
print("\n[3/4] 테스트용 오디오 생성 중...")

sample_rate = 16000
duration = 30  # 30초 테스트 오디오

# 여러 주파수로 여러 화자를 시뮬레이션
audio = np.zeros(sample_rate * duration, dtype=np.float32)

# 화자 1: 0-10초 (낮은 톤)
t1 = np.linspace(0, 10, sample_rate * 10)
audio[:sample_rate * 10] = 0.5 * np.sin(2 * np.pi * 200 * t1)

# 화자 2: 10-20초 (높은 톤)
t2 = np.linspace(0, 10, sample_rate * 10)
audio[sample_rate * 10:sample_rate * 20] = 0.5 * np.sin(2 * np.pi * 400 * t2)

# 화자 1 다시: 20-30초 (낮은 톤)
t3 = np.linspace(0, 10, sample_rate * 10)
audio[sample_rate * 20:sample_rate * 30] = 0.5 * np.sin(2 * np.pi * 200 * t3)

# 노이즈 추가
audio += 0.05 * np.random.randn(len(audio))

# 저장
test_audio_path = "/tmp/test_multi_speaker.wav"
wav.write(test_audio_path, sample_rate, (audio * 32767).astype(np.int16))
print(f"✅ 테스트 오디오 생성됨: {test_audio_path}")

# %% [6] 스트리밍 시뮬레이션 실행
print("\n[4/4] 스트리밍 화자분리 실행...")
segments = simulate_streaming_diarization(test_audio_path, chunk_duration_sec=5.0)

# %% [7] 실제 오디오 파일로 테스트 (Google Drive)
"""
# Google Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 실제 오디오 파일 경로 지정
real_audio_path = "/content/drive/MyDrive/your_meeting_audio.wav"

# 스트리밍 화자분리 실행
segments = simulate_streaming_diarization(real_audio_path, chunk_duration_sec=10.0)

# 결과를 DataFrame으로 정리
import pandas as pd
df = pd.DataFrame(segments, columns=['Start', 'End', 'Speaker'])
df['Duration'] = df['End'] - df['Start']
print(df)
"""

# %% [8] Colab에서 직접 마이크 녹음 후 분석
"""
# Colab에서 마이크 녹음 (JavaScript 사용)
from IPython.display import HTML, Audio
from google.colab.output import eval_js
from base64 import b64decode
import io

# 녹음 함수
AUDIO_HTML = '''
<script>
var my_div = document.createElement("DIV");
var my_p = document.createElement("P");
var my_btn = document.createElement("BUTTON");
var t = document.createTextNode("녹음 시작");

my_btn.appendChild(t);
my_div.appendChild(my_btn);
my_div.appendChild(my_p);
document.body.appendChild(my_div);

var base64data = 0;
var reader;
var recorder, gumStream;
var recordButton = my_btn;

var handleSuccess = function(stream) {
  gumStream = stream;
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = function(e) {
    reader = new FileReader();
    reader.readAsDataURL(e.data);
    reader.onloadend = function() {
      base64data = reader.result;
    }
  };
  recordButton.innerText = "녹음 중지";
  recorder.start();
};

recordButton.addEventListener("click", function() {
  if (recorder && recorder.state == "recording") {
    recorder.stop();
    gumStream.getAudioTracks()[0].stop();
    recordButton.innerText = "저장 중...";
  } else {
    navigator.mediaDevices.getUserMedia({audio: true}).then(handleSuccess);
  }
});

function getAudio() {
  return base64data;
}
</script>
'''

def record_audio():
    display(HTML(AUDIO_HTML))
    print("🎤 버튼을 클릭하여 녹음을 시작하세요!")

# record_audio() 실행 후, 아래 코드로 분석
# audio_base64 = eval_js("getAudio()")
# ... 파일로 변환 후 diarize 실행
"""
