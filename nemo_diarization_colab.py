# ============================================================
# NVIDIA Streaming Sortformer Diarizer - Google Colab 테스트
# ============================================================
# 이 코드를 Google Colab에 복사해서 실행하세요!
# GPU 런타임 사용 권장: Runtime > Change runtime type > GPU

# %% [1] NeMo 설치 (Colab에서 실행)
# !pip install nemo-toolkit[asr] --quiet

"""
위의 주석을 해제하고 먼저 실행하세요.
설치 후 런타임을 재시작해야 합니다: Runtime > Restart runtime
"""

# %% [2] 모델 로드 및 테스트
from nemo.collections.asr.models import SortformerEncLabelModel
import numpy as np

print("="*50)
print("NVIDIA Streaming Sortformer Diarizer 테스트")
print("="*50)

# 모델 로드
print("\n[1/3] 모델 로드 중... (첫 실행시 다운로드에 시간이 걸립니다)")
diar_model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
diar_model.eval()
print("✅ 모델 로드 완료!")

# 스트리밍 설정 (80ms 프레임 단위)
print("\n[2/3] 스트리밍 설정 적용 중...")
diar_model.sortformer_modules.chunk_len = 340                # 청크 크기
diar_model.sortformer_modules.chunk_right_context = 40       # 미래 컨텍스트
diar_model.sortformer_modules.fifo_len = 40                  # FIFO 큐 크기
diar_model.sortformer_modules.spkcache_update_period = 300   # 화자 캐시 업데이트 주기
print("✅ 스트리밍 설정 완료!")

# %% [3] 테스트용 더미 오디오로 테스트
print("\n[3/3] 더미 오디오로 테스트 중...")
sample_rate = 16000
duration_sec = 10
dummy_audio = np.random.randn(sample_rate * duration_sec).astype(np.float32)

predicted_segments, predicted_probs = diar_model.diarize(
    audio=[dummy_audio], 
    batch_size=1, 
    sample_rate=sample_rate,
    include_tensor_outputs=True
)

print("\n" + "="*50)
print("화자 분리 결과 (더미 오디오)")
print("="*50)
print("형식: (시작시간, 종료시간, 화자ID)")
for segment in predicted_segments[0]:
    print(f"  {segment}")

print(f"\n화자 확률 텐서 shape: {predicted_probs[0].shape}")
print("\n✅ 테스트 완료!")

# %% [4] 실제 오디오 파일로 테스트 (선택사항)
"""
# Google Drive에서 오디오 파일 가져오기
from google.colab import drive
drive.mount('/content/drive')

# 오디오 파일 경로 설정
audio_path = "/content/drive/MyDrive/your_audio.wav"

# 화자 분리 실행
predicted_segments = diar_model.diarize(audio=[audio_path], batch_size=1)

print("\\n화자 분리 결과:")
for segment in predicted_segments[0]:
    print(segment)
"""

# %% [5] 오디오 녹음 및 분석 (Colab에서 직접 녹음)
"""
# Colab에서 직접 오디오 녹음
from google.colab import output
from base64 import b64decode
from scipy.io import wavfile
import io

RECORD = '''
const sleep = time => new Promise(resolve => setTimeout(resolve, time))
const b2text = blob => new Promise(resolve => {
  const reader = new FileReader()
  reader.onloadend = e => resolve(e.srcElement.result)
  reader.readAsDataURL(blob)
})

var record = time => new Promise(async resolve => {
  stream = await navigator.mediaDevices.getUserMedia({ audio: true })
  recorder = new MediaRecorder(stream)
  chunks = []
  recorder.ondataavailable = e => chunks.push(e.data)
  recorder.start()
  await sleep(time)
  recorder.onstop = async () => {
    blob = new Blob(chunks)
    text = await b2text(blob)
    resolve(text)
  }
  recorder.stop()
})
'''

def record_audio(seconds=5):
    display(output.eval_js('record(%d)' % (seconds * 1000)))
    # ... 추가 처리

# 사용법:
# audio_data = record_audio(5)  # 5초 녹음
# predicted_segments = diar_model.diarize(audio=[audio_data], batch_size=1, sample_rate=16000)
"""
