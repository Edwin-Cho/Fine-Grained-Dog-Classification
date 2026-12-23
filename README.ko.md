# Dog Breed Classifier V3.5 - 모듈화 버전

![Overall Val Accuracy](https://img.shields.io/badge/Overall_Val_Accuracy-72.63%25-brightgreen)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20301203-blue)](https://doi.org/10.5281/zenodo.20301203)

ResNet50 기반 견종 분류 시스템으로, 자원 효율적인 BN + Head fine-tuning 기법과 실험 결과를 정리한 저장소입니다.

## 프로젝트 배경

이 저장소는 가천대학교 졸업 캡스톤 프로젝트(2025.03–06)인
[ComeBackHome](https://github.com/zivro-team/ComeBackHome-backend-ai)
(유기견 매칭 플랫폼)에서 **AI 모델 최적화 파트만 별도 분리**한 것입니다.

전체 시스템에는 FastAPI 기반 실시간 견종 매칭, ResNet50 2048차원 특성 추출을 이용한
유사도 검색, 웹 클라이언트가 포함되어 있습니다.
**이 레포는 BN + Head fine-tuning 연구에 집중**하며,
학습 파라미터를 95.3% 줄이면서 일반 GPU(4GB VRAM)에서도 학습이 가능함을 검증합니다.

## 발표 영상

- **다중 앙상블 및 메타데이터 분석을 통한 실종견 자동 매칭 시스템 연구**: [YouTube](https://youtu.be/SiTr1ALdPEc)

## 주요 실험 결과

### BN + Head Fine-tuning 결과 (실측)

**지표 정의 및 근거 자료 (BN + Head)**:
- **[전체 검증 정확도 (122 classes)]**: `72.63%` (근거: `AI_Benchmark/ablation_results/bn_only/results.npy`)
- **[Top-25 macro accuracy]**: `78.76%` (근거: `AI_Benchmark/ablation_results/bn_only/top25_metrics.json`)
- **[Top-25 + OTHER 혼동 행렬]**:
  - `AI_Benchmark/ablation_results/bn_only/confusion_matrix_top25.npy`
  - `AI_Benchmark/ablation_results/bn_only/confusion_matrix_top25.png`
  - `AI_Benchmark/ablation_results/bn_only/normalized_confusion_matrix_top25.png`
- **[원시 예측 결과]**:
  - `AI_Benchmark/ablation_results/bn_only/y_true.npy`
  - `AI_Benchmark/ablation_results/bn_only/y_pred.npy`

| Metric | BN + Head (제안) | Full Fine-tuning | 개선 |
|--------|----------------|------------------|------|
| **Trainable Parameters** | **1.2M (4.7%)** | 24.7M (99.8%) | **-95.3%** |
| **Best Val Accuracy** | **73.50%** | 73.40% | **+0.10%p** |
| **Top-25 Macro Accuracy** | **78.76%** | — | — |
| **Train-Val Gap** | **+0.6%** | +23.7% | **-23.1%p** |
| **Efficiency Score** | **62.9** | 3.0 | **+21배** |
| **GPU Memory (추정)** | **~3GB** | ~8GB | **-62%** |
| **Training Time (실측)** | **2.7h** | 4.0h | **-33%** |

**요약**:
- Full FT 대비 학습 파라미터 95.3% 감소, 검증 정확도는 비슷한 수준 (73.50% vs 73.40%. +0.10%p 차이는 단일 실행 결과로, 실행 간 편차 범위 안에 있음)
- Train-Val gap +0.6% (Full FT: +23.7%)
- 학습 이력은 JSON으로 저장

> [!WARNING]
> 위 결과는 validation set 기준으로 선택한 단일 실행 결과이며(별도 test set 없음), 학습 스크립트에 입력 전처리 버그가 있습니다.
> "Efficiency Score"(정확도 / 백만 파라미터)와 "Top-25 macro accuracy"(빈도 상위 25개 클래스만 집계)는 임의로 정의한 지표이므로 대표 결과로 보면 안 됩니다.
> [알려진 문제](#알려진-문제) 참조.

**실험 결과 상세**: [Ablation Study 스크립트](scripts/README.ko.md) 및 [AI 벤치마크 결과](AI_Benchmark/README.ko.md) 참조

### 실험 결과 비교

![Accuracy & Parameters](docs/figures/bn_vs_full_acc_params.png)

![Overfitting & Efficiency](docs/figures/bn_vs_full_gap_eff.png)

*그림: BN + Head vs Full Fine-tuning 4가지 핵심 지표 비교 (35에포크 결과)*

---

## 주요 기능

### 핵심 기능
- **ResNet50 기반 전이학습**: ImageNet 사전학습 모델을 견종 분류에 맞게 파인튜닝
- **BN + Head 파인튜닝**: Convolutional 가중치는 모두 동결하고, backbone의 BatchNormalization 레이어(~53K params)와 분류 헤드(~1.1M params)를 학습
  - 학습 파라미터 95.3% 감소 (24.7M → 1.2M)
  - GPU 메모리 약 62% 절감 (실측 아닌 추정치: ~8GB → ~3GB)
  - 학습 시간 33% 단축 (4.0h → 2.7h)
  - Train-Val gap +0.6%로 과적합 억제
- **신뢰도 분석**: 예측 신뢰도 수준 평가 및 안내 제공
- **배치 처리**: 다중 이미지 예측 지원

### 고급 분석
- **GradCAM 시각화**: 그래디언트 가중 클래스 활성화 매핑을 통한 모델 해석
- **혼동 행렬**: 상위 25개 및 클래스별 성능 평가
- **오분류 샘플 분석**: 예측 오류 상세 분석
- **모델 복잡도 분석**: 레이어별 파라미터 및 연산량 분석

### 시스템 기능
- **모듈화 구조**: `config/`, `core/`, `analysis/`, `utils/`, `cli/`로 기능 분리
- **로깅**: 파일 및 콘솔 로그 출력 지원
- **예외 처리**: 파일 경로 및 이미지 형식 사전 검증
- **타입 힌트**: 주요 모듈 전반에 타입 어노테이션 적용

## 모델 아키텍처

### BN + Head Fine-tuning 전략

![BN + Head Architecture](docs/figures/architecture.png)

**핵심 아이디어**: Convolutional 레이어는 동결하고, backbone의 BatchNormalization 레이어와 새 분류 헤드를 함께 학습합니다.

- **동결 레이어**: Conv 레이어 (23.5M params) - ImageNet 표현 유지
- **학습 (backbone)**: BN gamma/beta (~53K params)
- **학습 (헤드, ~1.1M params)**: GAP → BN → Dropout → Dense(512) → BN → Dropout → Dense(122)

> [!NOTE]
> 학습 파라미터 1.2M 중 약 95%는 BN이 아니라 헤드에 있습니다. Head-only baseline의 학습 파라미터가 약 1.12M이므로, BN + Head는 여기에 약 4.5%만 더한 구성입니다.

**특징**:
- 학습 파라미터 95.3% 감소
- 동결된 backbone이 암묵적 정규화(implicit regularizer) 역할 수행
- 일반 노트북 GPU(4GB VRAM) 환경에서도 학습 가능

---

## 프로젝트 구조

```
Fine-Grained-Dog-Classification/
├── scripts/                      # Ablation Study 스크립트 *
│   ├── README.md / README.ko.md  # 스크립트 가이드
│   ├── train_simple.py           # BN + Head 학습
│   ├── train_full_finetuning.py  # Full FT 학습 (35ep)
│   ├── train_head_only.py        # Head-Only ablation 베이스라인
│   └── compare_bn_vs_full.py     # 결과 비교
│
├── ablation_results/             # 실험 결과 *
│   ├── bn_vs_full_comparison.png
│   ├── train_val_comparison.png
│   ├── bn_only/                  # BN + Head 결과 (73.50%, 35ep)
│   ├── head_only/                # Head-Only ablation (7.06%, 35ep; 전처리 버그로 인한 비정상 결과, 재실험 예정)
│   ├── full_finetuning/          # Full FT 원본 결과
│   └── full_finetuning_35ep/     # Full FT 35ep 결과 (73.40%)
│
├── AI_Benchmark/                 # 성능 지표 & 시각화 *
│   ├── README.md / README.ko.md  # 벤치마크 가이드
│   ├── metrics/                  # F1, 혼동 행렬
│   └── model_visualizations/     # 아키텍처 다이어그램
│
├── Dataset_Stanford/             # 데이터셋
│   └── Stanford_Images/          # 122 견종 (20,753 images)
│
├── config/                       # 설정 관리
│   ├── settings.py               # 설정 클래스
│   └── logging_config.py         # 로깅 설정
│
├── core/                         # 핵심 기능
│   ├── model.py                  # 모델 로딩
│   ├── prediction.py             # 예측 로직
│   └── data_processing.py        # 전처리
│
├── analysis/                     # 평가 및 시각화
│   ├── evaluation.py             # 모델 평가
│   └── visualization.py          # 시각화
│
├── utils/                        # 유틸리티
│   ├── system_utils.py           # GPU 설정
│   └── file_utils.py             # 파일 검증
│
├── cli/                          # CLI 인터페이스
│   └── interface.py              # CLI 구현
│
├── main.py                       # CLI 진입점
├── docs/                         # 문서
│   ├── README.md / README.ko.md  # 문서 색인
│   ├── ABLATION_STUDY_GUIDE.md   # Ablation 가이드
│   ├── CNN_Optimization_Paper_Structure.md # 논문 구조
│   ├── DATASET_SETUP.md          # 데이터셋 설정 가이드
│   ├── Dataset.md                # 데이터셋 설명
│   ├── Model_Layer.md            # 모델 아키텍처
│   └── GITHUB_PUSH_CHECKLIST.md  # 푸시 체크리스트
├── requirements.txt              # 의존성
├── README.md                     # 영문 README
└── README.ko.md                  # 한글 README (이 파일)
```

`*` = Ablation Study 핵심 폴더

## 설치

### 전제 조건
- Python 3.8 이상
- pip 패키지 관리자
- **Stanford Dogs 데이터셋** (~750MB)

### 단계 1: 저장소 복제
```bash
git clone https://github.com/Edwin-Cho/Fine-Grained-Dog-Classification.git
cd Fine-Grained-Dog-Classification
```

### 단계 2: 의존성 설치
```bash
pip install -r requirements.txt
```

### 단계 3: 데이터셋 설정
**참고**: 데이터셋은 용량 문제로 저장소에 포함되지 않습니다.

**빠른 설정**:
```bash
# Stanford Dogs 데이터셋 다운로드
wget http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar
tar -xvf images.tar
mv Images Dataset_Stanford/Stanford_Images
```

**또는 커스텀 경로 설정**:
```bash
export DATASET_PATH="/경로/to/your/dataset"
```

**상세 가이드**: [DATASET_SETUP.md](docs/DATASET_SETUP.md) 참조

### 선택사항: GPU 지원
GPU 가속을 위해 GPU 지원 TensorFlow를 설치하세요:
```bash
pip install tensorflow-gpu>=2.8.0
```

## 사용법

### 명령줄 인터페이스

#### 대화형 모드 (권장)
```bash
python main.py
```
시스템이 이미지 경로를 입력하라고 안내합니다.

#### 직접 이미지 예측
```bash
python main.py /path/to/your/dog_image.jpg
```

#### 훈련 모드
```bash
python main.py --train
```

#### 고급 옵션
```bash
python main.py --help                    # 모든 옵션 표시
python main.py --verbose image.jpg       # 상세 로깅
python main.py --log-level DEBUG         # 로그 레벨 설정
```

### Python API 사용법

```python
from dog_breed_classifier_v3_5 import predict_breed, Config

# 간단한 예측
success = predict_breed("/path/to/image.jpg")

# 고급 사용법
from dog_breed_classifier_v3_5.core import load_model_and_classes, perform_prediction
from dog_breed_classifier_v3_5.analysis import visualize_gradcam

# 모델 로드
model, class_names = load_model_and_classes()

# 예측 수행
results = perform_prediction(model, "/path/to/image.jpg", class_names)

# GradCAM으로 시각화
visualize_gradcam(model, "/path/to/image.jpg", class_idx=0)
```

## 모델 정보

### 아키텍처
- **기본 모델**: ImageNet으로 사전 훈련된 ResNet50
- **커스텀 레이어**: Global Average Pooling + Dropout이 있는 Dense 레이어
- **입력 크기**: 224×224×3 RGB 이미지
- **출력**: 견종에 대한 Softmax 확률

### 파인튜닝 전략

#### BN + Head 파인튜닝 (자원 제약 환경 권장)
```python
from core import create_custom_model_bn_only
model = create_custom_model_bn_only(num_classes=120)
```
- **전략**: backbone BatchNormalization 레이어 + 분류 헤드 학습 (Conv 가중치 전부 동결)
- **학습 파라미터**: ~1.2M (전체의 ~4.7%, 그중 ~1.1M이 헤드)
- **GPU 메모리**: ~3GB (추정)
- **학습 시간**: ~2.7시간
- **사용 사례**: 제한된 GPU 메모리, 빠른 실험, 엣지 배포

#### 표준 파인튜닝 (최대 성능)
```python
from core import create_custom_model
model = create_custom_model(num_classes=120)
```
- **전략**: 상위 레이어(Layer 100+) 학습 가능
- **학습 파라미터**: ~11.5M (전체의 46%)
- **GPU 메모리**: ~5.2GB
- **학습 시간**: ~3.1시간
- **사용 사례**: 고성능 GPU, 최대 정확도

### 훈련 설정
- **옵티마이저**: Adam (학습률: 0.0001)
- **손실 함수**: Categorical Crossentropy
- **데이터 증강**: 회전, 이동, 줌, 수평 뒤집기
- **조기 중단**: 10 에포크 patience
- **학습률 감소**: 0.1 factor, 3 patience

## 설정

### 설정 커스터마이징
`config/settings.py`를 편집하여 커스터마이징:

```python
class Config:
    # 이미지 처리
    IMAGE_SIZE = (224, 224)
    
    # 신뢰도 임계값
    HIGH_CONFIDENCE = 0.7
    MEDIUM_CONFIDENCE = 0.4
    
    # 훈련 매개변수
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    
    # 파일 경로
    DATASET_PATH = "/path/to/your/dataset"
    MODEL_SAVE_PATH = "/path/to/models/"
```

### 로깅 설정
`config/logging_config.py`에서 로깅 커스터마이징:
- 로그 레벨: DEBUG, INFO, WARNING, ERROR
- 출력: 콘솔 및 파일 로깅
- 형식: 타임스탬프, 레벨, 함수명, 메시지

## 고급 기능

### 모델 해석성
- **GradCAM**: 중요한 이미지 영역 시각화
- **특성 맵**: 학습된 표현 표시
- **예측 분포**: 확률 분석

### 성능 모니터링
- **혼동 행렬**: 분류 성능
- **클래스별 메트릭**: 정밀도, 재현율, F1-점수
- **오분류 분석**: 오류 패턴 식별

## 문제 해결

### 일반적인 문제

#### GPU 메모리 문제
```python
# 자동 GPU 메모리 증가가 기본적으로 활성화됨
# 문제가 지속되면 config/settings.py에서 배치 크기 줄이기
Config.BATCH_SIZE = 16
```

#### 폰트 문제 (한글 텍스트)
```python
# 시스템이 자동으로 한글 폰트를 감지하고 설정
# 수동 설정은 utils/system_utils.py 편집
```

#### 모델 로딩 오류
```bash
# 모델 파일 존재 확인:
ls /path/to/models/dog_breed_classifier_custom_stanford_v2.h5
ls /path/to/models/class_names.npy

# 누락된 경우 훈련 모드 실행:
python main.py --train
```

### 디버그 모드
```bash
python main.py --log-level DEBUG --verbose image.jpg
```

## 개발

### 코드 품질
- **타입 힌트**: 주요 함수 및 클래스 타입 어노테이션
- **독스트링**: 모듈 및 함수 문서화
- **오류 처리**: 입력 검증 및 예외 처리
- **로깅**: 파일 및 콘솔 로깅

### 테스트
```bash
# 개발 의존성 설치
pip install pytest pytest-cov

# 테스트 실행 (구현 시)
pytest tests/
```

### 코드 포맷팅
```bash
# 포맷팅 도구 설치
pip install black flake8

# 코드 포맷
black dog_breed_classifier_v3_5/

# 스타일 확인
flake8 dog_breed_classifier_v3_5/
```

## V2_3_5에서 마이그레이션

이 모듈화 버전은 원래 단일 파일 V2_3_5와 API 호환성을 유지합니다:

```python
# 기존 방식 (V2_3_5 단일 파일)
from V2_3_5_AI_Practical_Refactor import predict_breed

# 새로운 방식 (V3_5 모듈화)
from dog_breed_classifier_v3_5 import predict_breed
```

## 알려진 문제

내부 검토에서 아래 문제들이 확인되었습니다. 재실험 전까지 위 결과는 이 한계를 감안해서 봐야 합니다.

1. **학습 스크립트의 ResNet50 입력 전처리 오류.** `scripts/train_*.py`와 `core/data_processing.py`는 `rescale=1./255`를 사용하지만, Keras ImageNet ResNet50 가중치는 `tf.keras.applications.resnet50.preprocess_input`(BGR, 평균값 빼기)을 전제로 합니다. 학습 가능한 BN은 batch 통계로 이 불일치를 일부 흡수할 수 있지만, 완전히 동결된 backbone은 그렇지 못합니다.
2. **Head-only 결과(7.06%)는 유효하지 않습니다.** head-only 학습의 실제 한계가 아니라 1번 문제 때문일 가능성이 매우 높으므로, "BN 레이어가 핵심"이라는 근거로 쓰면 안 됩니다. 재실험 예정입니다.
3. **학습/추론 전처리 불일치.** 학습은 `1/255` rescale을 쓰는데, 예측에 쓰이는 `core.data_processing.preprocess_image`는 `preprocess_input`을 적용합니다. 따라서 CLI 예측 시 모델은 학습 때와 다른 입력 분포를 받습니다.
4. **방법 명칭.** 기존 이름은 "BN-Only"였지만 학습 파라미터 ~1.2M 중 약 95%가 분류 헤드에 있어 "BN + Head"로 바꿨습니다. 코드 식별자(`create_custom_model_bn_only`, `bn_only/`)는 호환성을 위해 기존 이름을 유지합니다.
5. **별도 test set 없음, 단일 실행.** checkpoint 저장, early stopping, 보고한 "best val accuracy"가 모두 같은 validation split을 씁니다. 설정별로 한 번씩만 실행했으므로 Full FT 대비 +0.10%p 차이는 통계적으로 의미가 없습니다.
6. **Random seed 미고정.** 이전 README에는 "random seed 42 고정"이라고 적혀 있었지만, 학습 스크립트에는 seed 설정이 없습니다. 실행 결과를 그대로 재현할 수 없습니다.
7. **Full FT baseline 미튜닝.** BN + Head와 같은 Adam lr = 1e-4를 사용했고(더 낮은 lr이나 레이어별 lr 미적용), 과적합 일부는 전략이 아니라 학습 레시피 탓일 수 있습니다.
8. **임의 정의 지표.** "Efficiency Score"(정확도 / 백만 파라미터)와 "Top-25 macro accuracy"(빈도 상위 25개 클래스만 집계)는 표준 지표가 아닙니다. GPU 메모리 수치는 추정치입니다.
9. **사전학습 데이터 중복 가능성.** Stanford Dogs 이미지는 ImageNet에서 가져온 것이라, ImageNet으로 사전학습된 backbone이 평가 이미지 일부를 이미 봤을 수 있습니다.

**수정 계획**: 전처리를 모두 `preprocess_input`으로 통일하고, seed를 고정하고, 별도 test split으로 평가하고, 설정마다 여러 seed로 반복 실행한 뒤 결과를 갱신하고 Zenodo 새 버전을 올립니다.

## 라이선스

이 프로젝트는 AI 성능 지표 연구 이니셔티브의 일부입니다.

## 기여

1. 모듈화 디렉토리 구조를 따르세요
2. 타입 힌트와 독스트링을 추가하세요
3. 오류 처리와 로깅을 포함하세요
4. 테스트와 문서를 업데이트하세요
