# Ablation Study 스크립트

> [English Version](README.md) | **한국어**

이 디렉토리는 BN + Head fine-tuning과 Full Fine-tuning 전략을 비교하는 Ablation Study를 위한 학습 및 비교 스크립트를 포함합니다.

## 파일 구성

### 학습 스크립트

#### `train_simple.py` - BN + Head Fine-tuning (제안 방법)
- **전략**: backbone BatchNormalization 레이어 + 분류 헤드 학습 (Conv 가중치 동결, 1.2M 중 ~1.1M이 헤드)
- **파라미터**: 1.2M (4.7%)
- **학습 시간**: ~2.7시간
- **결과**: 73.50% 검증 정확도 (Best)

```bash
cd scripts
python train_simple.py
```

#### `train_head_only.py` - Head-Only Fine-tuning (Ablation 베이스라인)
- **전략**: 분류 head만 학습; backbone 완전 동결
- **파라미터**: 1.1M (4.3%)
- **학습 시간**: ~1.0시간
- **결과**: 7.06% 검증 정확도 (BN 레이어 역할의 핵심 원인)

```bash
cd scripts
python train_head_only.py
```

#### `train_full_finetuning.py` - Full Fine-tuning (비교 기준)
- **전략**: 모든 레이어 학습 가능
- **파라미터**: 24.7M (99.8%)
- **학습 시간**: ~4.0시간
- **결과**: 73.40% 검증 정확도 (best @ epoch 14, early stop @ epoch 24)

```bash
cd scripts
python train_full_finetuning.py
```

### 분석 스크립트

#### `compare_bn_vs_full.py` - 결과 비교
논문용 비교 그래프 생성:
- 4-패널 비교 (정확도, 파라미터, 과적합, 효율성)
- 학습-검증 격차 분석
- 요약 통계 테이블

```bash
cd scripts
python compare_bn_vs_full.py
```

## 출력 결과

모든 스크립트는 결과를 `../ablation_results/`에 저장합니다:

```
ablation_results/
├── bn_vs_full_comparison.png       # 메인 비교 그래프
├── train_val_comparison.png        # 과적합 분석
├── bn_only/                        # BN + Head (73.50%, 35ep)
│   ├── bn_only_best.h5
│   ├── training_history.json
│   └── training_history.png
├── head_only/                      # Head-Only (7.06%, 35ep; 전처리 버그로 인한 비정상 결과, 재실험 예정)
│   ├── head_only_best.h5
│   ├── training_history.json
│   └── training_history.png
├── full_finetuning/                # Full FT 원본
│   ├── best_model.h5
│   └── training_history.png
└── full_finetuning_35ep/           # Full FT 35ep (73.40%, early stop ep24)
    ├── best_model.h5
    ├── training_history.json
    └── training_history.png
```

## 결과 요약

![Accuracy & Parameters](../docs/figures/bn_vs_full_acc_params.png)

![Overfitting & Efficiency](../docs/figures/bn_vs_full_gap_eff.png)

![Training Curves](../docs/figures/training_curves.png)

## 핵심 발견

| 지표 | BN + Head | Full FT | 개선 |
|------|---------|---------|------|
| **학습 파라미터** | 1.2M | 24.7M | **-95.3%** |
| **검증 정확도** | **73.50%** | 73.40% | **+0.10%p** |
| **학습-검증 격차** | +0.6% | +23.7% | **-23.1%p** |
| **효율성 점수** | 62.9 | 3.0 | **+21배** |

### 주요 관찰

1. **파라미터 최적화**
   - 95.3% 파라미터 감소하면서 Full FT 대비 검증 정확도 +0.10%p
   - Head-Only (~1.1M params)는 7.06%에 그쳤습니다. 이는 `rescale=1./255` 전처리 버그(ResNet50은 `preprocess_input` 필요) 때문일 가능성이 매우 높아 BN 레이어의 역할을 보여주는 근거가 아닙니다. 재실험 예정입니다.
   - 동등 이상의 검증 성능 유지

2. **과적합 방지**
   - BN + Head: Train-Val gap +0.6%
   - Full FT: Train-Val gap +23.7% (ep24에서 early stop)
   - 동결된 backbone이 암묵적 정규화 역할 수행

3. **자원 효율성**
   - 효율성 점수 21배 향상 (62.9 vs 3.0)
   - 일반 노트북(4GB VRAM)에서도 학습 가능
   - 학습 시간 33% 단축

## 참고사항

- 모든 스크립트는 동일한 데이터셋 사용: `../Dataset_Stanford/Stanford_Images`
- 데이터 증강 적용 (회전, 이동, 확대/축소, 뒤집기)
- Early stopping (patience=10)으로 과적합 방지
- 학습 후 결과 자동 저장

## 빠른 시작

전체 Ablation Study 실행:

```bash
cd scripts

# 1. BN + Head 학습 (2.7시간)
python train_simple.py

# 2. Full FT 학습 (4.0시간)
python train_full_finetuning.py

# 3. 비교 그래프 생성
python compare_bn_vs_full.py
```

**총 소요 시간**: Apple M4 Pro GPU 기준 약 7시간

## 시스템 요구사항

### BN + Head Fine-tuning
- **GPU 메모리**: ~3GB
- **시스템 RAM**: 8GB 권장
- **저장 공간**: ~500MB
- **지원 하드웨어**: 
  - NVIDIA GPU (CUDA)
  - Apple Silicon (M1/M2/M3/M4)
  - CPU (느림, 비권장)

### Full Fine-tuning
- **GPU 메모리**: ~8GB
- **시스템 RAM**: 16GB 권장
- **저장 공간**: ~1GB
- **지원 하드웨어**: 
  - NVIDIA GPU (8GB+)
  - Apple Silicon (16GB+ unified memory)

## 추가 문서

- [Ablation Study 가이드](../docs/ABLATION_STUDY_GUIDE.md)
- [모델 아키텍처](../docs/Model_Layer.md)
- [데이터셋 설명](../docs/Dataset.md)
- [논문 구조](../docs/CNN_Optimization_Paper_Structure.md)
- [문서 색인](../docs/README.ko.md)

## 실험 실행 기록

2025년 11월 8일 실행 결과:

- **BN + Head**: 73.50% validation accuracy (1.2M params, 35 epochs)
- **Head-Only**: 7.06% validation accuracy (1.1M params, 35 epochs) — 전처리 버그로 인한 비정상 결과, 재실험 예정
- **Full FT**: 73.40% validation accuracy (24.7M params, best @ ep14, early stop @ ep24)
- **비교 그래프**: PDF 및 PNG 그래프 생성
- **재현성**: 스크립트에 random seed가 고정되어 있지 않습니다(이전 문서의 'seed 42 고정'은 사실과 달랐음). 설정별 단일 실행입니다.

## 문의

질문이나 이슈가 있으시면 GitHub Issues를 통해 문의해주세요.

---

**Author**: HyonHeum Cho  
**Date**: 2026.05.14  
**License**: MIT
