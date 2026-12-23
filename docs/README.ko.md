# 문서

> [English Version](README.md) | **한국어**

Fine-Grained Dog Classification 프로젝트의 상세 문서를 모아둔 디렉토리입니다.

## 문서 목록

### 연구 & 논문

#### [CNN_Optimization_Paper_Structure.md](CNN_Optimization_Paper_Structure.md)
- **설명**: 실험 결과를 포함한 논문 구성 문서
- **내용**: 초록, 방법론, 결과, 토론
- **용도**: 논문 작성, 연구 발표
- **언어**: 한국어

### 실험 가이드

#### [ABLATION_STUDY_GUIDE.md](ABLATION_STUDY_GUIDE.md)
- **설명**: Ablation study 설정 및 결과 가이드
- **내용**: 실험 설정, 결과, 분석
- **상태**: 완료 (2025.11.08)
- **언어**: 한국어

### 데이터셋 문서

#### [DATASET_SETUP.md](DATASET_SETUP.md)
- **설명**: 데이터셋 설치 단계별 가이드
- **내용**: 다운로드, 설정, 문제 해결
- **언어**: 영어 + 한국어
- **크기**: ~750MB 데이터셋

#### [Dataset.md](Dataset.md)
- **설명**: 데이터셋 상세 설명
- **내용**: 122 견종, 통계, 증강
- **언어**: 한국어

### 모델 아키텍처

#### [Model_Layer.md](Model_Layer.md)
- **설명**: 모델 아키텍처 상세 설명
- **내용**: BN + Head 전략, 레이어 분석, 파라미터
- **언어**: 한국어

### 개발

#### [GITHUB_PUSH_CHECKLIST.md](GITHUB_PUSH_CHECKLIST.md)
- **설명**: 푸시 전 체크리스트 및 명령어
- **내용**: 검증 단계, 푸시 명령어, 문제 해결
- **언어**: 영어

---

## 빠른 링크

### 연구자용
- [논문 구조](CNN_Optimization_Paper_Structure.md) - 논문 구성 및 내용
- [Ablation Study 가이드](ABLATION_STUDY_GUIDE.md) - 실험 재현

### 사용자용
- [데이터셋 설정](DATASET_SETUP.md) - 데이터셋 다운로드 및 경로 설정
- [모델 아키텍처](Model_Layer.md) - 모델 구조 및 파라미터 설명

### 개발자용
- [GitHub 체크리스트](GITHUB_PUSH_CHECKLIST.md) - 코드 푸시 전 확인 사항
- [데이터셋 상세](Dataset.md) - 데이터 명세

---

## 디렉토리 구조

```
docs/
├── README.md (이 파일)                     # 문서 색인
├── CNN_Optimization_Paper_Structure.md    # 연구 논문
├── ABLATION_STUDY_GUIDE.md                # 실험 가이드
├── DATASET_SETUP.md                       # 설치 가이드
├── Dataset.md                             # 데이터셋 설명
├── Model_Layer.md                         # 아키텍처 상세
└── GITHUB_PUSH_CHECKLIST.md               # 개발 체크리스트
```

---

**최종 업데이트**: 2025.11.08  
**관리자**: Edwin R. Cho
