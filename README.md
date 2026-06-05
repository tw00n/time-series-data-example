# 시계열 데이터 예측 기법 비교 웹페이지

Next.js App Router 기반으로 만든 시계열 예측 기법 비교 웹페이지입니다. Vercel 배포를 전제로 구성했습니다.

## 포함 기능

- 실제값과 예측값을 한 그래프에 표시
- 예측 기법별 토글
- 지수평활법 가중치 α 슬라이더
- 1차, 2차, 3차 선형회귀
- 단순이동평균 데이터 개수 슬라이더
- 누적이동평균
- 선형가중이동평균 데이터 개수 슬라이더
- MAE, MSE, RMSE 오차지표 표
- 오차가 클수록 진하게 표시되는 히트맵형 오차지표
- 예시 데이터 직접 입력 및 초기화

## 로컬 실행

```bash
npm install
npm run dev
```

브라우저에서 `http://localhost:3000`을 엽니다.

## Vercel 배포

### 방법 1. GitHub 연동

1. 이 프로젝트 폴더를 GitHub 저장소에 업로드합니다.
2. Vercel에서 `Add New Project`를 선택합니다.
3. 해당 GitHub 저장소를 Import합니다.
4. Framework Preset이 `Next.js`로 잡혀 있는지 확인합니다.
5. Deploy를 누릅니다.

### 방법 2. Vercel CLI

```bash
npm install -g vercel
vercel --prod
```

## 주요 파일

```text
app/
  layout.tsx       # 메타데이터와 공통 레이아웃
  page.tsx         # 전체 인터랙션, 예측 계산, 그래프, 오차지표
  globals.css     # 전체 스타일
package.json      # Next.js 실행 및 빌드 스크립트
next.config.js    # Next.js 설정
tsconfig.json     # TypeScript 설정
```

## 계산 기준

- 지수평활법과 이동평균 계열은 현재 시점 이전의 실제값만 사용해 현재 값을 예측합니다.
- 회귀식은 전체 예시 데이터에 대해 최소제곱법으로 계수를 구하고 같은 시점의 적합값을 표시합니다.
- 오차지표는 예측값이 존재하는 시점만 포함해 계산합니다.
