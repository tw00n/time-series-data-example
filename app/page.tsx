"use client";

import type { CSSProperties } from "react";
import { useMemo, useState } from "react";

const DEFAULT_VALUES = [
  52, 55, 53, 59, 63, 61, 66, 70, 69, 73,
  76, 74, 80, 83, 81, 86, 91, 89, 94, 98
];

const COLORS = {
  actual: "#111827",
  exp: "#2563eb",
  reg1: "#16a34a",
  reg2: "#9333ea",
  reg3: "#ea580c",
  sma: "#0891b2",
  cma: "#64748b",
  lwma: "#db2777"
} as const;

const LABELS = {
  actual: "실제값",
  exp: "지수평활법",
  reg1: "1차 선형회귀",
  reg2: "2차 선형회귀",
  reg3: "3차 선형회귀",
  sma: "단순이동평균",
  cma: "누적이동평균",
  lwma: "선형가중이동평균"
} as const;

type SeriesKey = keyof typeof COLORS;
type MetricKey = "mae" | "mse" | "rmse";

type ForecastSeries = {
  key: SeriesKey;
  label: string;
  color: string;
  values: Array<number | null>;
  enabled: boolean;
  width: number;
};

type Metrics = {
  count: number;
  mae: number | null;
  mse: number | null;
  rmse: number | null;
};

type Controls = {
  exp: boolean;
  reg1: boolean;
  reg2: boolean;
  reg3: boolean;
  sma: boolean;
  cma: boolean;
  lwma: boolean;
};

type MetricRange = {
  min: number;
  max: number;
};

function parseValues(text: string) {
  const tokens = text
    .split(/[\s,]+/)
    .map((token) => token.trim())
    .filter(Boolean);

  const parsed = tokens.map(Number);

  if (parsed.length < 5) {
    throw new Error("최소 5개 이상의 숫자 데이터가 필요합니다.");
  }

  if (parsed.some((value) => !Number.isFinite(value))) {
    throw new Error("숫자가 아닌 값이 포함되어 있습니다.");
  }

  return parsed;
}

function formatData(values: number[]) {
  return values.join(", ");
}

function exponentialSmoothingForecast(values: number[], alpha: number) {
  const forecasts: Array<number | null> = Array(values.length).fill(null);
  let previousForecast = values[0];

  for (let t = 1; t < values.length; t += 1) {
    forecasts[t] = alpha * values[t - 1] + (1 - alpha) * previousForecast;
    previousForecast = forecasts[t] ?? previousForecast;
  }

  return forecasts;
}

function simpleMovingAverageForecast(values: number[], windowSize: number) {
  const forecasts: Array<number | null> = Array(values.length).fill(null);

  for (let t = windowSize; t < values.length; t += 1) {
    let sum = 0;

    for (let i = t - windowSize; i < t; i += 1) {
      sum += values[i];
    }

    forecasts[t] = sum / windowSize;
  }

  return forecasts;
}

function cumulativeMovingAverageForecast(values: number[]) {
  const forecasts: Array<number | null> = Array(values.length).fill(null);
  let sum = values[0];

  for (let t = 1; t < values.length; t += 1) {
    forecasts[t] = sum / t;
    sum += values[t];
  }

  return forecasts;
}

function linearWeightedMovingAverageForecast(values: number[], windowSize: number) {
  const forecasts: Array<number | null> = Array(values.length).fill(null);
  const denominator = (windowSize * (windowSize + 1)) / 2;

  for (let t = windowSize; t < values.length; t += 1) {
    let weightedSum = 0;

    for (let i = 0; i < windowSize; i += 1) {
      const value = values[t - windowSize + i];
      const weight = i + 1;
      weightedSum += value * weight;
    }

    forecasts[t] = weightedSum / denominator;
  }

  return forecasts;
}

function polynomialRegression(values: number[], degree: number) {
  const size = degree + 1;
  const matrix = Array.from({ length: size }, () => Array(size).fill(0));
  const vector = Array(size).fill(0);

  for (let i = 0; i < values.length; i += 1) {
    const x = i + 1;
    const y = values[i];

    for (let row = 0; row < size; row += 1) {
      vector[row] += y * Math.pow(x, row);

      for (let col = 0; col < size; col += 1) {
        matrix[row][col] += Math.pow(x, row + col);
      }
    }
  }

  const coefficients = solveLinearSystem(matrix, vector);

  return values.map((_, i) => {
    const x = i + 1;
    let prediction = 0;

    for (let power = 0; power < coefficients.length; power += 1) {
      prediction += coefficients[power] * Math.pow(x, power);
    }

    return prediction;
  });
}

function solveLinearSystem(matrix: number[][], vector: number[]) {
  const n = vector.length;
  const augmented = matrix.map((row, i) => [...row, vector[i]]);

  for (let pivot = 0; pivot < n; pivot += 1) {
    let maxRow = pivot;

    for (let row = pivot + 1; row < n; row += 1) {
      if (Math.abs(augmented[row][pivot]) > Math.abs(augmented[maxRow][pivot])) {
        maxRow = row;
      }
    }

    [augmented[pivot], augmented[maxRow]] = [augmented[maxRow], augmented[pivot]];

    const pivotValue = augmented[pivot][pivot];

    if (Math.abs(pivotValue) < 1e-12) {
      throw new Error("회귀 계수를 계산할 수 없습니다. 데이터 개수를 늘리거나 값을 수정해 주세요.");
    }

    for (let col = pivot; col <= n; col += 1) {
      augmented[pivot][col] /= pivotValue;
    }

    for (let row = 0; row < n; row += 1) {
      if (row === pivot) {
        continue;
      }

      const factor = augmented[row][pivot];

      for (let col = pivot; col <= n; col += 1) {
        augmented[row][col] -= factor * augmented[pivot][col];
      }
    }
  }

  return augmented.map((row) => row[n]);
}

function calculateMetrics(actual: number[], predicted: Array<number | null>): Metrics {
  let count = 0;
  let absoluteSum = 0;
  let squaredSum = 0;

  for (let i = 0; i < actual.length; i += 1) {
    const prediction = predicted[i];

    if (!Number.isFinite(prediction)) {
      continue;
    }

    const error = actual[i] - Number(prediction);
    absoluteSum += Math.abs(error);
    squaredSum += error * error;
    count += 1;
  }

  if (count === 0) {
    return { count: 0, mae: null, mse: null, rmse: null };
  }

  const mae = absoluteSum / count;
  const mse = squaredSum / count;
  const rmse = Math.sqrt(mse);

  return { count, mae, mse, rmse };
}

function scaleLinear(domainMin: number, domainMax: number, rangeMin: number, rangeMax: number) {
  if (Math.abs(domainMax - domainMin) < 1e-12) {
    return () => (rangeMin + rangeMax) / 2;
  }

  return (value: number) => {
    const ratio = (value - domainMin) / (domainMax - domainMin);
    return rangeMin + ratio * (rangeMax - rangeMin);
  };
}

function buildPath(
  seriesValues: Array<number | null>,
  xScale: (value: number) => number,
  yScale: (value: number) => number
) {
  let path = "";
  let drawing = false;

  for (let i = 0; i < seriesValues.length; i += 1) {
    const y = seriesValues[i];

    if (!Number.isFinite(y)) {
      drawing = false;
      continue;
    }

    const x = xScale(i);
    const scaledY = yScale(Number(y));

    if (!drawing) {
      path += `M ${x.toFixed(2)} ${scaledY.toFixed(2)} `;
      drawing = true;
    } else {
      path += `L ${x.toFixed(2)} ${scaledY.toFixed(2)} `;
    }
  }

  return path.trim();
}

function formatMetric(value: number | null) {
  if (!Number.isFinite(value)) {
    return "-";
  }

  return Number(value).toFixed(3);
}

function getMetricRange(
  rows: Array<ForecastSeries & { metrics: Metrics }>,
  metricKey: MetricKey
): MetricRange {
  const metricValues = rows
    .map((row) => row.metrics[metricKey])
    .filter((value): value is number => Number.isFinite(value));

  return {
    min: Math.min(...metricValues),
    max: Math.max(...metricValues)
  };
}

function getHeatmapCellStyle(value: number | null, range: MetricRange): CSSProperties {
  if (!Number.isFinite(value) || !Number.isFinite(range.min) || !Number.isFinite(range.max)) {
    return {};
  }

  const normalized =
    Math.abs(range.max - range.min) < 1e-12
      ? 0.45
      : (Number(value) - range.min) / (range.max - range.min);

  const intensity = 0.1 + normalized * 0.82;
  const red = Math.round(255 - normalized * 90);
  const green = Math.round(245 - normalized * 210);
  const blue = Math.round(235 - normalized * 210);
  const textColor = normalized >= 0.62 ? "#ffffff" : "#111827";
  const fontWeight = normalized >= 0.45 ? 800 : 700;
  const textShadow = normalized >= 0.62 ? "0 1px 1px rgba(0, 0, 0, 0.35)" : "none";

  return {
    background: `rgba(${red}, ${green}, ${blue}, ${intensity})`,
    color: textColor,
    fontWeight,
    textShadow,
    borderLeft: "1px solid rgba(255, 255, 255, 0.55)",
    borderRight: "1px solid rgba(255, 255, 255, 0.55)"
  };
}

function makeSeries(
  values: number[],
  controls: Controls,
  alpha: number,
  smaWindow: number,
  lwmaWindow: number
): ForecastSeries[] {
  return [
    {
      key: "actual",
      label: LABELS.actual,
      color: COLORS.actual,
      values: [...values],
      enabled: true,
      width: 3
    },
    {
      key: "exp",
      label: `${LABELS.exp} (α=${alpha.toFixed(2)})`,
      color: COLORS.exp,
      values: exponentialSmoothingForecast(values, alpha),
      enabled: controls.exp,
      width: 2.5
    },
    {
      key: "reg1",
      label: LABELS.reg1,
      color: COLORS.reg1,
      values: polynomialRegression(values, 1),
      enabled: controls.reg1,
      width: 2.5
    },
    {
      key: "reg2",
      label: LABELS.reg2,
      color: COLORS.reg2,
      values: polynomialRegression(values, 2),
      enabled: controls.reg2,
      width: 2.5
    },
    {
      key: "reg3",
      label: LABELS.reg3,
      color: COLORS.reg3,
      values: polynomialRegression(values, 3),
      enabled: controls.reg3,
      width: 2.5
    },
    {
      key: "sma",
      label: `${LABELS.sma} (${smaWindow}개)`,
      color: COLORS.sma,
      values: simpleMovingAverageForecast(values, smaWindow),
      enabled: controls.sma,
      width: 2.5
    },
    {
      key: "cma",
      label: LABELS.cma,
      color: COLORS.cma,
      values: cumulativeMovingAverageForecast(values),
      enabled: controls.cma,
      width: 2.5
    },
    {
      key: "lwma",
      label: `${LABELS.lwma} (${lwmaWindow}개)`,
      color: COLORS.lwma,
      values: linearWeightedMovingAverageForecast(values, lwmaWindow),
      enabled: controls.lwma,
      width: 2.5
    }
  ];
}

function ForecastChart({ series, values }: { series: ForecastSeries[]; values: number[] }) {
  const width = 980;
  const height = 520;
  const margin = { top: 34, right: 34, bottom: 58, left: 70 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const enabledSeries = series.filter((item) => item.enabled);

  const allY = enabledSeries
    .flatMap((item) => item.values)
    .filter((value): value is number => Number.isFinite(value));

  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const paddingY = Math.max(2, (maxY - minY) * 0.12);
  const yMin = minY - paddingY;
  const yMax = maxY + paddingY;
  const xScale = scaleLinear(0, values.length - 1, margin.left, margin.left + plotWidth);
  const yScale = scaleLinear(yMin, yMax, margin.top + plotHeight, margin.top);
  const yTickCount = 5;
  const xTickStep = Math.max(1, Math.ceil(values.length / 10));

  return (
    <>
      <div className="chart-wrap">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="시계열 예측값 비교 그래프">
          <rect x="0" y="0" width={width} height={height} fill="transparent" />

          {Array.from({ length: yTickCount + 1 }, (_, i) => {
            const value = yMin + ((yMax - yMin) * i) / yTickCount;
            const y = yScale(value);

            return (
              <g key={`y-tick-${i}`}>
                <line
                  x1={margin.left}
                  y1={y}
                  x2={margin.left + plotWidth}
                  y2={y}
                  className="grid"
                />
                <text x={margin.left - 12} y={y + 4} textAnchor="end" className="tick-label">
                  {value.toFixed(1)}
                </text>
              </g>
            );
          })}

          {values.map((_, i) => {
            if (i % xTickStep !== 0) {
              return null;
            }

            const x = xScale(i);

            return (
              <g key={`x-tick-${i}`}>
                <line
                  x1={x}
                  y1={margin.top}
                  x2={x}
                  y2={margin.top + plotHeight}
                  className="grid"
                />
                <text
                  x={x}
                  y={margin.top + plotHeight + 28}
                  textAnchor="middle"
                  className="tick-label"
                >
                  {i + 1}
                </text>
              </g>
            );
          })}

          <line
            x1={margin.left}
            y1={margin.top + plotHeight}
            x2={margin.left + plotWidth}
            y2={margin.top + plotHeight}
            className="axis"
          />
          <line
            x1={margin.left}
            y1={margin.top}
            x2={margin.left}
            y2={margin.top + plotHeight}
            className="axis"
          />

          <text
            x={18}
            y={margin.top + plotHeight / 2}
            transform={`rotate(-90, 18, ${margin.top + plotHeight / 2})`}
            textAnchor="middle"
            fill="#4b5563"
            fontSize="13"
          >
            값
          </text>
          <text
            x={margin.left + plotWidth / 2}
            y={height - 14}
            textAnchor="middle"
            fill="#4b5563"
            fontSize="13"
          >
            시점
          </text>

          {enabledSeries.map((item) => {
            const path = buildPath(item.values, xScale, yScale);

            if (!path) {
              return null;
            }

            return (
              <g key={item.key}>
                <path
                  d={path}
                  fill="none"
                  stroke={item.color}
                  strokeWidth={item.width}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  opacity={item.key === "actual" ? 1 : 0.92}
                />

                {item.values.map((value, i) => {
                  if (!Number.isFinite(value)) {
                    return null;
                  }

                  return (
                    <circle
                      key={`${item.key}-${i}`}
                      cx={xScale(i)}
                      cy={yScale(Number(value))}
                      r={item.key === "actual" ? 3.4 : 2.4}
                      fill={item.color}
                      opacity={item.key === "actual" ? 1 : 0.78}
                    />
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="legend">
        {enabledSeries.map((item) => (
          <span className="legend-item" style={{ color: item.color }} key={item.key}>
            <span className="legend-line" />
            <span>{item.label}</span>
          </span>
        ))}
      </div>
    </>
  );
}

function MetricsTable({ series, values }: { series: ForecastSeries[]; values: number[] }) {
  const rows = series
    .filter((item) => item.key !== "actual" && item.enabled)
    .map((item) => ({
      ...item,
      metrics: calculateMetrics(values, item.values)
    }));

  if (rows.length === 0) {
    return <div className="empty">표시 중인 예측 기법이 없습니다. 왼쪽에서 예측 기법을 선택해 주세요.</div>;
  }

  const metricRanges = {
    mae: getMetricRange(rows, "mae"),
    mse: getMetricRange(rows, "mse"),
    rmse: getMetricRange(rows, "rmse")
  };

  return (
    <table>
      <thead>
        <tr>
          <th>예측 기법</th>
          <th>계산 시점 수</th>
          <th>
            MAE
            <br />
            <small>평균절대오차</small>
          </th>
          <th>
            MSE
            <br />
            <small>평균제곱오차</small>
          </th>
          <th>
            RMSE
            <br />
            <small>평균제곱근오차</small>
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.key}>
            <td>
              <span className="method-name" style={{ color: row.color }}>
                <span className="swatch" />
                <span>{row.label}</span>
              </span>
            </td>
            <td>{row.metrics.count}</td>
            <td style={getHeatmapCellStyle(row.metrics.mae, metricRanges.mae)}>
              {formatMetric(row.metrics.mae)}
            </td>
            <td style={getHeatmapCellStyle(row.metrics.mse, metricRanges.mse)}>
              {formatMetric(row.metrics.mse)}
            </td>
            <td style={getHeatmapCellStyle(row.metrics.rmse, metricRanges.rmse)}>
              {formatMetric(row.metrics.rmse)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function Page() {
  const [values, setValues] = useState<number[]>(DEFAULT_VALUES);
  const [dataText, setDataText] = useState(formatData(DEFAULT_VALUES));
  const [dataError, setDataError] = useState("");
  const [alpha, setAlpha] = useState(0.4);
  const [smaWindow, setSmaWindow] = useState(3);
  const [lwmaWindow, setLwmaWindow] = useState(3);
  const [controls, setControls] = useState<Controls>({
    exp: true,
    reg1: true,
    reg2: true,
    reg3: false,
    sma: true,
    cma: false,
    lwma: true
  });

  const maxWindow = Math.max(2, Math.min(12, values.length - 1));
  const safeSmaWindow = Math.min(smaWindow, maxWindow);
  const safeLwmaWindow = Math.min(lwmaWindow, maxWindow);

  const series = useMemo(
    () => makeSeries(values, controls, alpha, safeSmaWindow, safeLwmaWindow),
    [values, controls, alpha, safeSmaWindow, safeLwmaWindow]
  );

  function updateControl(key: keyof Controls) {
    setControls((current) => ({ ...current, [key]: !current[key] }));
  }

  function applyData() {
    try {
      const parsed = parseValues(dataText);
      setValues(parsed);
      setDataError("");
      const nextMaxWindow = Math.max(2, Math.min(12, parsed.length - 1));

      if (smaWindow > nextMaxWindow) {
        setSmaWindow(nextMaxWindow);
      }

      if (lwmaWindow > nextMaxWindow) {
        setLwmaWindow(nextMaxWindow);
      }
    } catch (error) {
      setDataError(error instanceof Error ? error.message : "데이터를 적용할 수 없습니다.");
    }
  }

  function resetData() {
    setValues(DEFAULT_VALUES);
    setDataText(formatData(DEFAULT_VALUES));
    setDataError("");
    setSmaWindow(3);
    setLwmaWindow(3);
  }

  return (
    <>
      <header>
        <h1>시계열 데이터 예측 기법 비교</h1>
        <p className="subtitle">
          예시 데이터를 바탕으로 지수평활법, 선형회귀, 이동평균 계열의 예측값을 한 그래프에 표시하고,
          실제값과의 차이를 MAE·MSE·RMSE로 비교합니다.
        </p>
      </header>

      <main>
        <aside className="panel">
          <h2>설정</h2>

          <section className="control-group">
            <div className="group-title">예시 데이터</div>
            <textarea
              aria-label="예시 데이터 입력"
              value={dataText}
              onChange={(event) => setDataText(event.target.value)}
            />
            <div className="button-row">
              <button type="button" onClick={applyData}>
                데이터 적용
              </button>
              <button type="button" className="secondary" onClick={resetData}>
                초기화
              </button>
            </div>
            <p className="note">쉼표, 공백, 줄바꿈으로 구분해 숫자를 입력할 수 있습니다.</p>
            {dataError ? <div className="error">{dataError}</div> : null}
          </section>

          <section className="control-group">
            <div className="group-title">지수평활법</div>
            <label className="check">
              <input
                type="checkbox"
                checked={controls.exp}
                onChange={() => updateControl("exp")}
              />
              지수평활법 표시
            </label>
            <div className="slider-row">
              <span>가중치 α</span>
              <span className="slider-value">{alpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.01"
              max="0.99"
              step="0.01"
              value={alpha}
              onChange={(event) => setAlpha(Number(event.target.value))}
            />
          </section>

          <section className="control-group">
            <div className="group-title">선형회귀</div>
            <label className="check">
              <input
                type="checkbox"
                checked={controls.reg1}
                onChange={() => updateControl("reg1")}
              />
              1차 선형회귀
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={controls.reg2}
                onChange={() => updateControl("reg2")}
              />
              2차 선형회귀
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={controls.reg3}
                onChange={() => updateControl("reg3")}
              />
              3차 선형회귀
            </label>
          </section>

          <section className="control-group">
            <div className="group-title">이동평균</div>
            <label className="check">
              <input
                type="checkbox"
                checked={controls.sma}
                onChange={() => updateControl("sma")}
              />
              단순이동평균
            </label>
            <div className="slider-row">
              <span>데이터 개수</span>
              <span className="slider-value">{safeSmaWindow}</span>
            </div>
            <input
              type="range"
              min="2"
              max={maxWindow}
              step="1"
              value={safeSmaWindow}
              onChange={(event) => setSmaWindow(Number(event.target.value))}
            />

            <label className="check">
              <input
                type="checkbox"
                checked={controls.cma}
                onChange={() => updateControl("cma")}
              />
              누적이동평균
            </label>

            <label className="check">
              <input
                type="checkbox"
                checked={controls.lwma}
                onChange={() => updateControl("lwma")}
              />
              선형가중이동평균
            </label>
            <div className="slider-row">
              <span>데이터 개수</span>
              <span className="slider-value">{safeLwmaWindow}</span>
            </div>
            <input
              type="range"
              min="2"
              max={maxWindow}
              step="1"
              value={safeLwmaWindow}
              onChange={(event) => setLwmaWindow(Number(event.target.value))}
            />
          </section>
        </aside>

        <section className="layout-right">
          <section className="chart-card">
            <h2>실제값과 예측값 그래프</h2>
            <ForecastChart series={series} values={values} />
            <p className="note">
              지수평활법과 이동평균은 현재 시점 이전의 실제값만 사용해 현재 값을 예측합니다.
              회귀식은 전체 예시 데이터로 최소제곱 추세선을 구해 같은 시점의 적합값을 표시합니다.
            </p>
          </section>

          <section className="metrics-card">
            <h2>오차지표 비교</h2>
            <MetricsTable series={series} values={values} />
            <p className="note">
              MAE는 평균절대오차, MSE는 평균제곱오차, RMSE는 평균제곱근오차입니다.
              예측값이 존재하는 시점만 오차 계산에 포함합니다.
            </p>
          </section>
        </section>
      </main>
    </>
  );
}
