import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "시계열 데이터 예측 기법 비교",
  description:
    "지수평활법, 선형회귀, 이동평균 계열의 시계열 예측값과 오차지표를 인터랙티브하게 비교하는 웹페이지입니다."
};

export default function RootLayout({
  children
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
