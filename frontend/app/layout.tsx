import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hukuk AI — Emsal Karar Asistanı",
  description:
    "788.973 emsal kararı yapay zeka ile analiz edin. Adalet Bakanlığı UYAP veritabanı üzerinden RAG tabanlı hukuki asistan.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="tr">
      <body>{children}</body>
    </html>
  );
}
