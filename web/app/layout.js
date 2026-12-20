import "./globals.css";

export const metadata = {
  title: "Nova SWE Assistant",
  description: "Multi-Agent SWE Assistant Dashboard",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
