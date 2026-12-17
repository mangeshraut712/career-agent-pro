import Link from "next/link";

export default function NotFound() {
  return (
    <section aria-labelledby="missing-title" style={{ maxWidth: 680, margin: "12vh auto", padding: "2rem", textAlign: "center" }}>
      <p style={{ color: "var(--primary)", font: "600 14px ui-monospace, monospace" }}>Application desk / 404</p>
      <h1 id="missing-title" style={{ fontFamily: "Georgia, serif", fontSize: "clamp(2.3rem, 6vw, 4rem)", lineHeight: 1.05, margin: "1rem 0" }}>
        Page not found
      </h1>
      <p style={{ lineHeight: 1.6 }}>Check the address or return to your application tools.</p>
      <Link href="/" style={{ display: "inline-block", marginTop: 24, padding: "14px 20px", background: "var(--primary)", color: "#fff", borderRadius: 6 }}>
        Open CareerAgentPro
      </Link>
    </section>
  );
}
