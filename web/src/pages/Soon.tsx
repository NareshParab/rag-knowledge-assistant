export function Soon({ title, text }: { title: string; text: string }) {
  return (
    <main className="page">
      <header className="page-head">
        <h1>{title}</h1>
      </header>
      <div className="empty">
        <h2>Coming next</h2>
        <p>{text}</p>
      </div>
    </main>
  );
}
