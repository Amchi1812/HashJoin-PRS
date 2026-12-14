// Jednostavan horizontalni stupcasti grafikon bez dodatnih biblioteka.
// items: [{ label, value, text, highlight }]
//   value     - duzina stupca (relativno prema najvecoj vrijednosti)
//   text      - tekst desno od stupca (npr. "31.934 parova (16 %)")
//   highlight - istaknuti stupac (npr. algoritam koji bi automatski izbor uzeo)
export default function BarChart({ items, tooltip }) {
  const max = Math.max(...items.map((i) => i.value), 1)
  return (
    <div className="bars">
      {items.map((it) => (
        <div className="bar-row" key={it.label} title={tooltip ? tooltip(it) : it.text}>
          <div className="bar-label">{it.label}</div>
          <div className="bar-track">
            <div
              className={'bar-fill' + (it.highlight ? ' bar-fill--hl' : '')}
              style={{ width: `${Math.max(1.5, (it.value / max) * 100)}%` }}
            />
          </div>
          <div className="bar-text">{it.text}</div>
        </div>
      ))}
    </div>
  )
}