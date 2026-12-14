import { useEffect, useState } from 'react'
import BarChart from './BarChart.jsx'

// ---------------------------------------------------------------- pomocne funkcije

// Brojevi u bosanskom formatu (1.234.567 i 12,5), bez oslanjanja na lokalne
// postavke preglednika.
function fmt(x, decimals = 0) {
  const [i, d] = Math.abs(x).toFixed(decimals).split('.')
  const int = i.replace(/\B(?=(\d{3})+(?!\d))/g, '.')
  const dec = d && /[1-9]/.test(d) ? ',' + d.replace(/0+$/, '') : ''
  return (x < 0 ? '-' : '') + int + dec
}
const num = (x) => fmt(x)
const ms = (x) => `${fmt(x, x < 10 ? 2 : 1)} ms`
const pct = (x) => `${fmt(x * 100, x < 0.1 ? 2 : 1)} %`

function bytes(b) {
  const u = ['B', 'KB', 'MB', 'GB', 'TB']
  let i = 0
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++ }
  return `${fmt(b, b < 10 ? 1 : 0)} ${u[i]}`
}

const ALGO_NAMES = {
  sekvencijalni: 'Sekvencijalni',
  radix: 'Radix particije (B)',
  taskovi: 'Taskovi + SIMD (C)',
}

async function api(path, options = {}) {
  const r = await fetch(path, options)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || `Greška ${r.status}`)
  return data
}

const postJson = (path, body) =>
  api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

// ---------------------------------------------------------------- aplikacija

export default function App() {
  const [demo, setDemo] = useState([])
  const [dataset, setDataset] = useState(null) // { id, naziv, lijeva, desna, kolone_lijevo, kolone_desno, kljuc }
  const [keyL, setKeyL] = useState('')
  const [keyR, setKeyR] = useState('')
  const [algo, setAlgo] = useState('auto')
  const [result, setResult] = useState(null)
  const [compare, setCompare] = useState(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    api('/api/demo').then(setDemo).catch((e) => setError(e.message))
  }, [])

  function chooseDataset(d) {
    setDataset(d)
    const def = d.kljuc && d.kolone_lijevo.includes(d.kljuc) ? d.kljuc : d.kolone_lijevo[0]
    setKeyL(def || '')
    setKeyR(d.kolone_desno.includes(def) ? def : d.kolone_desno[0] || '')
    setResult(null)
    setCompare(null)
    setError('')
  }

  async function run(fn, label) {
    setBusy(label)
    setError('')
    try { await fn() } catch (e) { setError(e.message) } finally { setBusy('') }
  }

  const generate = () => run(async () => setDemo(await postJson('/api/demo/generisi', { manje: false })), 'Generišem demo podatke (oko pola minute)…')

  const upload = (files) => run(async () => {
    const fd = new FormData()
    fd.append('lijeva', files.left)
    fd.append('desna', files.right)
    const d = await api('/api/upload', { method: 'POST', body: fd })
    chooseDataset({ ...d, naziv: `${d.lijeva} i ${d.desna}` })
  }, 'Učitavam tabele…')

  const join = (extra = {}) => run(async () => {
    const res = await postJson('/api/spoji', {
      skup: dataset.id, kljuc: keyL, kljuc_desno: keyR !== keyL ? keyR : null, algoritam: algo, ...extra,
    })
    if (res.status === 'greska') throw new Error(res.poruka)
    setResult(res)
  }, extra.samo_broj ? 'Brojim parove…' : 'Analiziram i spajam…')

  const runCompare = (extra = {}) => run(async () => {
    const res = await postJson('/api/spoji', {
      skup: dataset.id, kljuc: keyL, kljuc_desno: keyR !== keyL ? keyR : null, algoritam: 'auto', uporedi: true, ...extra,
    })
    if (res.status === 'greska') throw new Error(res.poruka)
    if (res.status === 'poredjenje') setCompare(res)
    else setResult(res) // upozorenje ili prazan rezultat
  }, 'Pokrećem sva tri algoritma (po 3 puta)…')

  return (
    <div className="page">
      <header className="top">
        <h1>hashjoin</h1>
        <p>Spajanje dvije CSV tabele po ključu, paralelnim hash joinom iz projekta PRS.</p>
      </header>

      <section className="card">
        <h2><span className="step">1</span>Podaci</h2>
        <DatasetPicker demo={demo} selected={dataset} onSelect={chooseDataset} onGenerate={generate} onUpload={upload} busy={!!busy} />
      </section>

      {dataset && (
        <section className="card">
          <h2><span className="step">2</span>Spajanje: {dataset.naziv}</h2>
          <div className="form-row">
            <label>Ključ u lijevoj tabeli
              <select value={keyL} onChange={(e) => setKeyL(e.target.value)}>
                {dataset.kolone_lijevo.map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
            <label>Ključ u desnoj tabeli
              <select value={keyR} onChange={(e) => setKeyR(e.target.value)}>
                {dataset.kolone_desno.map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
            <label>Algoritam
              <select value={algo} onChange={(e) => setAlgo(e.target.value)}>
                <option value="auto">Automatski izbor</option>
                <option value="sekvencijalni">Sekvencijalni</option>
                <option value="radix">Radix particije (varijanta B)</option>
                <option value="taskovi">Taskovi + SIMD (varijanta C)</option>
              </select>
            </label>
          </div>
          <div className="actions">
            <button className="primary" disabled={!!busy} onClick={() => join()}>Analiziraj i spoji</button>
            <button disabled={!!busy} onClick={() => runCompare()}>Uporedi algoritme</button>
          </div>
        </section>
      )}

      {busy && <div className="busy"><span className="spinner" />{busy}</div>}
      {error && <div className="alert alert--error">{error}</div>}

      {result && <ResultView res={result} onForce={() => join({ nastavi: true })} onCount={() => join({ samo_broj: true })} busy={!!busy} />}
      {compare && <CompareView res={compare} />}

      <footer className="foot">Sve se izvršava lokalno, na ovom računaru.</footer>
    </div>
  )
}

// ---------------------------------------------------------------- izbor podataka

function DatasetPicker({ demo, selected, onSelect, onGenerate, onUpload, busy }) {
  const [files, setFiles] = useState({ left: null, right: null })
  const anyDemo = demo.some((d) => d.dostupno)
  return (
    <div className="picker">
      <div className="demo-grid">
        {demo.map((d) => (
          <button
            key={d.id}
            className={'demo' + (selected?.id === d.id ? ' demo--on' : '')}
            disabled={!d.dostupno || busy}
            onClick={() => onSelect(d)}
          >
            <strong>{d.naziv}</strong>
            <span>{d.opis}</span>
            <code>{d.lijeva} × {d.desna}</code>
          </button>
        ))}
      </div>
      {!anyDemo && (
        <div className="note">
          Demo podaci još nisu napravljeni.{' '}
          <button className="link" disabled={busy} onClick={onGenerate}>Generiši demo podatke</button>
        </div>
      )}
      <div className="upload">
        <div className="upload-title">Ili vlastite tabele (CSV sa zaglavljem, razdvajač zarez):</div>
        <div className="form-row">
          <label>Lijeva tabela
            <input type="file" accept=".csv,text/csv" onChange={(e) => setFiles({ ...files, left: e.target.files[0] })} />
          </label>
          <label>Desna tabela
            <input type="file" accept=".csv,text/csv" onChange={(e) => setFiles({ ...files, right: e.target.files[0] })} />
          </label>
          <button disabled={!files.left || !files.right || busy} onClick={() => onUpload(files)}>Učitaj</button>
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- rezultat

function ResultView({ res, onForce, onCount, busy }) {
  const a = res.analiza
  const hot = a.najcesci.filter((h) => h.parova >= 0.01 * a.parova)
  return (
    <section className="card">
      <h2><span className="step">3</span>Rezultat</h2>

      <div className="tiles">
        <Tile label={res.lijeva.ime} value={num(res.lijeva.redova)} sub="redova" />
        <Tile label={res.desna.ime} value={num(res.desna.redova)} sub="redova" />
        <Tile label="Očekivani rezultat" value={num(a.parova)} sub={`parova, oko ${bytes(a.procjena_bajta)}`} />
        <Tile label="Različitih ključeva" value={`${num(a.razlicitih_lijevo)} / ${num(a.razlicitih_desno)}`} sub="lijevo / desno" />
      </div>

      <Warnings res={res} />

      {hot.length > 0 && (
        <div className="block">
          <h3>
            Najčešći ključevi{' '}
            {a.neravnomjerno
              ? <span className="badge badge--warn">neravnomjerno: jedan ključ nosi {pct(a.udio_najjaceg)} parova</span>
              : <span className="badge">ravnomjerno</span>}
          </h3>
          <BarChart
            items={hot.map((h) => ({
              label: `'${h.kljuc}'`,
              value: h.parova,
              text: `${num(h.parova)} parova (${pct(h.parova / a.parova)})`,
            }))}
            tooltip={(it) => {
              const h = hot.find((x) => `'${x.kljuc}'` === it.label)
              return `${num(h.lijevo)} × ${num(h.desno)} = ${num(h.parova)} parova`
            }}
          />
        </div>
      )}

      {res.status === 'prazno' && <div className="alert">Nijedan ključ se ne poklapa, rezultat bi bio prazan.</div>}

      {res.status === 'upozorenje' && (
        <div className="alert alert--warn">
          <strong>Rezultat bi imao {num(a.parova)} redova (oko {bytes(a.procjena_bajta)}).</strong> Spajanje nije pokrenuto.
          Vjerovatan uzrok je ključ koji se ponavlja u obje tabele (vidi najčešće ključeve).
          <div className="actions">
            <button disabled={busy} onClick={onCount}>Samo prebroj</button>
            <button className="primary" disabled={busy} onClick={onForce}>Ipak spoji</button>
          </div>
        </div>
      )}

      {res.status === 'samo_broj' && (
        <div className="alert">Rezultat bi imao <strong>{num(a.parova)}</strong> redova. Broj je izračunat iz analize ključeva, bez pravljenja parova.</div>
      )}

      {res.status === 'ok' && (
        <>
          <div className="block method">
            <div><span className="muted">Metoda:</span> {res.algoritam.opis}{res.algoritam.ime !== 'sekvencijalni' && `, ${res.niti} niti`}</div>
            <div className="muted">Razlog: {res.algoritam.razlog}</div>
          </div>
          <div className="timings">
            <Timing label="Učitavanje" v={res.vremena_ms.ucitavanje} />
            <Timing label="Analiza" v={res.vremena_ms.analiza} />
            <Timing label="Spajanje" v={res.vremena_ms.spajanje} hl />
            <Timing label="Zapis" v={res.vremena_ms.zapis} />
          </div>
          <div className="block">
            <div className="preview-head">
              <h3>Spojena tabela: {num(res.pronadjeno)} redova</h3>
              <a className="button primary" href={`/api/preuzmi/${res.rezultat_id}`}>Preuzmi CSV ({bytes(res.velicina_bajta)})</a>
            </div>
            <Preview data={res.pregled} total={res.pronadjeno} />
          </div>
        </>
      )}
    </section>
  )
}

function Warnings({ res }) {
  const a = res.analiza
  const items = []
  if (a.bez_para_lijevo) items.push(`${num(a.bez_para_lijevo)} redova iz ${res.lijeva.ime} nema par u ${res.desna.ime}`)
  if (a.bez_para_desno) items.push(`${num(a.bez_para_desno)} redova iz ${res.desna.ime} nema par u ${res.lijeva.ime}`)
  if (a.null_lijevo || a.null_desno) items.push(`Prazan ključ (NULL): ${num(a.null_lijevo)} lijevo, ${num(a.null_desno)} desno; takvi redovi se ne spajaju`)
  if (!items.length) return null
  return <ul className="warnings">{items.map((t) => <li key={t}>{t}</li>)}</ul>
}

function Tile({ label, value, sub }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      <div className="tile-sub">{sub}</div>
    </div>
  )
}

function Timing({ label, v, hl }) {
  return (
    <div className={'timing' + (hl ? ' timing--hl' : '')}>
      <span>{label}</span>
      <strong>{ms(v)}</strong>
    </div>
  )
}

function Preview({ data, total }) {
  if (!data) return null
  return (
    <>
      <div className="table-wrap">
        <table>
          <thead><tr>{data.kolone.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {data.redovi.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j}>{v}</td>)}</tr>)}
          </tbody>
        </table>
      </div>
      {total > data.redovi.length && <div className="muted small">Prikazano prvih {data.redovi.length} od {num(total)} redova.</div>}
    </>
  )
}

// ---------------------------------------------------------------- poredjenje

function CompareView({ res }) {
  const seq = res.poredjenje.find((c) => c.algoritam === 'sekvencijalni')
  const best = Math.min(...res.poredjenje.map((c) => c.ms))
  return (
    <section className="card">
      <h2><span className="step">★</span>Poređenje algoritama</h2>
      <p className="muted">
        {res.lijeva.ime} × {res.desna.ime}, {num(res.analiza.parova)} parova, {res.niti} niti.
        Svaka vrijednost je medijana od 3 mjerenja; zapis u fajl nije uključen. Kraći stupac je bolji.
      </p>
      <BarChart
        items={res.poredjenje.map((c) => ({
          label: ALGO_NAMES[c.algoritam],
          value: c.ms,
          text: `${ms(c.ms)}  ·  ${fmt(seq.ms / c.ms, 2)}× u odnosu na sekvencijalni`,
          highlight: c.ms === best,
        }))}
        tooltip={(it) => it.text}
      />
      <div className="muted small">
        Automatski izbor: <strong>{ALGO_NAMES[res.algoritam.ime]}</strong> ({res.algoritam.razlog}).
        Svi algoritmi su pronašli isti broj parova: {res.poredjenje.every((c) => c.parova === res.poredjenje[0].parova) ? 'da' : 'NE'}.
      </div>
    </section>
  )
}