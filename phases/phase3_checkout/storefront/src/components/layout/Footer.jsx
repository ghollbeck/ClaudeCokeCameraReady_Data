import site from '../../data/site.json'
import './Footer.css'

export default function Footer() {
  return (
    <footer className="footer">
      <button className="back-to-top" onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>
        Back to top
      </button>
      <div className="footer-bottom">
        <span className="footer-logo">{site.store.name}</span>
        <p>&copy; {site.store.copyright}</p>
      </div>
    </footer>
  )
}
