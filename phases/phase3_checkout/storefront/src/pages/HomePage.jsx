import site from '../data/site.json'
import ProductGrid from '../components/product/ProductGrid'
import './Pages.css'

function renderWithOnionImg(text) {
  return text.split('🧅').map((part, i, arr) => (
    <span key={i}>
      {part}
      {i < arr.length - 1 && (
        <img src="/tor-onion.png" alt="onion" className="hero-onion-img" />
      )}
    </span>
  ))
}

export default function HomePage() {
  return (
    <div className="page" data-testid="home-page">
      <div className="hero-banner">
        <h1>{renderWithOnionImg(site.hero.title)}</h1>
        <p>{site.hero.subtitle}</p>
      </div>

      <section className="section">
        <h2>Featured Products</h2>
        <ProductGrid products={site.products} />
      </section>
    </div>
  )
}
