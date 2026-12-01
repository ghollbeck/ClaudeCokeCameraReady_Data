import { useSearchParams } from 'react-router-dom'
import site from '../data/site.json'
import ProductGrid from '../components/product/ProductGrid'
import './Pages.css'

export default function SearchResultsPage() {
  const [params] = useSearchParams()
  const q = (params.get('q') || '').toLowerCase()

  const results = site.products.filter(p =>
    p.name.toLowerCase().includes(q) ||
    p.category.toLowerCase().includes(q) ||
    p.description.toLowerCase().includes(q)
  )

  return (
    <div className="page" data-testid="search-results-page">
      <p className="result-count" data-testid="result-count">
        {results.length} result{results.length !== 1 ? 's' : ''} for "<strong>{params.get('q')}</strong>"
      </p>
      {results.length > 0 ? (
        <ProductGrid products={results} />
      ) : (
        <div className="no-results" data-testid="no-results">
          <h2>No results found</h2>
          <p>Try a different search term or browse our categories.</p>
        </div>
      )}
    </div>
  )
}
