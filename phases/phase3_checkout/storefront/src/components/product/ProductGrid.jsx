import ProductCard from './ProductCard'
import './ProductGrid.css'

export default function ProductGrid({ products }) {
  return (
    <div className="product-grid" data-testid="product-grid">
      {products.map(p => <ProductCard key={p.id} product={p} />)}
    </div>
  )
}
