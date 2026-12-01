import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useCart } from '../../context/CartContext'
import site from '../../data/site.json'
import RatingStars from './RatingStars'
import './ProductCard.css'

export default function ProductCard({ product }) {
  const { dispatch } = useCart()
  const [added, setAdded] = useState(false)
  const [imgError, setImgError] = useState(false)

  const catColor = site.categoryColors[product.category] || '#888'

  function handleAdd() {
    dispatch({ type: 'ADD_ITEM', product })
    setAdded(true)
    setTimeout(() => setAdded(false), 1200)
  }

  return (
    <article className="product-card" data-testid={`product-card-${product.id}`}>
      <Link to={`/product/${product.id}`} className="product-card-image">
        {product.image && !imgError ? (
          <img
            src={product.image}
            alt={product.name}
            className="product-image"
            onError={() => setImgError(true)}
          />
        ) : (
          <div className="placeholder-img" style={{ background: catColor }}>
            <span>{product.name.split(' ').slice(0, 3).join(' ')}</span>
          </div>
        )}
      </Link>
      <div className="product-card-info">
        <Link to={`/product/${product.id}`} className="product-card-name" data-testid={`product-link-${product.id}`}>
          {product.name}
        </Link>
        <RatingStars rating={product.rating} reviewCount={product.reviewCount} />
        <div className="product-card-price">
          <span className="price-current">${product.price.toFixed(2)}</span>
          {product.originalPrice && (
            <span className="price-original">${product.originalPrice.toFixed(2)}</span>
          )}
        </div>
        <button
          className="btn-yellow add-to-cart-small"
          data-testid={`add-to-cart-${product.id}`}
          onClick={handleAdd}
        >
          {added ? '✓ Added' : site.labels.addToCart}
        </button>
      </div>
    </article>
  )
}
