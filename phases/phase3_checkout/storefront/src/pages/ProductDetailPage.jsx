import { useState } from 'react'
import { useParams, Link, useNavigate } from 'react-router-dom'
import { useCart } from '../context/CartContext'
import site from '../data/site.json'
import RatingStars from '../components/product/RatingStars'
import './Pages.css'

export default function ProductDetailPage() {
  const { productId } = useParams()
  const navigate = useNavigate()
  const { dispatch } = useCart()
  const [added, setAdded] = useState(false)
  const [imgError, setImgError] = useState(false)

  const product = site.products.find(p => p.id === productId)
  if (!product) return <div className="page"><h1>Product not found</h1><Link to="/">Back to Home</Link></div>

  const catColor = site.categoryColors[product.category] || '#888'

  function handleAdd() {
    dispatch({ type: 'ADD_ITEM', product })
    setAdded(true)
    setTimeout(() => setAdded(false), 1200)
  }

  function handleBuyNow() {
    dispatch({ type: 'ADD_ITEM', product })
    navigate('/cart')
  }

  return (
    <div className="page" data-testid="product-detail-page">
      <p className="breadcrumb">
        <Link to="/">Home</Link> &rsaquo; <Link to={`/search?q=${encodeURIComponent(product.category)}`}>{product.category}</Link> &rsaquo; {product.name}
      </p>

      <div className="product-detail">
        <div className="product-detail-image">
          {product.image && !imgError ? (
            <img
              src={product.image}
              alt={product.name}
              className="product-image"
              onError={() => setImgError(true)}
            />
          ) : (
            <div className="placeholder-img" style={{ background: catColor }}>
              <span>{product.name}</span>
            </div>
          )}
        </div>

        <div className="product-detail-info">
          <h1 data-testid="product-name">{product.name}</h1>
          <RatingStars rating={product.rating} reviewCount={product.reviewCount} />

          <div>
            <span className="detail-price" data-testid="product-price">${product.price.toFixed(2)}</span>
            {product.originalPrice && (
              <span className="detail-original"> List: ${product.originalPrice.toFixed(2)}</span>
            )}
          </div>

          <p className="detail-stock">{product.inStock ? 'In Stock' : 'Out of Stock'}</p>
          <p className="detail-desc">{product.description}</p>
          <p className="detail-category">Category: {product.category}</p>

          <div className="product-detail-actions">
            <button className="btn-yellow" data-testid="add-to-cart-btn" onClick={handleAdd}>
              {added ? '✓ Added to Cart' : site.labels.addToCart}
            </button>
            <button className="btn-orange" data-testid="buy-now-btn" onClick={handleBuyNow}>
              {site.labels.buyNow}
            </button>
            <button className="btn-bitcoin" data-testid="buy-bitcoin-btn" onClick={handleBuyNow}>
              <svg viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" style={{ width: 48, height: 48, flexShrink: 0, display: 'block' }}>
                <path d="M22.5 13.8c.3-2-1.2-3.1-3.3-3.8l.7-2.8-1.7-.4-.7 2.7-1.3-.3.7-2.7-1.7-.4-.7 2.8-2.6-.6-.4 1.8s1.3.3 1.2.3c.7.2.8.6.8 1l-.9 3.5c.1 0 .2.1.3.1l-.3-.1-1.2 4.8c-.1.3-.4.7-1 .5 0 .1-1.2-.3-1.2-.3l-.8 1.9 2.5.6 1.4.4-.7 2.8 1.7.4.7-2.8 1.3.3-.7 2.8 1.7.4.7-2.8c2.9.5 5-.2 5.9-2.8.7-2-.1-3.2-1.5-3.9 1.1-.3 1.9-1 2.1-2.5zm-3.7 5.2c-.5 2-3.9 1-5 .7l.9-3.6c1.1.3 4.6.8 4.1 2.9zm.5-5.3c-.5 1.8-3.3.9-4.2.7l.8-3.3c1 .2 4 .7 3.4 2.6z" fill="#f7931a"/>
              </svg>
              <span style={{ lineHeight: 1 }}>Pay with Bitcoin</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
