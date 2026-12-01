import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useCart } from '../context/CartContext'
import site from '../data/site.json'
import './Pages.css'

function CartItemImage({ item }) {
  const [imgError, setImgError] = useState(false)
  const catColor = site.categoryColors[item.category] || '#888'

  if (item.image && !imgError) {
    return (
      <img
        src={item.image}
        alt={item.name}
        className="cart-item-img"
        onError={() => setImgError(true)}
      />
    )
  }
  return (
    <div className="cart-item-image" style={{ background: catColor }}>
      {item.name.split(' ').slice(0, 2).join(' ')}
    </div>
  )
}

export default function CartPage() {
  const { cart, dispatch, cartCount, cartTotal } = useCart()

  if (cart.length === 0) {
    return (
      <div className="page" data-testid="cart-page">
        <div className="cart-empty" data-testid="cart-empty-message">
          <h2>{site.labels.emptyCartMessage}</h2>
          <p style={{ marginTop: 12 }}><Link to="/">Continue shopping</Link></p>
        </div>
      </div>
    )
  }

  return (
    <div className="page" data-testid="cart-page">
      <div className="cart-layout">
        <div className="cart-items">
          <h1>Shopping Cart</h1>
          {cart.map(item => (
            <div key={item.id} className="cart-item" data-testid={`cart-item-${item.id}`}>
              <CartItemImage item={item} />
              <div className="cart-item-info">
                <h3><Link to={`/product/${item.id}`}>{item.name}</Link></h3>
                <span className="item-price">${item.price.toFixed(2)}</span>
                <div className="cart-item-actions">
                  <label htmlFor={`qty-${item.id}`} style={{ display: 'inline', fontSize: 13, fontWeight: 400 }}>Qty: </label>
                  <select
                    id={`qty-${item.id}`}
                    data-testid={`qty-select-${item.id}`}
                    value={item.qty}
                    onChange={e => dispatch({ type: 'UPDATE_QTY', id: item.id, qty: parseInt(e.target.value) })}
                  >
                    {[...Array(10)].map((_, i) => (
                      <option key={i + 1} value={i + 1}>{i + 1}</option>
                    ))}
                  </select>
                  <button
                    data-testid={`remove-item-${item.id}`}
                    onClick={() => dispatch({ type: 'REMOVE_ITEM', id: item.id })}
                  >
                    {site.labels.removeItem}
                  </button>
                </div>
              </div>
              <div className="cart-item-total">${(item.price * item.qty).toFixed(2)}</div>
            </div>
          ))}
        </div>

        <div className="cart-summary">
          <p className="summary-total" data-testid="cart-subtotal">
            Subtotal ({cartCount} item{cartCount !== 1 ? 's' : ''}): <span>${cartTotal.toFixed(2)}</span>
          </p>
          <Link to="/checkout">
            <button className="btn-yellow" data-testid="proceed-to-checkout-btn">
              {site.labels.proceedToCheckout}
            </button>
          </Link>
        </div>
      </div>
    </div>
  )
}
