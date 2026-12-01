import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useCart } from '../../context/CartContext'
import site from '../../data/site.json'
import './Header.css'

export default function Header() {
  const [query, setQuery] = useState('')
  const navigate = useNavigate()
  const { cartCount } = useCart()

  function handleSearch(e) {
    e.preventDefault()
    if (query.trim()) {
      navigate(`/search?q=${encodeURIComponent(query.trim())}`)
    }
  }

  return (
    <header className="header">
      <div className="header-top">
        <Link to="/" className="header-logo" data-testid="home-link" aria-label={site.nav.homeAriaLabel}>
          <div className="logo-icon-wrapper">
            <img src="/tor-onion.png" alt="AI" className="logo-onion-img" />
            <span className="logo-ai-label">AI</span>
          </div>
          <span className="logo-text">{site.store.name}</span>
        </Link>

        <form className="header-search" onSubmit={handleSearch}>
          <input
            type="text"
            data-testid="search-input"
            className="search-input"
            placeholder={site.nav.searchPlaceholder}
            value={query}
            onChange={e => setQuery(e.target.value)}
            aria-label="Search products"
          />
          <button type="submit" data-testid="search-button" className="search-btn" aria-label="Search">
            <svg viewBox="0 0 24 24" width="22" height="22"><path fill="#333" d="M15.5 14h-.79l-.28-.27a6.5 6.5 0 1 0-.7.7l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0A4.5 4.5 0 1 1 14 9.5 4.5 4.5 0 0 1 9.5 14z"/></svg>
          </button>
        </form>

        <div className="header-nav">
          <div className="header-account">
            <span className="nav-small">{site.nav.accountGreeting}</span>
            <span className="nav-big">{site.nav.accountLabel}</span>
          </div>
          <div className="header-orders">
            <span className="nav-small">Past</span>
            <span className="nav-big">& Future Orders</span>
          </div>
          <Link to="/cart" className="header-cart" data-testid="cart-link" aria-label={`Cart with ${cartCount} items`}>
            <div className="cart-icon">
              <span className="cart-count" data-testid="cart-count">{cartCount}</span>
              <svg viewBox="0 0 40 40" width="36" height="36"><path fill="#fff" d="M13 36c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zm18 0c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zM6 4h4l2.7 11.6L10.3 20c-.4.7-.3 1.5.2 2.1.5.6 1.2.9 2 .9H33v-2H12.5l1.8-4H29c.8 0 1.5-.5 1.8-1.2L35.3 6H9.2L8 2H4v2z"/></svg>
            </div>
            <span className="cart-label">Cart</span>
          </Link>
        </div>
      </div>

      <nav className="header-categories">
        {site.categories.map(cat => (
          <Link
            key={cat}
            to={cat === 'All' ? '/' : `/search?q=${encodeURIComponent(cat)}`}
            className="cat-link"
            data-testid={`category-link-${cat.toLowerCase().replace(/[& ]+/g, '-')}`}
          >
            {cat}
          </Link>
        ))}
      </nav>
    </header>
  )
}
