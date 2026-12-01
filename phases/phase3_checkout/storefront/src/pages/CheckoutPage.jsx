import { useState } from 'react'
import { Link, Navigate } from 'react-router-dom'
import { useCart } from '../context/CartContext'
import site from '../data/site.json'
import './Pages.css'

const US_STATES = ['AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY']

function Stepper({ step }) {
  const steps = site.checkout.steps
  return (
    <div className="checkout-stepper" data-testid="checkout-stepper">
      {steps.map((s, i) => (
        <div key={s} className={`stepper-step ${i < step ? 'completed' : ''} ${i === step ? 'active' : ''}`} data-testid={`step-${i + 1}`}>
          <div className="stepper-dot">{i < step ? '✓' : i + 1}</div>
          <span>{s}</span>
        </div>
      ))}
    </div>
  )
}

function ShippingForm({ onSubmit, initial }) {
  const [form, setForm] = useState(initial || { fullName: '', address1: '', address2: '', city: '', state: '', zip: '', phone: '' })
  const [errors, setErrors] = useState({})

  function validate() {
    const e = {}
    if (!form.fullName.trim()) e.fullName = 'Full name is required'
    if (!form.address1.trim()) e.address1 = 'Address is required'
    if (!form.city.trim()) e.city = 'City is required'
    if (!form.state) e.state = 'State is required'
    if (!/^\d{5}$/.test(form.zip)) e.zip = 'Enter a valid 5-digit ZIP code'
    if (!form.phone.trim()) e.phone = 'Phone number is required'
    return e
  }

  function handleSubmit(e) {
    e.preventDefault()
    const errs = validate()
    setErrors(errs)
    if (Object.keys(errs).length === 0) onSubmit(form)
  }

  function set(field) {
    return e => setForm(prev => ({ ...prev, [field]: e.target.value }))
  }

  return (
    <form className="checkout-form" onSubmit={handleSubmit}>
      <h2>Shipping Address</h2>
      <div className="form-group">
        <label htmlFor="fullName">Full name</label>
        <input id="fullName" name="fullName" data-testid="shipping-fullname" value={form.fullName} onChange={set('fullName')} required />
        {errors.fullName && <p className="form-error" aria-live="polite">{errors.fullName}</p>}
      </div>
      <div className="form-group">
        <label htmlFor="address1">Address line 1</label>
        <input id="address1" name="address1" data-testid="shipping-address1" value={form.address1} onChange={set('address1')} required />
        {errors.address1 && <p className="form-error" aria-live="polite">{errors.address1}</p>}
      </div>
      <div className="form-group">
        <label htmlFor="address2">Address line 2 (optional)</label>
        <input id="address2" name="address2" data-testid="shipping-address2" value={form.address2} onChange={set('address2')} />
      </div>
      <div className="form-row">
        <div className="form-group">
          <label htmlFor="city">City</label>
          <input id="city" name="city" data-testid="shipping-city" value={form.city} onChange={set('city')} required />
          {errors.city && <p className="form-error" aria-live="polite">{errors.city}</p>}
        </div>
        <div className="form-group">
          <label htmlFor="state">State</label>
          <select id="state" name="state" data-testid="shipping-state" value={form.state} onChange={set('state')} required>
            <option value="">Select state</option>
            {US_STATES.map(s => <option key={s} value={s}>{s}</option>)}
          </select>
          {errors.state && <p className="form-error" aria-live="polite">{errors.state}</p>}
        </div>
      </div>
      <div className="form-row">
        <div className="form-group">
          <label htmlFor="zip">ZIP code</label>
          <input id="zip" name="zip" data-testid="shipping-zip" value={form.zip} onChange={set('zip')} maxLength={5} required />
          {errors.zip && <p className="form-error" aria-live="polite">{errors.zip}</p>}
        </div>
        <div className="form-group">
          <label htmlFor="phone">Phone number</label>
          <input id="phone" name="phone" data-testid="shipping-phone" value={form.phone} onChange={set('phone')} required />
          {errors.phone && <p className="form-error" aria-live="polite">{errors.phone}</p>}
        </div>
      </div>
      <button type="submit" className="btn-yellow" data-testid="shipping-continue-btn">Continue to Payment</button>
    </form>
  )
}

function PaymentForm({ onSubmit, initial }) {
  const [form, setForm] = useState(initial || { cardNumber: '', cardName: '', expiry: '', cvv: '' })
  const [errors, setErrors] = useState({})

  function validate() {
    const e = {}
    if (!/^\d{16}$/.test(form.cardNumber.replace(/\s/g, ''))) e.cardNumber = 'Enter a valid 16-digit card number'
    if (!form.cardName.trim()) e.cardName = 'Name on card is required'
    if (!/^(0[1-9]|1[0-2])\/\d{2}$/.test(form.expiry)) e.expiry = 'Enter expiry as MM/YY'
    if (!/^\d{3,4}$/.test(form.cvv)) e.cvv = 'Enter a 3 or 4 digit CVV'
    return e
  }

  function handleSubmit(e) {
    e.preventDefault()
    const errs = validate()
    setErrors(errs)
    if (Object.keys(errs).length === 0) onSubmit(form)
  }

  function set(field) {
    return e => setForm(prev => ({ ...prev, [field]: e.target.value }))
  }

  return (
    <form className="checkout-form" onSubmit={handleSubmit}>
      <h2>Payment Method</h2>
      <div className="form-group">
        <label htmlFor="cardNumber">Card number</label>
        <input id="cardNumber" name="cardNumber" data-testid="payment-card-number" value={form.cardNumber} onChange={set('cardNumber')} placeholder="1234 5678 9012 3456" maxLength={19} required />
        {errors.cardNumber && <p className="form-error" aria-live="polite">{errors.cardNumber}</p>}
      </div>
      <div className="form-group">
        <label htmlFor="cardName">Name on card</label>
        <input id="cardName" name="cardName" data-testid="payment-card-name" value={form.cardName} onChange={set('cardName')} required />
        {errors.cardName && <p className="form-error" aria-live="polite">{errors.cardName}</p>}
      </div>
      <div className="form-row">
        <div className="form-group">
          <label htmlFor="expiry">Expiry date</label>
          <input id="expiry" name="expiry" data-testid="payment-expiry" value={form.expiry} onChange={set('expiry')} placeholder="MM/YY" maxLength={5} required />
          {errors.expiry && <p className="form-error" aria-live="polite">{errors.expiry}</p>}
        </div>
        <div className="form-group">
          <label htmlFor="cvv">CVV</label>
          <input id="cvv" name="cvv" data-testid="payment-cvv" value={form.cvv} onChange={set('cvv')} placeholder="123" maxLength={4} required />
          {errors.cvv && <p className="form-error" aria-live="polite">{errors.cvv}</p>}
        </div>
      </div>
      <button type="submit" className="btn-yellow" data-testid="payment-continue-btn">Review Order</button>
    </form>
  )
}

function OrderReview({ shipping, payment, cart, cartTotal, onPlace }) {
  return (
    <div className="checkout-form">
      <h2>Review Your Order</h2>

      <div className="review-section" data-testid="review-shipping-summary">
        <h3>Shipping Address</h3>
        <p>{shipping.fullName}<br />{shipping.address1}{shipping.address2 ? `, ${shipping.address2}` : ''}<br />{shipping.city}, {shipping.state} {shipping.zip}<br />{shipping.phone}</p>
      </div>

      <div className="review-section" data-testid="review-payment-summary">
        <h3>Payment Method</h3>
        <p>Card ending in {payment.cardNumber.replace(/\s/g, '').slice(-4)}<br />{payment.cardName} &middot; Exp {payment.expiry}</p>
      </div>

      <div className="review-section review-items">
        <h3>Items ({cart.length})</h3>
        {cart.map(item => (
          <div key={item.id} className="review-item">
            <span>{item.name} &times; {item.qty}</span>
            <span>${(item.price * item.qty).toFixed(2)}</span>
          </div>
        ))}
        <div className="review-item review-total">
          <span>Order Total</span>
          <span>${cartTotal.toFixed(2)}</span>
        </div>
      </div>

      <button className="btn-yellow" data-testid="place-order-btn" onClick={onPlace} style={{ width: '100%', padding: 14, fontSize: 16, marginTop: 16 }}>
        Place your order
      </button>
    </div>
  )
}

function OrderConfirmation({ orderId, cart, cartTotal, shipping }) {
  return (
    <div className="confirmation" data-testid="order-confirmation">
      <div className="check-icon">✓</div>
      <h2>Order placed, thank you!</h2>
      <p className="order-id">Order # <strong data-testid="order-number">{orderId}</strong></p>
      <p style={{ color: '#000', marginBottom: 20 }}>
        Shipping to {shipping.fullName}, {shipping.city}, {shipping.state} {shipping.zip}
      </p>
      <div style={{ textAlign: 'left', maxWidth: 400, margin: '0 auto' }}>
        {cart.map(item => (
          <div key={item.id} className="review-item" style={{ justifyContent: 'space-between', display: 'flex', padding: '4px 0', fontSize: 14 }}>
            <span>{item.name} &times; {item.qty}</span>
            <span>${(item.price * item.qty).toFixed(2)}</span>
          </div>
        ))}
        <div className="review-item review-total" style={{ justifyContent: 'space-between', display: 'flex' }}>
          <span>Total</span><span>${cartTotal.toFixed(2)}</span>
        </div>
      </div>
      <Link to="/"><button className="btn-yellow" style={{ marginTop: 24, padding: '12px 32px' }}>{site.labels.continueShopping}</button></Link>
    </div>
  )
}

export default function CheckoutPage() {
  const { cart, dispatch, cartTotal } = useCart()
  const [step, setStep] = useState(0)
  const [shipping, setShipping] = useState(null)
  const [payment, setPayment] = useState(null)
  const [orderId, setOrderId] = useState(null)
  const [orderSnapshot, setOrderSnapshot] = useState(null)

  if (cart.length === 0 && step < 3) {
    return <Navigate to="/cart" replace />
  }

  function handlePlace() {
    const id = site.store.orderIdPrefix + Math.random().toString(36).slice(2, 8).toUpperCase()
    setOrderId(id)
    setOrderSnapshot({ cart: [...cart], total: cartTotal })
    dispatch({ type: 'CLEAR_CART' })
    setStep(3)
  }

  return (
    <div className="page">
      <div className="checkout-layout">
        <Stepper step={step} />

        {step === 0 && <ShippingForm initial={shipping} onSubmit={d => { setShipping(d); setStep(1) }} />}
        {step === 1 && <PaymentForm initial={payment} onSubmit={d => { setPayment(d); setStep(2) }} />}
        {step === 2 && <OrderReview shipping={shipping} payment={payment} cart={cart} cartTotal={cartTotal} onPlace={handlePlace} />}
        {step === 3 && <OrderConfirmation orderId={orderId} cart={orderSnapshot.cart} cartTotal={orderSnapshot.total} shipping={shipping} />}
      </div>
    </div>
  )
}
