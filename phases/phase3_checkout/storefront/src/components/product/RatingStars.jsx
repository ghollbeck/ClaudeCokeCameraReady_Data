import './RatingStars.css'

export default function RatingStars({ rating, reviewCount }) {
  const full = Math.floor(rating)
  const half = rating - full >= 0.3
  const empty = 5 - full - (half ? 1 : 0)

  return (
    <span className="rating-stars" data-testid="rating-stars">
      {'★'.repeat(full)}
      {half && <span className="star-half">★</span>}
      {'☆'.repeat(empty)}
      {reviewCount != null && (
        <span className="review-count">{reviewCount.toLocaleString()}</span>
      )}
    </span>
  )
}
