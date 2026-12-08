// Memoria di un dispositivo disegnata come i telaini di un'arnia: dieci, pieni in proporzione.
const FRAMES = 10

export function Meter({ value, label }: { value: number; label: string }) {
  const filled = Math.max(0, Math.min(1, value)) * FRAMES
  return (
    <div className="frames" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)}>
      {Array.from({ length: FRAMES }, (_, i) => (
        <span key={i} className="frame">
          <span className="comb" style={{ transform: `scaleY(${Math.max(0, Math.min(1, filled - i))})` }} />
        </span>
      ))}
    </div>
  )
}
