import type { TaskClassExampleShape } from '../../api'
import { boxRect, polygonAttribute } from './classExamplePresentation'

export function ClassExampleOverlay({
  shapes,
  color = '#e5484d',
  className,
}: {
  shapes: TaskClassExampleShape[]
  color?: string
  className?: string
}) {
  if (!shapes.length) return null
  return <svg
    className={`class-example-overlay${className ? ` ${className}` : ''}`}
    viewBox="0 0 1 1"
    preserveAspectRatio="none"
    aria-hidden="true"
  >
    {shapes.map((shape, index) => shape.shape_type === 'box'
      ? (() => {
        const rect = boxRect(shape.points)
        return <rect
          key={index}
          x={rect.x}
          y={rect.y}
          width={rect.width}
          height={rect.height}
          fill={color}
          fillOpacity={0.18}
          stroke={color}
          strokeWidth={2}
          vectorEffect="non-scaling-stroke"
        />
      })()
      : <polygon
        key={index}
        points={polygonAttribute(shape.points)}
        fill={color}
        fillOpacity={0.18}
        stroke={color}
        strokeWidth={2}
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />)}
  </svg>
}
