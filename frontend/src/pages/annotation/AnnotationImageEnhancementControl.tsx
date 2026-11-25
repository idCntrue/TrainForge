import { Alert, Button, Popover, Segmented, Slider, Space } from 'antd'
import { Eye, RotateCcw, SunMedium } from 'lucide-react'

import {
  isDefaultAnnotationImageEnhancement,
  type AnnotationImageEnhancement,
  type AnnotationImageEnhancementPreset,
} from './annotationImageEnhancement'

export interface AnnotationImageEnhancementControlProps {
  preset: AnnotationImageEnhancementPreset
  value: Readonly<AnnotationImageEnhancement>
  disabled: boolean
  compact?: boolean
  onPresetChange: (preset: AnnotationImageEnhancementPreset) => void
  onValueChange: (value: AnnotationImageEnhancement) => void
  onReset: () => void
  onPreviewOriginalChange: (previewing: boolean) => void
}

const presetOptions = [
  { label: '原图', value: 'original' },
  { label: '背光提亮', value: 'backlight' },
  { label: '暗部增强', value: 'shadows' },
  { label: '自定义', value: 'custom' },
]

export function AnnotationImageEnhancementPanel(props: AnnotationImageEnhancementControlProps) {
  const update = (field: keyof AnnotationImageEnhancement, next: number) => {
    props.onValueChange({ ...props.value, [field]: next })
  }
  const stopPreview = () => props.onPreviewOriginalChange(false)

  return <div className="annotation-enhancement-panel">
    <div className="annotation-enhancement-heading">
      <div>
        <strong>标注显示增强</strong>
        <span>用于观察背光或欠曝区域的边界</span>
      </div>
      <Button size="small" icon={<RotateCcw size={13} />} disabled={props.disabled || isDefaultAnnotationImageEnhancement(props.value)} onClick={props.onReset}>重置</Button>
    </div>

    <Segmented
      block
      disabled={props.disabled}
      value={props.preset}
      options={presetOptions}
      onChange={(value) => props.onPresetChange(value as AnnotationImageEnhancementPreset)}
    />

    <div className="annotation-enhancement-fields">
      <EnhancementSlider label="亮度" value={props.value.brightness} minimum={50} maximum={200} suffix="%" disabled={props.disabled} onChange={(value) => update('brightness', value)} />
      <EnhancementSlider label="对比度" value={props.value.contrast} minimum={50} maximum={200} suffix="%" disabled={props.disabled} onChange={(value) => update('contrast', value)} />
      <EnhancementSlider label="Gamma" value={props.value.gamma} minimum={0.35} maximum={2} step={0.05} disabled={props.disabled} onChange={(value) => update('gamma', value)} />
    </div>

    <Space className="annotation-enhancement-actions">
      <Button
        block
        icon={<Eye size={14} />}
        disabled={props.disabled}
        onPointerDown={() => props.onPreviewOriginalChange(true)}
        onPointerUp={stopPreview}
        onPointerCancel={stopPreview}
        onPointerLeave={stopPreview}
        onKeyDown={(event) => {
          if (event.key === ' ' || event.key === 'Enter') props.onPreviewOriginalChange(true)
        }}
        onKeyUp={stopPreview}
        onBlur={stopPreview}
      >
        按住查看原图
      </Button>
    </Space>

    <Alert
      className="annotation-enhancement-notice"
      type="info"
      showIcon
      message="仅影响标注页面显示"
      description="不修改原图、标注和导出数据；训练、导出及 SAM2 仍使用原始图片。"
    />
  </div>
}

function EnhancementSlider({
  label,
  value,
  minimum,
  maximum,
  step = 1,
  suffix = '',
  disabled,
  onChange,
}: {
  label: string
  value: number
  minimum: number
  maximum: number
  step?: number
  suffix?: string
  disabled: boolean
  onChange: (value: number) => void
}) {
  return <div className="annotation-enhancement-field">
    <div><label>{label}</label><output>{Number.isInteger(value) ? value : value.toFixed(2)}{suffix}</output></div>
    <Slider min={minimum} max={maximum} step={step} value={value} disabled={disabled} onChange={onChange} />
  </div>
}

export default function AnnotationImageEnhancementControl(props: AnnotationImageEnhancementControlProps) {
  const active = !isDefaultAnnotationImageEnhancement(props.value)
  const button = <Button
    disabled={props.disabled}
    type={active ? 'primary' : 'default'}
    icon={<SunMedium size={16} />}
    aria-label="显示增强"
    title="图像显示增强（只影响看图的亮度对比度，不改原图）"
  >
    {props.compact ? undefined : <>显示增强{active ? ' · 已开启' : ''}</>}
  </Button>
  return <Popover
    trigger="click"
    placement="bottomRight"
    content={<AnnotationImageEnhancementPanel {...props} />}
  >
    {button}
  </Popover>
}
