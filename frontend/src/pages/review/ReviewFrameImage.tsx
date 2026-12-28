import { useState } from 'react'

export function ReviewFrameImage({ src, name }: { src: string; name: string }) {
  const [failedSource, setFailedSource] = useState<string>()
  return failedSource === src
    ? <div className="image-card-img image-card-missing" role="img" aria-label={`${name}: 图片加载失败`}>图片加载失败，请刷新或联系管理员</div>
    : <img alt={name} className="image-card-img" src={src} onError={() => setFailedSource(src)} />
}
