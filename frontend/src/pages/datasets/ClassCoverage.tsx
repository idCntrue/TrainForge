import { useEffect, useState } from 'react'
import { api } from '../../api'
import { Alert } from 'antd'
import type { DatasetClassCoverage } from '../../api'

export function coverageText(value: DatasetClassCoverage['classes'][number]['splits'][string]): string {
  const groups = value.source_group_count == null ? '来源未知' : `${value.source_group_count} 个来源组`
  return value.instance_count === 0 ? `不覆盖（无实例） · ${groups}` : `${value.instance_count} 个实例 / ${value.image_count} 张图片 · ${groups}`
}

export function zeroInstanceCoverageMessage(className: string, weightClasses?: string[] | null): string {
  const key = className.trim().toLowerCase()
  const supported = (weightClasses ?? []).some((name) => name.trim().toLowerCase() === key)
  return supported ? '训练集无实例，续训将沿用基础权重能力' : '训练集无实例，从零训练该类别学不到'
}

export function ClassCoverage({ coverage, selected = [], weightClasses }: { coverage: DatasetClassCoverage; selected?: string[]; weightClasses?: string[] | null }) {
  const missingSelected = selected.filter((name) => !coverage.classes.some((item) => item.class_name === name))
  return <div aria-label="类别覆盖统计">{missingSelected.length > 0 && <Alert type="error" showIcon message={`训练集不覆盖类别：${missingSelected.join('、')}；请补标注后发布新版本或取消选择。`} />}{coverage.classes.map((item) => <section key={item.class_id} style={{ padding: 8, borderBottom: '1px solid #e5eee9' }}>
    <strong style={{ color: selected.includes(item.class_name) && item.splits.train.instance_count === 0 ? '#c53b32' : undefined }}>{item.class_name}</strong>
    {(['train', 'val', 'test'] as const).map((split) => <div key={split}>{split}：{coverage.labels_available?.[split] === false && coverage.split_available[split] ? '标签缺失，统计不完整' : coverageText(item.splits[split])}{!coverage.split_available[split] && '（划分不可用）'}</div>)}
    {item.splits.train.instance_count === 0 && coverage.labels_available?.train !== false && (selected.includes(item.class_name)
      ? <Alert type="warning" showIcon message={zeroInstanceCoverageMessage(item.class_name, weightClasses)} />
      : <Alert type="error" showIcon message="训练集不覆盖该类别" />)}
    {(item.splits.val.instance_count === 0 || item.splits.test.instance_count === 0) && <Alert type="warning" showIcon message="验证/测试集不覆盖该类别" />}
    {item.splits.train.instance_count > 0 && item.splits.train.instance_count < 50 && <Alert type="warning" showIcon message="训练样本较少，请谨慎评估" />}
    {(['val', 'test'] as const).some((split) => item.splits[split].instance_count > 0 && item.splits[split].instance_count < 10) && <Alert type="warning" showIcon message="验证或测试样本少于 10 个，评估证据有限" />}
  </section>)}</div>
}

export function ReleaseCoverage({ releaseId }: { releaseId: string }) {
  const [coverage, setCoverage] = useState<DatasetClassCoverage>()
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    setCoverage(undefined); setError('')
    void api.datasetClassCoverage(releaseId).then((value) => { if (active) setCoverage(value) }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : '覆盖统计加载失败') })
    return () => { active = false }
  }, [releaseId])
  if (error) return <Alert type="error" message={error} />
  return coverage ? <ClassCoverage coverage={coverage} /> : <p>正在加载类别覆盖统计…</p>
}
