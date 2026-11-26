export function formatDuration(seconds: number | null | undefined) {
  if (seconds == null) return '计算中'
  const rounded = Math.max(0, Math.round(seconds))
  const minutes = Math.floor(rounded / 60)
  const remainder = rounded % 60
  return minutes ? `${minutes}分 ${remainder}秒` : `${remainder}秒`
}

type RunStatus = 'queued' | 'running' | 'evaluating' | 'exporting' | 'verifying' | 'completed' | 'failed' | 'cancelled' | 'interrupted'

export interface RunVerdict {
  tone: 'success' | 'info' | 'warning' | 'error'
  title: string
  detail: string
}

/** The one sentence a user should read first when opening a run. */
export function runVerdict(run: { status: RunStatus; epoch: number; epochs: number }): RunVerdict {
  switch (run.status) {
    case 'completed':
      return {
        tone: 'success',
        title: '训练完成，可以注册为候选模型',
        detail: '训练流程已正常结束，候选模型使用 best.pt；注册后需要经过模型门禁才能发布。',
      }
    case 'failed':
      return {
        tone: 'error',
        title: '训练失败，需要处理',
        detail: '在「概览」里查看失败原因和建议的恢复方式，历史产物仍然保留。',
      }
    case 'interrupted':
      return {
        tone: 'warning',
        title: '训练被中断',
        detail: `已完成的轮次和产物仍然保留，停在第 ${run.epochs > 0 ? Math.min(run.epoch, run.epochs) : run.epoch}/${run.epochs} 轮；下一步见下方「训练中断恢复」。`,
      }
    case 'cancelled':
      return {
        tone: 'warning',
        title: '训练已取消',
        detail: '运行记录和已有产物保留，可参考本次配置重新发起。',
      }
    case 'queued':
      return {
        tone: 'info',
        title: '排队等待开始',
        detail: '前面的任务结束后会自动开始，不需要留在这个页面等待。',
      }
    default:
      return {
        tone: 'info',
        title: '训练进行中',
        detail: '进度会自动刷新；可以离开页面，训练会在后台继续。',
      }
  }
}

export function epochProgressText(status: RunStatus, epoch: number, totalEpochs: number): string {
  const current = totalEpochs > 0 ? Math.min(epoch, totalEpochs) : epoch
  const progress = `${current} / ${totalEpochs}`
  return status === 'completed' && current < totalEpochs ? `${progress}（已提前停止）` : progress
}

export function timingText(
  status: RunStatus,
  seconds: number | null | undefined,
  kind: 'epoch' | 'eta',
): string {
  if (seconds != null) return formatDuration(seconds)
  if (status === 'completed') return kind === 'eta' ? '已完成' : '--'
  if (status === 'failed' || status === 'cancelled' || status === 'interrupted') return '已结束'
  return '计算中'
}

export function metricText(value: number | null | undefined) {
  return value == null ? '待生成' : value.toFixed(4)
}

export function earlyStopSummary(completion: { requested_epochs: number; completed_epochs: number | null; best_epoch: number | null; stopped_early: boolean | null } | undefined, patience: number | undefined) {
  if (!completion) return '历史运行未记录提前停止详情。'
  if (completion.stopped_early && completion.completed_epochs != null && completion.best_epoch != null && patience != null) {
    return `最佳轮次 ${completion.best_epoch}，连续 ${patience} 轮未改善，于第 ${completion.completed_epochs} 轮提前停止。训练正常完成，候选模型使用 best.pt。`
  }
  if (completion.completed_epochs != null) return `已完成 ${completion.completed_epochs} / ${completion.requested_epochs} 轮，候选模型使用 best.pt。`
  return '完成轮次尚未记录。'
}

const labels: Record<string, string> = {
  best_pt: '最佳权重 best.pt', last_pt: '最终权重 last.pt', results: '训练结果总览',
  results_csv: '逐轮指标 CSV', runner_log: '完整运行日志', run_manifest: '训练清单',
  confusion_matrix: '混淆矩阵', confusion_matrix_normalized: '归一化混淆矩阵',
  PR_curve: '精确率-召回率曲线', P_curve: '精确率曲线', R_curve: '召回率曲线', F1_curve: 'F1 分数曲线',
  val_batch0_pred: '验证集预测样例', val_batch0_labels: '验证集标注样例',
}

export function artifactLabel(key: string) {
  return labels[key] ?? key.replaceAll('_', ' ')
}
