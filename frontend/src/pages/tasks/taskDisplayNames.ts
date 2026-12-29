export type TaskDisplayNameRow = {
  classId: number
  className: string
  displayName: string
}

export function taskDisplayNameRows(classes: string[], displayNames: Record<string, string>): TaskDisplayNameRow[] {
  return classes.map((className, classId) => ({
    classId,
    className,
    displayName: displayNames[className] ?? '',
  }))
}

export function buildDisplayNamePayload(rows: TaskDisplayNameRow[]) {
  return Object.fromEntries(
    rows
      .map((row) => [row.className, row.displayName.trim()] as const)
      .filter(([, displayName]) => Boolean(displayName)),
  )
}


export type AppendedClass = { name: string; display_name?: string }

export const appendClassNotice = '新 Class ID 将接在现有类别之后，已有类别和 Class ID 不变。'
export const appendDatasetNotice = '已发布的数据集版本不会变化。要用新类别训练，请先标注新类别样本并发布新的数据集版本。'
export const appendModelNotice = '已训练的旧模型不认识新类别，需要重新训练并发布新模型。'

export function addAppendClassRow(rows: AppendedClass[]): AppendedClass[] {
  return [...rows, { name: '', display_name: '' }]
}

export function removeAppendClassRow(rows: AppendedClass[], index: number): AppendedClass[] {
  return rows.filter((_, rowIndex) => rowIndex !== index)
}

export function validateAppendClasses(rows: AppendedClass[], existing: string[]): string | null {
  const normalized = (name: string) => name.trim().toLowerCase().replace(/ß/g, 'ss').replace(/ς/g, 'σ')
  const seen = new Set(existing.map(normalized))
  for (const [index, row] of rows.entries()) {
    const name = (row.name ?? '').trim()
    if (!name) return `第 ${index + 1} 行英文标识不能为空`
    const key = normalized(name)
    if (seen.has(key)) return `类别标识「${name}」重复`
    seen.add(key)
  }
  return null
}

export function buildTaskUpdatePayload(rows: TaskDisplayNameRow[], displayName: string, additions: AppendedClass[], currentType?: 'detect' | 'segment', selectedType?: 'detect' | 'segment') {
  return {
    class_display_names: buildDisplayNamePayload(rows),
    display_name: displayName.trim(),
    ...(selectedType && selectedType !== currentType ? { task_type: selectedType } : {}),
    append_classes: additions.map(({ name, display_name }) => ({
      name: name.trim(),
      ...((display_name ?? '').trim() ? { display_name: display_name!.trim() } : {}),
    })),
  }
}
