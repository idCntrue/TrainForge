import { describe, expect, it } from 'vitest'

import { navigationGroups, navigationLabels, navigationMenuItemsForRole } from './navigation'

describe('navigation information architecture', () => {
  it('orders pages by the beginner workflow', () => {
    expect(navigationGroups.map((group) => group.label)).toEqual([
      '数据准备',
      '模型开发',
      '系统管理',
    ])
    expect(navigationGroups.flatMap((group) => group.items.map((item) => item.key))).toEqual([
      'tasks', 'videos', 'review', 'annotation', 'datasets', 'hard-examples',
      'training', 'models', 'evaluation', 'inference', 'report',
      'ai', 'system',
    ])
  })

  it('keeps help out of the workflow groups and puts it last', () => {
    const keys = navigationMenuItemsForRole('super_admin').flatMap((entry) => {
      if (!entry || entry.type === 'divider') return []
      if ('children' in entry) return (entry.children ?? []).map((child) => child?.key)
      return [entry.key]
    })
    expect(keys.at(-1)).toBe('help')
    expect(navigationGroups.flatMap((group) => group.items.map((item) => item.key))).not.toContain('help')
  })

  it('only shows user management to super admins, inside 系统管理', () => {
    const operationsKeys = (role?: string) =>
      navigationMenuItemsForRole(role)
        .flatMap((entry) => (entry && 'children' in entry ? entry.children ?? [] : []))
        .filter((child) => child && 'key' in child && String(child.key).match(/^(ai|system|users)$/))
        .map((child) => child?.key)

    expect(operationsKeys('super_admin')).toEqual(['ai', 'system', 'users'])
    expect(operationsKeys('member')).toEqual(['ai', 'system'])
  })

  it('uses user-facing names that describe the real page responsibility', () => {
    expect(navigationLabels.dashboard).toBe('工作台')
    expect(navigationLabels.videos).toBe('数据导入')
    expect(navigationLabels.help).toBe('帮助中心')
  })
})
