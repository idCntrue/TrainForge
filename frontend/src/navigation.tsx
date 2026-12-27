import type { ReactNode } from 'react'
import type { MenuProps } from 'antd'
import { BookOpen, Bot, Box, Boxes, ClipboardCheck, Database, FileText, FlaskConical, FolderArchive, Gauge, PencilRuler, ScanSearch, Server, Upload, Users } from 'lucide-react'

export type ViewKey = 'dashboard' | 'tasks' | 'videos' | 'review' | 'annotation' | 'datasets' | 'training' | 'models' | 'evaluation' | 'inference' | 'hard-examples' | 'report' | 'ai' | 'help' | 'system' | 'users'

const viewKeys: ViewKey[] = ['dashboard', 'tasks', 'videos', 'review', 'annotation', 'datasets', 'training', 'models', 'evaluation', 'inference', 'hard-examples', 'report', 'ai', 'help', 'system', 'users']

export function pathForView(view: ViewKey): string {
  return `/${view}`
}

export function viewFromPath(pathname: string): ViewKey {
  const segment = pathname.split('/').filter(Boolean)[0]
  return viewKeys.includes(segment as ViewKey) ? segment as ViewKey : 'dashboard'
}

export interface NavigationItem {
  key: ViewKey
  label: string
  icon: ReactNode
}

export const navigationLabels: Record<ViewKey, string> = {
  dashboard: '工作台',
  tasks: '任务管理',
  videos: '数据导入',
  review: '数据筛选',
  annotation: '原生标注',
  datasets: '数据集版本',
  training: '训练运行',
  models: '模型中心',
  evaluation: '模型评估',
  inference: '推理工作台',
  'hard-examples': '难例回流',
  report: '交付报告',
  ai: 'AI 接入',
  help: '帮助中心',
  system: '系统状态',
  users: '用户管理',
}

const item = (key: ViewKey, icon: ReactNode): NavigationItem => ({ key, label: navigationLabels[key], icon })

export const dashboardNavigationItem = item('dashboard', <Gauge size={18} />)

export const navigationGroups = [
  {
    key: 'data-preparation',
    label: '数据准备',
    items: [
      item('tasks', <Boxes size={18} />),
      item('videos', <Upload size={18} />),
      item('review', <FolderArchive size={18} />),
      item('annotation', <PencilRuler size={18} />),
      item('datasets', <Database size={18} />),
      item('hard-examples', <ScanSearch size={18} />),
    ],
  },
  {
    key: 'model-development',
    label: '模型开发',
    items: [
      item('training', <FlaskConical size={18} />),
      item('models', <Box size={18} />),
      item('evaluation', <ClipboardCheck size={18} />),
      item('inference', <ScanSearch size={18} />),
      item('report', <FileText size={18} />),
    ],
  },
  {
    // AI 接入、系统状态、用户管理都是对平台本身的配置，不是一次运行过程；叫
    // 「运行管理」会让人以为这里放的是训练/推理的运行时信息。AI 接入放最前，
    // 因为它是成员自己配置、配置完就回业务页用的东西。
    key: 'operations',
    label: '系统管理',
    items: [
      item('ai', <Bot size={18} />),
      item('system', <Server size={18} />),
    ],
  },
]

export const userManagementNavigationItem = item('users', <Users size={18} />)

// 帮助中心不属于任何业务分组：它解释全部页面，放在菜单末尾并用分隔线隔开。
export const helpNavigationItem = item('help', <BookOpen size={18} />)

/** 顶栏展示的分区名：用导航分组而不是页面标题，避免和主区标题重复。 */
export function sectionLabelForView(view: ViewKey): string {
  if (view === 'dashboard') return '总览'
  if (view === 'help') return '帮助中心'
  if (view === 'users') return '系统管理'
  const group = navigationGroups.find((entry) => entry.items.some((item) => item.key === view))
  return group?.label ?? navigationLabels[view]
}

export function navigationMenuItemsForRole(role?: string): MenuProps['items'] {
  const includeUserManagement = role === 'super_admin'
  return [
    { ...dashboardNavigationItem },
    ...navigationGroups.map((group) => ({
      key: group.key,
      type: 'group' as const,
      label: group.label,
      children: [
        ...group.items.map((navigationItem) => ({ ...navigationItem })),
        ...(includeUserManagement && group.key === 'operations'
          ? [{ ...userManagementNavigationItem }]
          : []),
      ],
    })),
    { type: 'divider' as const },
    { ...helpNavigationItem },
  ]
}

export const navigationMenuItems: MenuProps['items'] = navigationMenuItemsForRole('super_admin')
