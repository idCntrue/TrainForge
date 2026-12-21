import { Fragment, useMemo, useRef, useState, type ReactNode } from 'react'
import { Input } from 'antd'
import { ArrowUp, BookOpen, ChevronDown, Search } from 'lucide-react'

import { helpChapters, searchHelpHits } from './helpContent'
import './helpCenter.css'

function Highlight({ text, query }: { text: string; query: string }) {
  const keyword = query.trim()
  if (!keyword) return <>{text}</>
  const lower = text.toLocaleLowerCase()
  const needle = keyword.toLocaleLowerCase()
  const parts: ReactNode[] = []
  let cursor = 0
  let index = lower.indexOf(needle)
  let key = 0
  while (index !== -1) {
    if (index > cursor) parts.push(<Fragment key={key++}>{text.slice(cursor, index)}</Fragment>)
    parts.push(<mark key={key++}>{text.slice(index, index + keyword.length)}</mark>)
    cursor = index + keyword.length
    index = lower.indexOf(needle, cursor)
  }
  if (cursor < text.length) parts.push(<Fragment key={key++}>{text.slice(cursor)}</Fragment>)
  return parts.length ? <>{parts}</> : <>{text}</>
}

const groups = [
  { title: '入门与账号', ids: ['quick-start', 'account-session', 'ai-connections'] },
  { title: '工作流程', ids: ['workflow', 'native-annotation', 'pages', 'models', 'data'] },
  { title: '参考与支持', ids: ['troubleshooting', 'deployment', 'training-quality', 'glossary'] },
]

export default function HelpCenterPage() {
  const [query, setQuery] = useState('')
  const [activeId, setActiveId] = useState(helpChapters[0].id)
  const [navOpen, setNavOpen] = useState(false)
  const documentRef = useRef<HTMLElement>(null)
  const hits = useMemo(() => searchHelpHits(query), [query])
  const active = hits.find((hit) => hit.chapter.id === activeId) ?? hits[0]
  const sections = active ? (active.matchedSections.length ? active.matchedSections : active.chapter.sections) : []
  const searching = query.trim().length > 0

  const selectChapter = (id: string) => {
    setActiveId(id)
    setNavOpen(false)
    documentRef.current?.scrollTo({ top: 0 })
  }
  const goToSection = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  const goToTop = () => {
    if (window.matchMedia('(min-width: 768px)').matches) documentRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
    else documentRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return <div className="help-center">
    <aside className="help-sidebar">
      <div className="help-sidebar-intro"><span className="help-brand-icon"><BookOpen size={19} /></span><div><span className="help-eyebrow">TRAINFORGE GUIDE</span><h1>帮助中心</h1></div></div>
      <p className="help-sidebar-description">从准备数据到交付模型，找到下一步的操作方法。</p>
      <Input aria-label="搜索帮助内容" allowClear prefix={<Search size={15} />} placeholder="搜索操作、问题或术语" value={query} onChange={(event) => setQuery(event.target.value)} />
      <button type="button" className="help-nav-toggle" aria-expanded={navOpen} onClick={() => setNavOpen(!navOpen)}>主题目录 <span>{active?.chapter.title ?? '无搜索结果'} <ChevronDown size={16} /></span></button>
      <nav className={`help-nav${navOpen ? ' is-open' : ''}`} aria-label="帮助主题">
        {groups.map((group) => {
          const entries = hits.filter((hit) => group.ids.includes(hit.chapter.id))
          if (!entries.length) return null
          return <div className="help-nav-group" key={group.title}><strong>{group.title}</strong>{entries.map((hit) => <button type="button" className={hit.chapter.id === active?.chapter.id ? 'active' : ''} aria-current={hit.chapter.id === active?.chapter.id ? 'page' : undefined} key={hit.chapter.id} onClick={() => selectChapter(hit.chapter.id)}>
            <span><Highlight text={hit.chapter.title} query={query} /></span>
            {searching && hit.matchedSections.length > 0 && <small>{hit.matchedSections.map((section) => section.title).join(' · ')}</small>}
          </button>)}</div>
        })}
        {hits.length === 0 && <p>没有找到相关内容，请尝试更短的关键词。</p>}
      </nav>
    </aside>
    <main className="help-document" ref={documentRef}>
      {active ? <div className="help-document-inner">
        <div className="help-breadcrumb">帮助中心 <span>/</span> {active.chapter.title}</div>
        <header className="help-document-title"><span className="help-document-label">操作指南 <span> / GUIDE</span></span><h2><Highlight text={active.chapter.title} query={query} /></h2><p><Highlight text={active.chapter.summary} query={query} /></p></header>
        <nav className="help-section-links" aria-label="本页目录"><strong>本页目录</strong><div>{sections.map((section, index) => <button type="button" key={section.id} onClick={() => goToSection(section.id)}><span>{String(index + 1).padStart(2, '0')}</span> {section.title}</button>)}</div></nav>
        <div className="help-sections">{sections.map((section, index) => <section id={section.id} key={section.id}><div className="help-section-heading"><span>{String(index + 1).padStart(2, '0')}</span><h2><Highlight text={section.title} query={query} /></h2></div>{section.content.map((paragraph, paragraphIndex) => <p key={paragraphIndex}><Highlight text={paragraph} query={query} /></p>)}</section>)}</div>
        <button type="button" className="help-back-top" onClick={goToTop}><ArrowUp size={15} /> 返回顶部</button>
      </div> : <div className="help-empty"><Search size={28} /><h2>没有找到相关内容</h2><p>试试更短的关键词，或清空搜索查看全部主题。</p></div>}
    </main>
  </div>
}
