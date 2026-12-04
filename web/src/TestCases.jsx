import React, { useEffect, useMemo, useState } from 'react'
import {
  Archive, ArrowLeft, Check, Download, FileSpreadsheet, Link2, Plus,
  RefreshCw, Save, Search, Sparkles, Trash2, Upload, X
} from 'lucide-react'

async function api(path, options = {}) {
  const response = await fetch(path, { cache: 'no-store', ...options })
  const type = response.headers.get('content-type') || ''
  const data = type.includes('application/json') ? await response.json() : await response.blob()
  if (!response.ok) throw new Error(data.detail || data.error || '请求失败')
  return data
}

const statusLabel = { ready: '可使用', draft: '草稿', archived: '已归档' }
const roleLabel = {
  query: '主输入 / query', expected_answer: 'GT / 标准答案', test_goal: '预期目标',
  reference: 'Judge 参考', category: '分类', difficulty: '难度'
}

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url; link.download = filename; link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function CaseSetModal({ onClose, onCreated }) {
  const [method, setMethod] = useState('upload')
  const [name, setName] = useState('')
  const [file, setFile] = useState(null)
  const [sheets, setSheets] = useState([])
  const [selectedSheets, setSelectedSheets] = useState([])
  const [headerRow, setHeaderRow] = useState(1)
  const [requirements, setRequirements] = useState('')
  const [count, setCount] = useState(20)
  const [documents, setDocuments] = useState([])
  const [configs, setConfigs] = useState([])
  const [configId, setConfigId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { api('/api/model-configs?purpose=test_case_generation').then(x => { setConfigs(x.items); setConfigId(x.items[0]?.id || '') }).catch(() => {}) }, [])
  const chooseFile = async value => {
    setFile(value); setSheets([]); setSelectedSheets([])
    if (!name && value) setName(value.name.replace(/\.[^.]+$/, ''))
    if (value?.name.toLowerCase().endsWith('.xlsx')) {
      try {
        const form = new FormData(); form.append('source', value)
        const result = await api('/api/datasets/inspect', { method: 'POST', body: form })
        setSheets(result.sheets); setSelectedSheets(result.sheets.slice(0, 1))
      } catch (e) { setError(e.message) }
    }
  }
  const submit = async () => {
    setBusy(true); setError('')
    try {
      const form = new FormData()
      if (method === 'upload') {
        if (!file) throw new Error('请先选择测试用例文件')
        if (sheets.length && !selectedSheets.length) throw new Error('请至少选择一个工作表')
        form.append('source', file); form.append('name', name)
        form.append('header_row', String(headerRow)); form.append('sheets_json', JSON.stringify(selectedSheets))
        await api('/api/test-case-sets/import', { method: 'POST', body: form })
      } else {
        if (!name.trim() || !requirements.trim()) throw new Error('请填写用例集名称和生成要求')
        form.append('name', name); form.append('requirements', requirements)
        form.append('count', String(count)); form.append('api_config_id', configId)
        documents.forEach(document => form.append('documents', document))
        await api('/api/test-case-sets/generate', { method: 'POST', body: form })
      }
      onCreated(); onClose()
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  return <div className="modal-backdrop"><div className="modal large case-create-modal">
    <div className="modal-head"><div><small>NEW TEST CASE SET</small><h2>新建测试用例集</h2></div><button onClick={onClose}><X /></button></div>
    <div className="case-method-switch"><button className={method==='upload'?'active':''} onClick={()=>setMethod('upload')}><Upload/><span><b>上传表格</b><small>识别 query、GT 和其他表头</small></span></button><button className={method==='generate'?'active':''} onClick={()=>setMethod('generate')}><Sparkles/><span><b>根据要求生成</b><small>从文字和文档生成测试用例</small></span></button></div>
    <div className="modal-body">{method === 'upload' ? <>
      <label className="field">用例集名称<input value={name} onChange={e=>setName(e.target.value)} placeholder="例如：智能客服退款规则测试集" /></label>
      <label className="dropzone"><Upload size={28}/><b>{file?.name || '选择测试用例文件'}</b><small>Excel / CSV / JSON / JSONL</small><input type="file" accept=".xlsx,.csv,.json,.jsonl" onChange={e=>chooseFile(e.target.files[0])}/></label>
      <div className="form-grid upload-options">{sheets.length>0&&<label>待导入工作表（可多选）<select multiple value={selectedSheets} onChange={e=>setSelectedSheets([...e.target.selectedOptions].map(x=>x.value))}>{sheets.map(x=><option key={x}>{x}</option>)}</select><small>所选工作表需要使用相同表头。</small></label>}<label>表头行号<input type="number" min="1" max="100" value={headerRow} onChange={e=>setHeaderRow(Number(e.target.value))}/></label></div>
      <div className="field-recognition-note"><Check/><div><b>系统会自动识别字段用途</b><p>优先识别 query / input、GT、测试目标、参考资料、分类和难度；导入后可以人工调整。</p></div></div>
    </> : <div className="case-generate-grid"><section>
      <label className="field">用例集名称<input value={name} onChange={e=>setName(e.target.value)} placeholder="例如：智能客服退款规则测试集" /></label>
      <label className="field">测试要求<textarea rows="9" value={requirements} onChange={e=>setRequirements(e.target.value)} placeholder="说明需要覆盖的业务规则、正常/边界/异常场景比例以及输出要求…" /></label>
      <label className="field">补充要求文档<input type="file" multiple accept=".txt,.md,.docx,.pdf,.xlsx,.csv,.json,.jsonl" onChange={e=>setDocuments([...e.target.files])}/><small>{documents.length ? `已选择 ${documents.length} 份文档` : '可选；支持 TXT、Markdown、Word、PDF 和表格等'}</small></label>
    </section><aside className="panel case-generation-config"><label>生成数量<input type="number" min="1" max="100" value={count} onChange={e=>setCount(Number(e.target.value))}/></label><label>模型配置<select value={configId} onChange={e=>setConfigId(e.target.value)}><option value="">演示模式（生成占位用例）</option>{configs.map(x=><option value={x.id} key={x.id}>{x.name}{x.defaults?.includes('test_case_generation')?'（默认）':''}</option>)}</select></label><p>生成结果保存为草稿，检查、修改并标记“可使用”后再绑定批次。</p></aside></div>}
      {error&&<div className="alert error">{error}</div>}
    </div><div className="modal-foot"><button className="ghost" onClick={onClose}>取消</button><span>{method==='upload'?'导入后可确认字段映射':'生成后可在线检查和修改'}</span><button className="primary" onClick={submit} disabled={busy}>{busy?'处理中…':method==='upload'?'导入用例集':'开始生成'}</button></div>
  </div></div>
}

function CaseSetDetail({ id, onBack, onCreateBatch }) {
  const [item, setItem] = useState(null)
  const [rows, setRows] = useState([])
  const [checked, setChecked] = useState(new Set())
  const [query, setQuery] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [showBind, setShowBind] = useState(false)
  const [batches, setBatches] = useState([])
  const [batchId, setBatchId] = useState('')
  const load = async () => { try { const result=await api(`/api/test-case-sets/${id}`); setItem(result); setRows(result.rows) } catch(e){setMessage(e.message)} }
  useEffect(()=>{load()},[id])
  const visible = useMemo(() => rows.map((row,index)=>({row,index})).filter(({row})=>!query||JSON.stringify(row).toLowerCase().includes(query.toLowerCase())),[rows,query])
  if (!item) return <div className="loading page-loading">正在读取测试用例集…</div>
  const updateCell = (index, field, value) => setRows(current => current.map((row,i)=>i===index?{...row,[field]:value}:row))
  const save = async (status=item.status) => { setBusy(true);setMessage('');try{const result=await api(`/api/test-case-sets/${id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({rows,name:item.name,field_map:item.field_map,status})});setItem(result);setRows(result.rows);setMessage('修改已保存并生成新版本')}catch(e){setMessage(e.message)}finally{setBusy(false)} }
  const remove = () => { if(!checked.size)return; setRows(current=>current.filter((_,index)=>!checked.has(index)));setChecked(new Set());setMessage('已从当前草稿移除所选用例，请保存修改') }
  const add = () => { setRows(current=>[...current,Object.fromEntries(item.fields.map(field=>[field,'']))]);setMessage('已在末尾新增空白用例') }
  const exportRows = async format => { try{const indices=checked.size?[...checked]:null;const blob=await api(`/api/test-case-sets/${id}/export`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({format,indices})});saveBlob(blob,`${item.name}.${format}`)}catch(e){setMessage(e.message)} }
  const openBind = async () => { try{const result=await api('/api/batches?include_archived=false');setBatches(result.items.filter(x=>!item.bindings.some(binding=>binding.id===x.id)));setBatchId(result.items.find(x=>!item.bindings.some(binding=>binding.id===x.id))?.id||'');setShowBind(true)}catch(e){setMessage(e.message)} }
  const bindExisting = async () => { if(!batchId)return;setBusy(true);try{const result=await api(`/api/test-case-sets/${id}/bind/${batchId}`,{method:'POST'});setMessage(result.note);setShowBind(false);await load()}catch(e){setMessage(e.message)}finally{setBusy(false)} }
  const toggleAll = event => setChecked(event.target.checked?new Set(visible.map(x=>x.index)):new Set())
  return <><button className="back" onClick={onBack}><ArrowLeft size={17}/>返回测试用例</button>
    <div className="detail-head"><div><div className="title-meta"><span className={`pill ${item.status==='ready'?'green':item.status==='draft'?'amber':'gray'}`}>{statusLabel[item.status]}</span><span>CASESET-{id.slice(0,8).toUpperCase()}</span></div><h1>{item.name}</h1><p>{item.source==='ai'?'根据测试要求生成，可继续人工校对。':'由表格导入，字段用途已自动识别。'}</p></div><div className="actions"><button className="ghost" onClick={openBind}><Link2 size={17}/>绑定已有批次</button><button className="ghost" onClick={()=>onCreateBatch(id)}><Plus size={17}/>新建评测批次</button><div className="export-menu"><button className="ghost" onClick={()=>exportRows('xlsx')}><Download size={17}/>导出 Excel</button><button className="ghost compact" onClick={()=>exportRows('csv')}>CSV</button><button className="ghost compact" onClick={()=>exportRows('jsonl')}>JSONL</button></div><button className="primary" onClick={()=>save()} disabled={busy}><Save size={17}/>{busy?'保存中…':'保存修改'}</button></div></div>
    {message&&<div className="alert">{message}</div>}
    <div className="detail-stats panel case-stats"><div><span>测试用例</span><b>{rows.length}</b><small>当前版本 v{item.version}</small></div><div><span>字段</span><b>{item.fields.length}</b><small>{item.fields.slice(0,4).join('、')}</small></div><div><span>绑定批次</span><b>{item.bindings.length}</b><small>批次使用独立快照</small></div><div><span>来源</span><b>{item.source==='ai'?'AI 生成':'上传导入'}</b><small>{item.filename||'文字 / 文档要求'}</small></div></div>
    <section className="panel field-map-panel"><div className="section-title"><div><small>FIELD MAPPING</small><h2>字段用途</h2></div><button className={item.status==='ready'?'ghost':'primary'} onClick={()=>save(item.status==='ready'?'draft':'ready')}>{item.status==='ready'?'标记为草稿':'确认可使用'}</button></div><div className="case-field-map">{Object.entries(roleLabel).map(([role,label])=><label key={role}>{label}<select value={item.field_map?.[role]||''} onChange={e=>setItem({...item,field_map:{...item.field_map,[role]:e.target.value}})}><option value="">未指定</option>{item.fields.map(field=><option key={field}>{field}</option>)}</select></label>)}</div></section>
    <section className="panel table-toolbar case-table-toolbar"><label><Search size={17}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="搜索 query、GT、目标或标签"/></label><span>{checked.size?`已选择 ${checked.size} 条`:`共 ${visible.length} 条`}</span><button className="ghost" onClick={add}><Plus size={16}/>新增用例</button><button className="ghost danger-text" onClick={remove} disabled={!checked.size}><Trash2 size={16}/>删除</button></section>
    <section className="panel case-editor-wrap"><table className="case-editor"><thead><tr><th><input type="checkbox" checked={visible.length>0&&visible.every(x=>checked.has(x.index))} onChange={toggleAll}/></th><th>#</th>{item.fields.map(field=><th key={field}><b>{field}</b><small>{Object.entries(item.field_map||{}).find(([,value])=>value===field)?.[0]||'普通字段'}</small></th>)}</tr></thead><tbody>{visible.slice(0,300).map(({row,index})=><tr key={index}><td><input type="checkbox" checked={checked.has(index)} onChange={()=>setChecked(current=>{const next=new Set(current);next.has(index)?next.delete(index):next.add(index);return next})}/></td><td>{index+1}</td>{item.fields.map(field=><td key={field}><textarea value={typeof row[field]==='object'?JSON.stringify(row[field],null,2):(row[field]??'')} onChange={e=>updateCell(index,field,e.target.value)}/></td>)}</tr>)}</tbody></table>{visible.length>300&&<p className="muted case-limit">当前页面显示前 300 条；搜索、保存和导出仍针对完整用例集。</p>}</section>
    {showBind&&<div className="modal-backdrop"><div className="modal"><div className="modal-head"><div><small>BIND EXISTING BATCH</small><h2>绑定已有评测批次</h2></div><button onClick={()=>setShowBind(false)}><X/></button></div><div className="modal-body"><p className="muted">绑定只建立追溯关系，不会替换已有批次已经冻结的输入。若要直接使用当前 GT、目标和参考字段，请选择“新建评测批次”。</p><label className="field">评测批次<select value={batchId} onChange={e=>setBatchId(e.target.value)}><option value="">请选择</option>{batches.map(batch=><option value={batch.id} key={batch.id}>{batch.name} · {batch.status}</option>)}</select></label>{!batches.length&&<div className="alert">没有可绑定的现有批次。</div>}</div><div className="modal-foot"><button className="ghost" onClick={()=>setShowBind(false)}>取消</button><span>历史输入快照保持不变</span><button className="primary" onClick={bindExisting} disabled={!batchId||busy}>{busy?'绑定中…':'确认绑定'}</button></div></div></div>}
  </>
}

export default function TestCasesPage({ onCreateBatch }) {
  const [items, setItems] = useState([])
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('all')
  const [selectedId, setSelectedId] = useState('')
  const [showCreate, setShowCreate] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const load = async () => { setLoading(true);try{const result=await api('/api/test-case-sets?include_archived=true');setItems(result.items);setError('')}catch(e){setError(e.message)}finally{setLoading(false)} }
  useEffect(()=>{load()},[])
  const shown = items.filter(item => (filter==='all'||item.status===filter)&&(!query||`${item.name} ${item.fields.join(' ')}`.toLowerCase().includes(query.toLowerCase())))
  if (selectedId) return <CaseSetDetail id={selectedId} onBack={()=>{setSelectedId('');load()}} onCreateBatch={onCreateBatch}/>
  return <><div className="page-head"><div><small>TEST CASE LIBRARY</small><h1>测试用例</h1><p>将输入、GT、目标和参考资料整理成可复用、可追溯的用例集。</p></div><button className="primary" onClick={()=>setShowCreate(true)}><Plus size={18}/>新建用例集</button></div>
    <div className="metrics"><article className="metric blue"><span>用例集</span><strong>{items.length}</strong><small>{items.filter(x=>x.status==='ready').length} 个可使用</small></article><article className="metric cyan"><span>测试用例</span><strong>{items.reduce((sum,x)=>sum+x.count,0)}</strong><small>跨用例集统一管理</small></article><article className="metric green"><span>已绑定批次</span><strong>{items.reduce((sum,x)=>sum+x.bound_batches,0)}</strong><small>批次使用冻结快照</small></article><article className="metric amber"><span>待确认草稿</span><strong>{items.filter(x=>x.status==='draft').length}</strong><small>检查后标记为可使用</small></article></div>
    <section className="panel toolbar"><label><Search size={18}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="搜索用例集名称或字段"/></label><div className="chips">{[['all','全部'],['ready','可使用'],['draft','草稿'],['archived','已归档']].map(([id,label])=><button className={filter===id?'active':''} onClick={()=>setFilter(id)} key={id}>{label}</button>)}</div><button className="ghost" onClick={load}><RefreshCw className={loading?'spin':''} size={16}/>刷新</button></section>
    {error&&<div className="alert error">{error}</div>}
    <section className="panel case-library-table"><div className="case-library-row head"><span>用例集</span><span>来源</span><span>用例数</span><span>字段结构</span><span>绑定批次</span><span>状态</span><span>最近更新</span></div>{shown.map(item=><button className="case-library-row body" key={item.id} onClick={()=>setSelectedId(item.id)}><span className="case-library-name">{item.source==='ai'?<Sparkles/>:<FileSpreadsheet/>}<span><b>{item.name}</b><small>v{item.version} · {item.filename||'文字 / 文档要求'}</small></span></span><span>{item.source==='ai'?'AI 生成':'上传导入'}</span><span><b>{item.count}</b></span><span className="case-field-chips">{item.fields.slice(0,4).map(x=><i key={x}>{x}</i>)}</span><span>{item.bound_batches}</span><span><i className={`pill ${item.status==='ready'?'green':item.status==='draft'?'amber':'gray'}`}>{statusLabel[item.status]}</i></span><span>{new Date(item.updated*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'})}</span></button>)}{!loading&&!shown.length&&<div className="empty case-empty"><span><FileSpreadsheet/></span><h3>暂无测试用例集</h3><p>上传已有表格，或根据业务要求生成第一批测试用例。</p></div>}</section>
    {showCreate&&<CaseSetModal onClose={()=>setShowCreate(false)} onCreated={load}/>}</>
}
