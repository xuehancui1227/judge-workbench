import React, { useEffect, useState } from 'react'
import { Check, KeyRound, Plus, RefreshCw, Settings, ShieldCheck, Trash2, X } from 'lucide-react'

async function api(path, options = {}) {
  const response = await fetch(path, { cache: 'no-store', ...options })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.detail || data.error || '请求失败')
  return data
}

const purposes = [
  ['test_case_generation','测试用例生成'], ['plan_generation','评测方案生成'],
  ['natural_language_edit','自然语言修改'], ['plan_trial','小规模试跑'], ['llm_judge','LLM Judge']
]
const initial = {provider:'OpenAI兼容',base_url:'https://api.openai.com/v1',model:'',mode:'json_object',temperature:0,timeout:60,retries:2,concurrency:2,rpm:60,max_chars:60000,max_output_tokens:4000,token_parameter:'max_completion_tokens',input_price:0,output_price:0,mock:false}

function ConfigModal({ item, onClose, onSaved }) {
  const [name,setName]=useState(item?.name||'')
  const [displayName,setDisplayName]=useState(item?.display_name||'')
  const [selected,setSelected]=useState(item?.purposes||['test_case_generation'])
  const [defaults,setDefaults]=useState(item?.defaults||[])
  const [config,setConfig]=useState(item?.config||initial)
  const [apiKey,setApiKey]=useState('')
  const [busy,setBusy]=useState(false),[testing,setTesting]=useState(false),[message,setMessage]=useState('')
  const change=(key,value)=>setConfig({...config,[key]:value})
  const toggle=(value)=>setSelected(values=>values.includes(value)?values.filter(x=>x!==value):[...values,value])
  const toggleDefault=(value)=>setDefaults(values=>values.includes(value)?values.filter(x=>x!==value):[...values,value])
  const payload=()=>({name,display_name:displayName,purposes:selected,defaults:defaults.filter(x=>selected.includes(x)),config,api_key:apiKey})
  const save=async()=>{setBusy(true);setMessage('');try{await api(item?`/api/model-configs/${item.id}`:'/api/model-configs',{method:item?'PUT':'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload())});onSaved();onClose()}catch(e){setMessage(e.message)}finally{setBusy(false)}}
  const probe=async()=>{setTesting(true);setMessage('');try{let result;if(item){result=await api(`/api/model-configs/${item.id}/probe`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:apiKey})})}else{result=await api('/api/connection/probe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api:config,api_key:apiKey})})}setMessage(`${result.status==='ok'||result.status==='mock'?'连接成功':'连接未通过'}：${result.message}`)}catch(e){setMessage(e.message)}finally{setTesting(false)}}
  return <div className="modal-backdrop"><div className="modal large api-config-modal"><div className="modal-head"><div><small>MODEL / API CONFIGURATION</small><h2>{item?'编辑 API 配置':'新增 API 配置'}</h2></div><button onClick={onClose}><X/></button></div><div className="modal-body">
    <div className="form-grid"><label>配置名称<input value={name} onChange={e=>setName(e.target.value)} placeholder="例如 CaseGen · GPT-4.1"/></label><label>模型显示名称<input value={displayName} onChange={e=>setDisplayName(e.target.value)} placeholder="例如 GPT-4.1"/></label><label>API 提供方<input value={config.provider} onChange={e=>change('provider',e.target.value)}/></label><label>Model ID<input value={config.model} onChange={e=>change('model',e.target.value)}/></label><label className="span-two">Base URL<input value={config.base_url} onChange={e=>change('base_url',e.target.value)}/></label><label className="span-two">API Key<input type="password" value={apiKey} onChange={e=>setApiKey(e.target.value)} autoComplete="new-password" placeholder={item?.credential_saved?'留空表示继续使用已保存的 Key':'输入后将加密保存'}/><small>保存后不可查看；本版本暂不做单独权限配置。</small></label></div>
    <div className="field"><span>用途（可多选）</span><div className="purpose-selector">{purposes.map(([id,label])=><button className={selected.includes(id)?'active':''} onClick={()=>toggle(id)} key={id}>{selected.includes(id)&&<Check size={14}/>} {label}</button>)}</div></div>
    <div className="field"><span>默认配置</span><div className="default-selector">{purposes.filter(([id])=>selected.includes(id)).map(([id,label])=><label key={id}><input type="checkbox" checked={defaults.includes(id)} onChange={()=>toggleDefault(id)}/>设为“{label}”默认配置</label>)}</div></div>
    <details className="advanced"><summary><Settings size={17}/>高级配置</summary><div className="form-grid advanced-grid"><label>结构化输出<select value={config.mode} onChange={e=>change('mode',e.target.value)}><option>json_object</option><option>json_schema</option><option>plain</option></select></label><label>Temperature<input type="number" min="0" max="2" step="0.1" value={config.temperature??0} onChange={e=>change('temperature',Number(e.target.value))}/></label><label>单次超时（秒）<input type="number" min="1" max="600" value={config.timeout} onChange={e=>change('timeout',Number(e.target.value))}/></label><label>最大并发<input type="number" min="1" max="16" value={config.concurrency} onChange={e=>change('concurrency',Number(e.target.value))}/></label><label>额外重试次数<input type="number" min="0" max="5" value={config.retries} onChange={e=>change('retries',Number(e.target.value))}/></label><label>每分钟请求上限<input type="number" min="1" max="6000" value={config.rpm} onChange={e=>change('rpm',Number(e.target.value))}/></label><label>单条最大输入字符<input type="number" min="1000" max="500000" value={config.max_chars} onChange={e=>change('max_chars',Number(e.target.value))}/></label><label>最大输出 Token<input type="number" min="256" max="32000" value={config.max_output_tokens} onChange={e=>change('max_output_tokens',Number(e.target.value))}/></label><label>输出长度参数<select value={config.token_parameter} onChange={e=>change('token_parameter',e.target.value)}><option>max_completion_tokens</option><option>max_tokens</option></select></label><label>每百万输入 Token 价格<input type="number" min="0" value={config.input_price} onChange={e=>change('input_price',Number(e.target.value))}/></label><label>每百万输出 Token 价格<input type="number" min="0" value={config.output_price} onChange={e=>change('output_price',Number(e.target.value))}/></label></div></details>
    {message&&<div className="alert">{message}</div>}
  </div><div className="modal-foot"><button className="ghost" onClick={probe} disabled={testing||(!item&&!apiKey&&!config.mock)}><RefreshCw className={testing?'spin':''} size={16}/>{testing?'测试中…':'测试连接'}</button><span>配置保存后可在对应任务中直接选择</span><button className="primary" onClick={save} disabled={busy||!name.trim()||!selected.length}>{busy?'保存中…':'保存配置'}</button></div></div></div>
}

export default function SettingsPage() {
  const [items,setItems]=useState([]),[modal,setModal]=useState(false),[editing,setEditing]=useState(null),[message,setMessage]=useState('')
  const load=async()=>{try{const result=await api('/api/model-configs');setItems(result.items);setMessage('')}catch(e){setMessage(e.message)}}
  useEffect(()=>{load()},[])
  const remove=async item=>{if(!window.confirm(`确认删除 API 配置“${item.name}”？已使用该配置的历史批次不会受影响。`))return;try{await api(`/api/model-configs/${item.id}`,{method:'DELETE'});load()}catch(e){setMessage(e.message)}}
  const test=async item=>{setMessage(`正在测试 ${item.name}…`);try{const result=await api(`/api/model-configs/${item.id}/probe`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});setMessage(`${item.name}：${result.message}`)}catch(e){setMessage(e.message)}}
  return <><div className="page-head"><div><small>WORKSPACE SETTINGS</small><h1>系统设置</h1><p>统一维护模型连接，并按任务用途直接复用。</p></div><button className="primary" onClick={()=>{setEditing(null);setModal(true)}}><Plus size={18}/>新增 API 配置</button></div>
    <div className="settings-tabs"><button className="active">API 配置</button><button disabled>运行默认值【待开发】</button><button disabled>数据存储【待开发】</button></div>
    <div className="config-summary"><div><span>配置数量</span><b>{items.length}</b></div><div><span>用途覆盖</span><b>{new Set(items.flatMap(x=>x.purposes)).size} / 5</b></div><div><span>已保存凭据</span><b>{items.filter(x=>x.credential_saved).length}</b></div><div><span>默认配置</span><b>{items.reduce((sum,x)=>sum+x.defaults.length,0)}</b></div></div>
    {message&&<div className="alert">{message}</div>}
    <section className="panel api-config-section"><div className="api-config-grid">{items.map(item=><article className="api-config-card" key={item.id}><div className="api-config-head"><span>{(item.display_name||item.config.model||'API').slice(0,2).toUpperCase()}</span><div><b>{item.name}</b><small>{item.config.provider} · {item.display_name||item.config.model}</small></div><i className={item.credential_saved?'connected':''}/></div><div className="api-purpose-tags">{item.purposes.map(id=><em key={id}>{purposes.find(x=>x[0]===id)?.[1]||id}{item.defaults.includes(id)?' · 默认':''}</em>)}</div><div className="api-secret"><KeyRound/><span><b>API Key {item.credential_saved?'已加密保存':'未保存'}</b><small>所有访问者均可在任务中使用，但不可查看 Key</small></span></div><div className="api-config-actions"><button className="ghost" onClick={()=>test(item)}><RefreshCw size={15}/>测试连接</button><button className="ghost" onClick={()=>{setEditing(item);setModal(true)}}>编辑</button><button className="icon plain danger-text" onClick={()=>remove(item)}><Trash2 size={17}/></button></div></article>)}</div>{!items.length&&<div className="empty"><span><KeyRound/></span><h3>还没有 API 配置</h3><p>新增配置后，测试用例生成、方案生成和 LLM Judge 可以直接复用。</p></div>}</section>
    <div className="content-grid settings-notes"><section className="panel card wide"><div className="section-title"><div><small>SECURITY</small><h2>凭据安全</h2></div><ShieldCheck/></div><div className="definition"><div><span>访问模式</span><p>当前不设置登录密钥，所有访问者均可使用已保存的配置。</p></div><div><span>API Key</span><p>加密保存，界面、日志和导出结果中均不可查看。</p></div><div><span>线上主密钥</span><p>通过环境变量 JUDGE_SECRET_KEY 配置；更换后旧凭据不可解密。</p></div></div></section></div>
    {modal&&<ConfigModal item={editing} onClose={()=>setModal(false)} onSaved={load}/>}</>
}
