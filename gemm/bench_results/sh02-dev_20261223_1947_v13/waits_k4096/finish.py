from pathlib import Path
import csv
s=Path('timeline.html.in').read_text()
s=s.replace('选举线程 在','选举线程在').replace('同一次调用，同一 CTA。','B300 · 单次调用，CTA 0 的 7 个输出块，共 2,456 个事件。').replace('空白是未覆盖区间。','空白为未打点区间，含记录开销。')
s=s.replace('<button id="plus">','<button id="detail">稳态 12 个 K tile</button><button id="tail">收尾</button><button id="plus">')
s=s.replace('window.onresize=draw;', '''$("detail").onclick=()=>{
 const a=lanes[1].filter(e=>e.event==="wait_full"&&e.task===148);
 selected=null;$("task").value="148";view(a[18].start_cycle,a[30].start_cycle-a[18].start_cycle);
 $("event").textContent="Task 148 · W5 的 K tile 18–29，覆盖两次 SMEM 六级轮转。单击查看槽位和 phase。";
};
$("tail").onclick=()=>{selected=null;$("task").value="";view(max-6600,6600);$("event").textContent="最后 6,600 个 cycles · 观察 TMEM 读取、写回和退出同步。"};
window.onresize=draw;''')
rows=list(csv.DictReader(open('summary.csv')))
sec='<section><b>各 Warp 等待最多的阶段　·　独立采集，148 个 CTA × 5 轮</b><p>每个 Warp 以自身起止区间为分母，按累计周期计算。逐事件时间轴开销较大，两次采集的占比会有差异。</p>'
for w in (4,5,0,1,2,3):
 rr=[r for r in rows if int(r['warp'])==w]
 r=rr[0]; p=float(r['pct'])
 role=['Epilogue']*4+['TMA','MMA']
 label=['等待 MMA 写好 TMEM']*4+['等待 MMA 释放 SMEM','等待 TMA 填好 SMEM']
 sec+=f"""<div class="r"><b>W{w}　{role[w]}</b><code>{r['event']}</code><div class="bar"><div style="width:{p:.4f}%;height:100%;background:#df9b28"></div></div><b>{p:.2f}%</b><span>{float(r['mean_cycles']):,.0f} 周期</span><span>{label[w]}</span></div>"""
sec+='''<p>W5 等待 Epilogue 释放 TMEM 占 0.47%。W0 等待 TMA 读完写回源数据占 6.28%。等待区间含指令和读钟成本。<br>历史原版 89.888 µs，轻量统计版 91.732 µs，逐事件版 109.587 µs。原版与此次分配的卡不同。</p></section>'''
s=s.replace('<section>\n<nav><b>逐事件记录',sec+'\n<section>\n<nav><b>逐事件记录')
s=s.replace('</style>','''.r{display:grid;align-items:center;grid-template-columns:112px 134px 1fr 64px 119px 180px;gap:10px;padding:5px 0;font-size:13px}.bar{background:#eef3f6;height:12px;border-radius:4px;overflow:hidden}
@media(max-width:920px){.r{grid-template-columns:99px 128px 1fr 55px}.r span{display:none}}
@media(max-width:500px){.r{grid-template-columns:90px 1fr 55px}.r code{display:none}}
</style>''')
Path('timeline.html.in').write_text(s)
p=Path('render.py')
s=p.read_text().replace('Generate a v12 tracing copy. Only the explicit \'capture\' action invokes CUDA.', 'Validate the v13 P6 timeline and render the offline viewer.')
s=s.replace('    return str(origin), rows','''    for r in rows:
        task=r['task']//148
        if r['smem_stage']>=0:
            index=task*64+r['k_tile']
            assert r['smem_stage']==index%6
            if r['phase']>=0:
                assert r['phase']==(index//6%2) ^ int(r['warp']==4)
        if r['tmem_stage']>=0:
            assert r['tmem_stage']==task%2
            if r['event'] in ['wait_tmem_empty','wait_tmem_full']:
                assert r['phase']==(task//2%2) ^ int(r['warp']==5)
    return str(origin), rows''')
p.write_text(s)
