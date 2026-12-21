#!/usr/bin/env python3
"""Build a self-contained interactive research overview from frozen statistics."""

import argparse
import json
from pathlib import Path

import pandas as pd

NAMES = {
    "baseline_ma48": "MA48 基线",
    "hard_stop_ma48": "固定止损＋MA48",
    "hard_stop_be15": "加 1.5R 后保本",
    "hard_stop_stagnation": "加 24h 停滞",
    "structure_invalidity": "结构失效 MA144",
    "time_exit": "加 72h 上限",
}


def chart(args):
    study = json.loads((args.study / "results.json").read_text())
    trades = pd.read_csv(args.study / "trades.csv")
    series = []
    for policy, label in NAMES.items():
        for side in ("B", "S"):
            values = study["policies"][policy]["sides"][side]
            arms = [("rule", values["stage1"]["rule"])]
            if policy == "hard_stop_ma48":
                arms.append(("model", values["stage2"]["model"]))
            for arm, stats in arms:
                if stats is None:
                    continue
                benchmark = stats.get("random_benchmark", stats.get("random_controls", {}))
                rows = trades.loc[trades.policy.eq(policy) & trades.side.eq(side) & trades.in_validation]
                if arm == "model":
                    rows = rows.loc[rows.model_selected]
                record = {"side": side, "label": label + (" · 回归筛选" if arm == "model" else ""),
                              "alerts": stats["alerts"], "model": arm == "model", "mean": stats["mean_net_return"],
                              "excess": benchmark.get("random_excess"), "pf": stats["profit_factor"],
                              "r": stats["mean_r_multiple"], "intervals": stats["bootstrap"],
                              "values": rows.r_return.dropna().tolist()}
                series.append(record)
    html = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{font-family:var(--font-sans,system-ui,sans-serif);color:var(--foreground,#20242c);font-size:14px;--line:var(--border,#d4d8df);--subtle:var(--muted-foreground,#657083);--positive:var(--chart-1,#3177bd);--negative:var(--chart-2,#bb5e37)}
html,body{margin:0;background:transparent}*{box-sizing:border-box}p{line-height:1.6;margin:8px 0}button,select{font:inherit;color:inherit;background:var(--secondary,transparent);border:1px solid var(--line);border-radius:6px;padding:7px 10px;cursor:pointer}button.active{outline:2px solid var(--primary,#3177bd);outline-offset:-2px}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}svg{width:100%;display:block;height:390px}.note{color:var(--subtle);font-size:12px}h3{font-size:15px;margin:16px 0 4px}.table{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:9px 6px;text-align:right}td:first-child,th:first-child{text-align:left}th{color:var(--subtle);font-weight:500}.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--subtle);font-size:12px}.badge{font-size:12px;border:1px solid var(--line);padding:3px 6px;border-radius:4px;display:inline-block}.rows{display:grid;gap:12px}.rchart{height:170px}text{fill:var(--foreground,#20242c);font-family:inherit}.source{margin:14px 0 4px;border-top:1px solid var(--line);padding-top:8px}
</style></head><body>
<div class="badge">2023–2026 逐季探索性筛选</div>
<p>扣手续费及模拟滑点，未扣资金费。区间以整季度重采样，保留零提醒季度，尚未做多重比较校正。</p>
<div class="controls"><button id="B" class="active" onclick="changeSide('B')">B 多头</button><button id="S" onclick="changeSide('S')">S 空头</button><select id="metric" onchange="render()"><option value="mean">每笔名义收益均值</option><option value="excess">相对匹配随机超额</option></select></div>
<svg id="bars" role="img" aria-label="规则与模型比较及百分之九十五区间" viewBox="0 0 690 390"></svg>
<p class="note">线段为 95% 季度分块区间。将鼠标放在条形上可查看笔数和数值。随机对照匹配方向、季度、可观察阶段和趋势年龄。</p>
<div class="table"><table><thead><tr><th>退出与过滤</th><th>提醒</th><th>均值</th><th>随机超额</th><th>盈亏因子</th><th>实际 R 均值</th></tr></thead><tbody id="table"></tbody></table></div>
<p class="note">未结算组的盈亏因子与 R 仅描述已经结算的持仓。</p>
<h3>主候选的逐笔 R 分布</h3><div class="legend"><span>规则直接触发</span><span>每笔 R 始终使用入场初始风险</span></div>
<svg id="hist" class="rchart" role="img" aria-label="主候选实际R收益分布" viewBox="0 0 690 170"></svg>
<p class="note">有硬止损仍可能亏损超过 −1R，手续费、滑点和跳空都会增加实际亏损。MA48 基线只用同一风险距离归一化，损失没有被该距离限制。</p>
<p class="source note">初始拟合为 2022 年，截止线为 UTC 2026-12-20 16:00，最后 14 天只跟踪已有持仓。全部历史已被多轮查看，当前图表不构成新的独立封存验收或启用建议。</p>
<script>const DATA=__DATA__;let side='B';const NS='http://www.w3.org/2000/svg';
function el(name,attrs,text){const v=document.createElementNS(NS,name);for(const[k,a]of Object.entries(attrs||{}))v.setAttribute(k,a);if(text!==undefined)v.textContent=text;return v}
function text(svg,x,y,str,size=12,anchor='start'){svg.append(el('text',{x,y,'font-size':size,'text-anchor':anchor},str))}
function pct(v){return v===null||v===undefined?'—':(v>=0?'+':'')+(v*100).toFixed(3)+'%'}function num(v){return v===null||v===undefined?'—':v.toFixed(2)}
function changeSide(s){side=s;document.getElementById('B').classList.toggle('active',s==='B');document.getElementById('S').classList.toggle('active',s==='S');render()}
function render(){const rows=DATA.filter(r=>r.side===side);const metric=document.getElementById('metric').value;const key=metric==='mean'?'net_return_interval_95':'random_excess_interval_95';const vals=rows.flatMap(r=>[r[metric]||0,...(r.intervals[key]||[])]);let lo=Math.min(0,...vals)*100,hi=Math.max(0,...vals)*100;const gap=(hi-lo||1)*.1;lo-=gap;hi+=gap;const svg=document.getElementById('bars');const W=Math.max(300,svg.clientWidth||690),left=W<520?145:205;svg.setAttribute('viewBox','0 0 '+W+' 390');const x=v=>left+(v-lo)/(hi-lo)*(W-left-25);svg.replaceChildren();
for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4;svg.append(el('line',{x1:x(v),x2:x(v),y1:15,y2:345,stroke:'var(--line)'}));text(svg,x(v),370,v.toFixed(1)+(metric==='mean'?'%':'pp'),11,'middle')}
svg.append(el('line',{x1:x(0),x2:x(0),y1:15,y2:345,stroke:'var(--foreground,#20242c)',opacity:.6}));rows.forEach((r,i)=>{const y=36+i*43;const v=r[metric];const label=W<520?r.label.replace('固定止损＋MA48 · 回归筛选','止损＋MA48 · 回归').replace('固定止损＋MA48','止损＋MA48').replace('结构失效 MA144','结构 MA144'):r.label;text(svg,left-10,y+4,label,11,'end');if(v===null||v===undefined){text(svg,left+8,y+4,'未结算或匹配不足',10);return}let xx=x(v*100);let rect=el('rect',{x:Math.min(x(0),xx),y:y-9,width:Math.max(1,Math.abs(xx-x(0))),height:18,fill:r.model?'var(--negative)':'var(--positive)',rx:2});rect.append(el('title',{},r.label+'\n提醒 '+r.alerts+'\n'+pct(v)));svg.append(rect);const ci=r.intervals[key];if(ci){svg.append(el('line',{x1:x(ci[0]*100),x2:x(ci[1]*100),y1:y,y2:y,stroke:'var(--foreground,#20242c)','stroke-width':1.5}));for(const q of ci)svg.append(el('line',{x1:x(q*100),x2:x(q*100),y1:y-5,y2:y+5,stroke:'var(--foreground,#20242c)'}))}});
document.getElementById('table').innerHTML=rows.map(r=>'<tr><td>'+r.label+'</td><td>'+r.alerts+'</td><td>'+pct(r.mean)+'</td><td>'+pct(r.excess).replace('%',' pp')+'</td><td>'+num(r.pf)+'</td><td>'+num(r.r)+'</td></tr>').join('');
const h=document.getElementById('hist');h.replaceChildren();const HW=Math.max(300,h.clientWidth||690),bw=(HW-24)/6;h.setAttribute('viewBox','0 0 '+HW+' 170');const primary=rows.find(r=>r.label==='固定止损＋MA48');const values=primary?primary.values:[];const breaks=[-Infinity,-2,-1,0,1,3,Infinity],labels=['≤ −2R','−2 至 −1','−1 至 0','0 至 1','1 至 3','> 3R'];const bins=labels.map((_,i)=>values.filter(v=>v>breaks[i]&&v<=breaks[i+1]).length);const max=Math.max(1,...bins);bins.forEach((n,i)=>{let x=12+i*bw+bw*.15,bh=n/max*110;h.append(el('rect',{x,y:130-bh,width:bw*.7,height:bh,rx:2,fill:i<3?'var(--negative)':'var(--positive)'}));text(h,x+bw*.35,122-bh,n+'',12,'middle');text(h,x+bw*.35,154,labels[i],HW<520?9:11,'middle')})}
window.addEventListener('resize',render);render();</script></body></html>'''
    html = html.replace("__DATA__", json.dumps(series, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"))
    args.output.write_text(html, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    chart(parser.parse_args())
