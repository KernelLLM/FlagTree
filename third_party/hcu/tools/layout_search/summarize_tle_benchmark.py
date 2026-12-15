#!/usr/bin/env python3
"""Produce the final report only after the complete serial matrix has finished."""
import argparse,csv,json,math,statistics
from pathlib import Path


def load(path):return json.loads(path.read_text()) if path.is_file() else {}
def geometric(values):return math.exp(statistics.mean(math.log(v) for v in values)) if values else None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    controller=load(root/'controller-finished.json');inventory=load(root/'inventory/inventory.json')
    if not controller.get('finished') or controller.get('attempted_cases')!=len(inventory.get('cases',[])):raise SystemExit('Refusing a final report: full formal matrix has not finished')
    rows=[];groups={}
    for case in inventory['cases']:
        op=case['operator'];base=root/'cases'/op/f"{case['ordinal']:03d}"
        u=load(base/'upstream/result.json');m=load(base/'modified/result.json');perf=load(base/'performance/result.json');search=load(base/'modified/search/report.json')
        prediction=load(base/'modified/search/prediction.json');times=perf.get('performance',{})
        paired=u.get('status')=='passed' and m.get('status')=='passed' and perf.get('status')=='passed' and all(k in times for k in ('upstream','modified'))
        row=dict(case,upstream_status=u.get('status','not_completed'),modified_status=m.get('status','not_completed'),performance_status=perf.get('status','not_completed'),paired_success=paired,
            selection_status=m.get('selection',{}).get('status'),selected_plan=m.get('selection',{}).get('plan_id'),
            upstream_cold_seconds=u.get('cold_prepare_seconds'),modified_cold_seconds=m.get('cold_prepare_seconds'),
            kernel_occurrences=m.get('kernel_occurrences'),candidate_plans=len(search.get('candidate_pool',{}).get('plans',[])),
            model_candidate_count=search.get('lowering',{}).get('model_candidate_count'),enumeration_complete=search.get('candidate_pool',{}).get('complete'),
            model_calls=prediction.get('calls'),model_analysis_counts=prediction.get('analysis_counts'),model_scoring_workers=prediction.get('compiler_scoring_adapter',{}).get('workers'),model_full_pool_evidence=prediction.get('full_pool_optimality_supported'),
            unjudged_layout_count=len(prediction.get('unjudged_layouts',{})),upstream_median_us=times.get('upstream',{}).get('pooled',{}).get('median_us'),
            modified_median_us=times.get('modified',{}).get('pooled',{}).get('median_us'),evidence=str(base))
        if paired:
            row['compile_time_ratio']=row['modified_cold_seconds']/row['upstream_cold_seconds']
            row['speedup']=row['upstream_median_us']/row['modified_median_us']
        rows.append(row);groups.setdefault(op,[]).append(row)
    def metrics(values):
        pairs=[r for r in values if r['paired_success']]
        return {'attempted':len(values),'paired':len(pairs),'unpaired':len(values)-len(pairs),
            'fallback_cases':sum(str(r['selection_status']).startswith('fallback') for r in values),
            'geomean_speedup':geometric([r['speedup'] for r in pairs]),
            'geomean_compile_ratio':geometric([r['compile_time_ratio'] for r in pairs]),
            'faster_cases':sum(r['speedup']>1 for r in pairs),'slower_cases':sum(r['speedup']<1 for r in pairs),
            'equal_cases':sum(r['speedup']==1 for r in pairs)}
    summary={'controller':controller,'overall':metrics(rows),'operators':{op:metrics(values) for op,values in groups.items()},
        'case_rows':rows,'timing_policy':{'cold_repetitions':1,'gpu_rounds':2,'warmups_per_round':20,'samples_per_round':50,'slow_samples_filtered':False,
        'scope':'full original TLE GPU workload, including specified common preprocessing/postprocessing',
        'candidate_timing_used_for_selection':False,'upstream_runtime':'exact original compiler binaries loaded without recompilation'}}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (root/'cases.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    fmt=lambda v:'—' if v is None else f'{v:.4f}'
    text=['# TLE layout 多候选模型：智源双编译器对比','',
        '主对比仅为原始 Triton-TLE。运行时使用两版各自编译的原始二进制；没有手工 Gluon 或候选计时选优。',
        '冷准备每 case 一次，不代表多轮编译时间统计；修改版包含候选生成、全部候选下降和模型选择。',
        '运行每版两轮，每轮 20 次预热、50 个单次 graph replay GPU-event 样本，保留全部样本。','',
        '| 算子 | 尝试 / 配对成功 | 回退 | 运行加速比几何均值 | 冷准备耗时倍数几何均值 |',
        '|---|---:|---:|---:|---:|']
    for op,m in summary['operators'].items():text.append(f"| {op} | {m['attempted']} / {m['paired']} | {m['fallback_cases']} | {fmt(m['geomean_speedup'])}× | {fmt(m['geomean_compile_ratio'])}× |")
    text+=['','运行加速比 = 原版时延 / 修改版时延；冷准备倍数 = 修改版耗时 / 原版耗时。失败或缺测不填零、不计入配对汇总。',
        '模型的并列、未判断集合和回退在 summary.json / cases.csv 单列；模型选择不等于实测全池最优保证。','',
        '逐 case：`cases.csv`；原始样本：各 case 的 `performance/result.json`；完整候选与模型证据：各 case 的 `modified/search/`。']
    unpaired=[r for r in rows if not r['paired_success']]
    if unpaired:
        text+=['','## 未形成双侧成功配对的 case','']
        for row in unpaired:text.append(f"- {row['operator']} / {row['case_id']}：原版 {row['upstream_status']}，修改版 {row['modified_status']}，计时 {row['performance_status']}；见 `{row['evidence']}`。")
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(summary['overall'],sort_keys=True))

if __name__=='__main__':main()
