"""Produce a linked descriptive appendix from frozen data, without judging results."""
import argparse, csv, json, hashlib
from pathlib import Path as P


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(b):
    r=b/'results'; frozen=load(r/'analysis_manifest.json')
    assert frozen['complete'] and all(sha(b/path)==h for path,h in frozen['outputs'].items())
    diag=load(r/'diagnostics.json')['samples']; shapefile=r/'shape_diagnostics.json'
    sh=load(shapefile); tails=load(r/'tail_check.json'); assert sh['analysis']==sha(r/'analysis_manifest.json') and tails['source']==sha(shapefile)
    auth=load(r/'independent.json'); audit=load(r/'axes_and_efps.json'); g=load(r/'generator_checks.json')
    assert auth['checks_complete'] and not auth['errors'] and audit['ledger']==sha(r/'independent.json')
    assert sh['stage']==auth['stage'] and auth['groups_checked']==27 and (sh['stage']=='formal')==(b==P('.'))
    with (r/'metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==27 and [(z['panel'],int(z['d'])) for z in rows]==[(p,d) for p in 'abcdefghi' for d in (3,6,7)]
    lines=['# 图 3 · 逐组数值附表（'+sh['stage']+'）','',
           '由已验签的指标和逐组审计结果自动排版。显示值取舍不参与判定。所有宽度和尾部统计都保留超框值。未另行拟合。',
           '', '## 喷注配对与经验分布','',
           '同一行的两项相关依次为全部有效测试对、按本组预测第 5–95 百分位筛选的配对相关。KS 是距离。W1 和误差均无量纲。负数和画框外计数有重叠，不能相加。','',
           '|格/阶|训练|测试|截尾数|r 全|r 截尾|MAE|RMSE|R²|KS|W1|负数|框外|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(*args):lines.append('|'+'|'.join(map(str,args))+'|')
    for z in rows:
        p=z['panel'];d=z['d'];n=int(z['n']); a=auth['panels'][p]['metrics'][d]
        assert all(abs(float(z[k])-a[k]) < 1e-10+1e-8*abs(a[k]) for k in a)
        row(p+'/'+d,z['n_train'],n,z['n_trim'],*(f'{float(z[k]):.7g}' for k in ['r_full','r_trim','mae','rmse','r2','ks','w1']),*(round(n*float(z[k])) for k in ['negative_rate','outside_rate']))
    lines+=['','## 峰位、宽度及尾部','', '峰位为最高箱的中心，并列全列。SD 采用总体标准差；IQR 为四分位距；P90 宽为第 95 与第 5 百分位之差，不是第 90 百分位。下/上溢以实际箱域为准，不一定与画框外数量相同。','',
            '|格/序列|峰位|SD|IQR|P90 宽|P01|中位|P99|最小|最大|下溢|上溢|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p,tab in sorted(sh['panels'].items()):
        for k in ['truth','d3','d6','d7']:
            z=tab[k];v=z['percentiles'];peak='/'.join(f'{a:.5f}' for a in z['peak_centers'])
            row(p+'/'+k,peak,*(f'{x:.6g}' for x in [z['sd'],z['iqr'],v[6]-v[2],v[1],v[4],v[7],v[0],v[8]]),z['under'],z['over'])
    lines+=['','## 数值求解与最坏误差定位','',
            '主解 GELSD 与 QR + GESVD 共用预先约定的相对截断。秩不含截距，列数不含常数。σ_min 是未截断最小值；cut 是绝对截断。Δ 是两个预测向量间最大绝对差。更多奇异值与容差见 diagnostics.json。','',
            '|格/阶|列|主秩|复核秩|σ_min|σ_max|cut|Δ|比较|','|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for z in rows:
        v=diag[z['sample']]['fits'][z['observable']+'/d'+z['d']]
        row(z['panel']+'/'+z['d'],v['p'],v['rank'],v['reference_rank'],*(f'{v[k]:.5g}' for k in ['s_min','s_max','cutoff','max_abs_delta']),v['crosscheck'])
    lines+=['','最坏按绝对残差取，不删行。单条和尾部份额的分母是全部有效行的残差平方和，尾部指绝对残差严格大于其第 99 百分位。越界列为该最坏喷注超出相应训练集单列最小—最大值的列数。零越界不能排除联合空间外推。','',
            '|格/阶|最坏 ID|m (GeV)|τ₁|真值|预测|绝对误差 P99|单条份额|尾部份额|越界列|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for z in rows:
        p=z['panel'];d=z['d'];v=tails['samples'][z['sample']][p]['d'+d]; e=sh['panels'][p]['d'+d]['max_error_event'];assert str(e['id'])==v['worst_id']
        row(p+'/'+d,v['worst_id'],*(f'{e[k]:.6g}' for k in ['mass','t1','truth','prediction']),format(v['abs_error_q50_q95_q99'][-1],'.5g'),format(v['sse_worst_jet_fraction'],'.3%'),format(v['sse_above_p99_abs_error_fraction'],'.3%'),v['univariate_train_ranges_exceeded'])
    lines+=['','## 从原始末态到模型的抽查','',
            '以下为留出样本的各自最大绝对误差。轴取最佳排列的最大 ΔR；质量采用二体式，τ 为独立聚类后最近轴距离，低阶为独立图公式，千列由库在重聚类事例上重算。末列使用重算千列，而非读取主计算特征来作预测。','',
            '|样本|抽查|质量 GeV|τ₁|τ₂|轴|低阶|千列|三种阶数预测的最大差|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in ('qcd','w','top'):
        rec=auth['samples'][s];raw=[x for x in rec['raw'] if x['partition']=='test'];events=audit['samples'][s]
        assert [x['id'] for x in raw]==[x['id'] for x in events] and len(raw)==(30 if sh['stage']=='formal' else 5)
        errors=[max(x['abs_error'][k] for x in raw) for k in ('mass','tau1','tau2')]
        errors.extend([max(max(x['max_axis_dr']) for x in events),max(x['low_efp_max_abs'] for x in raw),max(x['max_feature_abs'] for x in events),max(y['max_abs'] for x in events for y in x['prediction'].values())])
        row(s,len(events),*(f'{x:.5g}' for x in errors))
    lines+=['','## 生成上界与分母尺度','', '表内是全部入选喷注的 S/pT_vec 分位数及两种质量定义的边际中位数，未换真值训练。上界调整次数来自各片完整日志，可能多次出现在同一片。分组只作描述，不能归因。','',
            '|样本|p50|p95|最大|m/S 中位|m/pT_vec 中位|调整次数|片数（调整/全部）|最大因子|', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in ('qcd','w','top'):
        a=g[s];adj=a['descriptive_by_maximum'].get('maximum_increased',{}).get('shards',0)
        row(s,*(f'{x:.7g}' for x in [a['S_over_pt'][2],a['S_over_pt'][3],a['S_over_pt'][-1],a['mass_S'][2],a['mass_vector'][2]]),a['max_increases'],str(adj)+'/'+str(a['logs']),max(a['factors_as_printed'],default='—'))
    lines+=['','## 复核输入摘要','']
    for path in [r/f for f in ['metrics.csv','histograms.json','diagnostics.json','independent.json','generator_checks.json','axes_and_efps.json','shape_diagnostics.json','tail_check.json']]:lines.append('- '+sha(path)+'  '+path.name)
    out=b/'reports/逐组数值附表.md';out.parent.mkdir(exist_ok=True);data=('\n'.join(lines)+'\n').encode('utf8')
    if out.exists():assert out.read_bytes()==data
    else:
        with out.open('xb') as f:f.write(data)
    print(out,len(lines),sha(out))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',required=True,type=P);main(ap.parse_args().base)
