"""Group the packed mach factors by the data they are built from (runs locally: reads <mach store>/factors/catalog.csv).

  daily  daily bars only (OHLC, amount, turnover, market cap, limit flags, index / industry membership) = data the model
         already sees as input
  intra  intraday market data (15s snapshots, 1-min / 5-min bars, high-frequency realised moments) = same market data at a
         finer grain; the daily members do not see it, the intraday members see 5-min bars + 15s order flow
  ext    anything that also uses non-market data: financial statements and announcement dates, valuation (PE / PB / dividend),
         analysts, money flow by order size, margin, northbound holdings, listing age, company location
Rules: mach category (fundamental / alt -> ext, intraday / orderbook -> intra, daily -> daily), then a keyword match on the
factor name for daily ones that use non-market data (ext), plus the manual overrides below.
usage: python hybrid/factor_groups.py NAMES_JSON OUT_DIR  -> OUT_DIR/factor_groups.csv, keep_{daily,intra,ext,mkt}.txt (mkt = daily + intra)
"""
import json, os, re, sys
from pathlib import Path
import pandas as pd

CAT = Path(os.environ.get('MFTG_MACH', '/home/ivenwu/projects/data/mach')) / 'factors' / 'catalog.csv'
EXT = (r'income|balance|cash_|报表|公告|财务|fundament|分析师|研报|analyst|hk_hold|北向|margin|两融|moneyflow|资金流|龙虎|'
       r'top_list|股东|holder|基金|fund|办公地|省份|概念|新闻|舆情|事件持有|估值|\bbp\b|roe|营收|盈利|分红|股息|限售|解禁|回购|'
       r'增持|质押|机构|调研|业绩|预告|快报|一致预期|评级|dividend|forecast|express|share_float|repurchase|pledge|report')
INTRA = r'snap|1m|5m|5min|分钟|15s|日内|minute|intraday|features/v1|_hf|realized'
OVERRIDE = {
    'mv': 'daily', 'float_mv': 'daily', 'ln_float_mv': 'daily',              # market cap: in the daily input
    'lowturn_lowpb_rank': 'ext', 'qmj_quality': 'ext', 'fir_implied': 'ext', 'dv_vol_rank': 'ext', 'cal_list_age': 'ext',
}


def group(r):
    if r.slug in OVERRIDE: return OVERRIDE[r.slug]
    if r.category in ('fundamental', 'alt'): return 'ext'
    if r.category in ('intraday', 'orderbook'): return 'intra'
    s = f'{r.slug} {r["name"]}'.lower()
    if re.search(EXT, s): return 'ext'
    if re.search(INTRA, s): return 'intra'
    return 'daily'


if __name__ == '__main__':
    names, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    c = pd.read_csv(CAT)
    m = pd.DataFrame({'key': names}).merge(c[['key', 'slug', 'name', 'category']], on='key', how='left')
    assert m.slug.notna().all(), m[m.slug.isna()].key.tolist()
    m['grp'] = m.apply(group, axis=1)
    m.to_csv(out / 'factor_groups.csv', index=False)
    for g, sel in [('daily', ['daily']), ('intra', ['intra']), ('ext', ['ext']), ('mkt', ['daily', 'intra'])]:
        (out / f'keep_{g}.txt').write_text('\n'.join(m[m.grp.isin(sel)].key) + '\n')
    print(m.grp.value_counts().to_string())
