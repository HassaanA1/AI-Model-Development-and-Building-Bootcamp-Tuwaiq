"""Customer-level feature engineering. All transactions used as predictors precede October 2026."""
from pathlib import Path
import numpy as np
import pandas as pd
CUTOFF = pd.Timestamp('2026-10-01')
END = pd.Timestamp('2026-11-01')

def parse_dates(s):
    out = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')
    for fmt, pat in [('%Y-%m-%d',r'\d{4}-\d{2}-\d{2}'),('%Y/%m/%d',r'\d{4}/\d{2}/\d{2}'),('%d/%m/%Y',r'\d{2}/\d{2}/\d{4}')]:
        m=s.str.fullmatch(pat,na=False); out.loc[m]=pd.to_datetime(s.loc[m],format=fmt,errors='coerce')
    return out

def build(data_dir):
    p=pd.read_csv(Path(data_dir)/'customer_profiles.csv'); t=pd.read_csv(Path(data_dir)/'customer_transactions.csv')
    audit={'raw_profiles':len(p),'raw_transactions':len(t),'exact_duplicate_rows':int(t.duplicated().sum())}
    t=t.drop_duplicates().copy(); conflicts=t.transaction_id.duplicated(False); audit['conflicting_transaction_ids']=int(t.loc[conflicts,'transaction_id'].nunique()); audit['conflicting_rows_excluded']=int(conflicts.sum()); t=t.loc[~conflicts].copy()
    t['order_date']=parse_dates(t.order_date); audit['missing_or_invalid_date']=int(t.order_date.isna().sum()); t=t.dropna(subset=['order_date']).copy()
    for c in ['order_status','sales_channel','product_category','payment_method','promo_code']:
        t[c]=t[c].str.strip().str.lower().fillna('unknown')
    bad=(t.quantity<=0)|(t.item_subtotal_sar<0)|(t.discount_sar<0)|(t.shipping_fee_sar<0)|(t.refund_amount_sar<0)|(t.discount_sar>t.item_subtotal_sar)
    audit['invalid_financial_or_quantity_rows']=int(bad.sum()); t=t.loc[~bad].copy()
    # A returned order may have a full refund; a negative residual is floored to zero by definition.
    raw=t.item_subtotal_sar-t.discount_sar+t.shipping_fee_sar-t.refund_amount_sar
    audit['negative_non_cancelled_net_floored']=int(((raw<0)&(t.order_status!='cancelled')).sum())
    t['net']=np.where(t.order_status.eq('cancelled'),0,raw.clip(lower=0)); audit['clean_transactions']=len(t)
    h=t[t.order_date<CUTOFF].copy(); o=t[t.order_date.ge(CUTOFF)&t.order_date.lt(END)].copy()
    audit['historical_transactions']=len(h); audit['october_transactions']=len(o); audit['historical_subtotal_gt_5000']=int((h.item_subtotal_sar>5000).sum())
    ix=pd.Index(p.customer_id,name='customer_id'); X=pd.DataFrame(index=ix)
    p=p.set_index('customer_id').reindex(ix); since=parse_dates(p.customer_since)
    X['tenure_days']=(CUTOFF-since).dt.days.where(since<CUTOFF)
    # Profile snapshot date is unknown. Exclude mutable demographics, loyalty, marketing and engagement.
    g=h.groupby('customer_id'); paid=h[(h.order_status!='cancelled')&(h.net>0)].copy(); pg=paid.groupby('customer_id')
    X['order_count']=g.size().reindex(ix,fill_value=0)
    X['median_net_order']=pg.net.median()
    X['recency_days']=(CUTOFF-pg.order_date.max()).dt.days.reindex(ix).fillna(123)
    X['active_months']=pg.order_date.agg(lambda z:z.dt.to_period('M').nunique()).reindex(ix,fill_value=0)
    X['mean_quantity']=pg.quantity.mean()
    X['discount_rate']=g.discount_sar.sum()/g.item_subtotal_sar.sum().replace(0,np.nan)
    for col,mask in [('return_rate',h.order_status.eq('returned')),('cancel_rate',h.order_status.eq('cancelled')),('promo_rate',~h.promo_code.isin(['none','unknown'])),('app_share',h.sales_channel.eq('app')),('electronics_share',h.product_category.eq('electronics')),('bnpl_share',h.payment_method.eq('buy now pay later'))]:
        X[col]=mask.groupby(h.customer_id).mean()
    X['category_diversity']=pg.product_category.agg(lambda s:s[s!='unknown'].nunique()).reindex(ix,fill_value=0)
    monthly=paid.assign(month=paid.order_date.dt.month).pivot_table(index='customer_id',columns='month',values='net',aggfunc='sum',fill_value=0).reindex(index=ix,columns=[6,7,8,9],fill_value=0).fillna(0)
    X['recent_spend_change']=np.log1p(monthly[[8,9]].sum(axis=1))-np.log1p(monthly[[6,7]].sum(axis=1))
    X['monthly_spend_cv']=monthly.std(axis=1,ddof=0)/monthly.mean(axis=1).replace(0,np.nan)
    y=o.groupby('customer_id').net.sum().reindex(ix,fill_value=0).round(2).rename('october_spend')
    assert not X.index.has_duplicates and len(X)==len(y) and h.order_date.max()<CUTOFF
    audit['customers']=len(X); audit['positive_class']=int((y>250).sum()); audit['zero_october_spend']=int((y==0).sum()); audit['candidate_features']=X.shape[1]
    return X,y,audit
