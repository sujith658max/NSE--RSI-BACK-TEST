import numpy as np
import pandas as pd
from pathlib import Path

START = pd.Timestamp('2016-01-01')
END = pd.Timestamp('2025-12-31')
INITIAL = 2_000_000
ALLOCATION = 100_000
COST = .002
STOP = .08
MAX_POSITIONS = 20
# Optional files in working directory:
# membership.csv: symbol,start,end (inclusive membership dates; blank end = ongoing)
# fundamentals.csv: symbol,available_date,market_cap_crore,profit_yoy_pct
# Prices are Yahoo adjusted OHLC; volume is provider volume.

def rsi(s, n=14):
    d=s.diff(); g=d.clip(lower=0); l=-d.clip(upper=0)
    out=pd.Series(np.nan,index=s.index,dtype=float)
    if len(s)<=n: return out
    a=g.iloc[1:n+1].mean(); b=l.iloc[1:n+1].mean()
    for i in range(n,len(s)):
        if i>n: a=(a*(n-1)+g.iloc[i])/n; b=(b*(n-1)+l.iloc[i])/n
        out.iloc[i]=100-100/(1+a/b) if b>0 else (100 if a>0 else 50)
    return out

def signals(df,calendar):
    x=df.copy().sort_index(); x=x.dropna(subset=['Open','High','Low','Close','Volume'])
    x=x[~x.index.duplicated()]; x['drsi']=rsi(x.Close)
    x['sma50']=x.Close.rolling(50).mean(); x['sma200']=x.Close.rolling(200).mean()
    for freq,prefix in [('W-FRI','w'),('M','m')]:
        # Use exchange-wide final session, not calendar Friday or an individual suspended stock's last quote.
        groups=pd.Series(calendar,index=calendar).groupby(calendar.to_period(freq)).max()
        # Last observed group could be incomplete; never use it for signals.
        ends=pd.DatetimeIndex(groups.iloc[:-1].values)
        z=x.groupby(x.index.to_period(freq)).agg(close=('Close','last'),vol=('Volume','sum'))
        z['rsi']=rsi(z.close); z['prev']=z.rsi.shift(); z['volratio']=z.vol/z.vol.shift().rolling(20).mean()
        z['date']=groups.reindex(z.index).values
        z=z.set_index('date'); z=z[z.index.isin(ends)&z.index.isin(x.index)]
        x[prefix+'event']=x.index.isin(z.index)
        for col in ['rsi','prev','volratio']:
            x[prefix+col]=z[col].reindex(x.index).ffill()
    x['buy']=x.wevent & (x.wprev<=60)&(x.wrsi>60)&x.mrsi.between(50,65)&(x.mrsi>x.mprev)&x.drsi.between(50,75)&(x.Close>x.sma200)&(x.sma50>x.sma200)&(x.wvolratio>1.5)
    x['full']=(x.wevent&(x.wrsi<50)) | (x.mevent&(x.mrsi<45))
    x['half']=x.mevent&(x.mrsi>=80)
    return x

def run(prices,membership=None,fund=None):
    calendar=pd.DatetimeIndex(sorted(set().union(*(set(x.index) for x in prices.values()))))
    data={s:signals(x,calendar) for s,x in prices.items() if len(x)>200}
    sessions=calendar[(calendar>=START)&(calendar<=END)]
    cash=INITIAL; pos={}; pending={}; trades=[]; equity=[]; last={}; missed=0
    membership_groups={} if membership is None else dict(tuple(membership.groupby('symbol')))
    fund_groups={} if fund is None else dict(tuple(fund.sort_values('available_date').groupby('symbol')))
    def eligible(s,d):
        if membership is not None:
            m=membership_groups.get(s)
            if m is None or not ((m.start<=d)&(m.end.isna()|(m.end>=d))).any(): return False
        if fund is not None:
            f=fund_groups.get(s)
            if f is None: return False
            f=f[f.available_date<=d]
            if f.empty: return False
            f=f.iloc[-1]
            if (d-f.available_date).days>180 or not (f.market_cap_crore>5000 and f.profit_yoy_pct>15): return False
        return True
    def sell(s,d,px,qty,reason):
        nonlocal cash
        p=pos[s]; proceeds=qty*px*(1-COST); cash+=proceeds; p['proceeds']+=proceeds; p['qty']-=qty
        if p['qty']<=1e-8:
            trades.append(dict(symbol=s,entry_date=p['date'],exit_date=d,entry_price=p['price'],exit_price=px,initial_cost=p['cost'],proceeds=p['proceeds'],return_pct=100*(p['proceeds']/p['cost']-1),reason=reason,holding_days=(d-p['date']).days))
            del pos[s]
    for d in sessions:
        rows={s:x.loc[d] for s,x in data.items() if d in x.index}
        # Opening gap stop first, then confirmed RSI exits, then new entries.
        for s in list(pos):
            if s not in rows: continue
            p=pos[s]; o=rows[s].Open
            if o<=p['price']*(1-STOP):
                sell(s,d,o,p['qty'],'gap stop'); pending.pop(s,None)
        for s in list(pending):
            action,signal_date,rank=pending[s]
            if action=='buy' or s not in rows: continue
            pending.pop(s)
            if s not in pos: continue
            p=pos[s]; qty=p['qty'] if action=='full' else p['qty']/2
            if action=='half': p['half_done']=True
            sell(s,d,rows[s].Open,qty,'RSI '+action)
        buys=sorted([(s,v) for s,v in pending.items() if v[0]=='buy'],key=lambda a:(-a[1][2],a[0]))
        for s,(_,signal_date,rank) in buys:
            pending.pop(s)
            # Buy orders expire if no quote on next exchange session.
            if s not in rows or s in pos or len(pos)>=MAX_POSITIONS or cash<ALLOCATION: missed+=1; continue
            px=rows[s].Open; qty=ALLOCATION/(px*(1+COST)); cash-=ALLOCATION
            pos[s]=dict(qty=qty,price=px,date=d,cost=ALLOCATION,proceeds=0.,half_done=False)
        # Intraday stop: if open was above stop and low touched stop, fill at stop (no extra slippage).
        for s in list(pos):
            if s not in rows: continue
            p=pos[s]; stop=p['price']*(1-STOP)
            if rows[s].Low<=stop:
                sell(s,d,stop,p['qty'],'8% stop'); pending.pop(s,None)
        for s,r in rows.items():
            last[s]=r.Close
            if s in pos:
                if r['full']: pending[s]=('full',d,0)
                elif r['half'] and not pos[s]['half_done'] and s not in pending: pending[s]=('half',d,0)
            elif r['buy'] and eligible(s,d): pending[s]=('buy',d,r.wvolratio)
        equity.append(dict(date=d,equity=cash+sum(p['qty']*last.get(s,p['price']) for s,p in pos.items()),cash=cash,positions=len(pos)))
    e=pd.DataFrame(equity).set_index('date'); t=pd.DataFrame(trades,columns=['symbol','entry_date','exit_date','entry_price','exit_price','initial_cost','proceeds','return_pct','reason','holding_days'])
    o=pd.DataFrame([dict(symbol=s,entry_date=p['date'],entry_price=p['price'],remaining_qty=p['qty'],last_price=last.get(s,p['price']),return_pct=100*((p['proceeds']+p['qty']*last.get(s,p['price']))/p['cost']-1)) for s,p in pos.items()])
    curve=pd.concat([pd.Series([INITIAL],index=[START-pd.Timedelta(days=1)]),e.equity]); dd=curve/curve.cummax()-1
    yrs=(END-START).days/365.2425
    summary=dict(stocks_with_data=len(data),initial=INITIAL,final=e.equity.iloc[-1],CAGR_pct=100*((e.equity.iloc[-1]/INITIAL)**(1/yrs)-1),max_drawdown_pct=100*dd.min(),completed_trades=len(t),open_positions=len(o),win_rate_pct=100*(t.return_pct>0).mean() if len(t) else np.nan,avg_holding_days=t.holding_days.mean(),missed_orders=missed,universe='historical membership' if membership is not None else 'current constituent snapshot (survivorship bias)',fundamentals='point-in-time supplied' if fund is not None else 'NOT applied')
    return summary,e,t,o

def download_and_run():
    import yfinance as yf
    from io import StringIO
    import requests
    membership=None; fund=None
    if Path('membership.csv').exists():
        membership=pd.read_csv('membership.csv',parse_dates=['start','end']); symbols=sorted(membership.symbol.unique())
    else:
        urls=['https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv','https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv']
        for u in urls:
            try:
                res=requests.get(u,headers={'User-Agent':'Mozilla/5.0'},timeout=25); res.raise_for_status(); tab=pd.read_csv(StringIO(res.text)); symbols=tab['Symbol'].dropna().unique().tolist(); assert len(symbols)>450; break
            except Exception: continue
        else: raise RuntimeError('Cannot fetch Nifty 500 list. Upload membership.csv or retry later.')
    if Path('fundamentals.csv').exists(): fund=pd.read_csv('fundamentals.csv',parse_dates=['available_date'])
    prices={}; fields=['Open','High','Low','Close','Volume']; failed=[]
    for i in range(0,len(symbols),25):
        batch=symbols[i:i+25]; tickers=[s+'.NS' for s in batch]
        try:
            z=yf.download(tickers,start='2012-01-01',end='2026-01-12',auto_adjust=True,group_by='ticker',threads=True,progress=False)
            for s,ticker in zip(batch,tickers):
                try:
                    q=z[ticker] if isinstance(z.columns,pd.MultiIndex) else z
                    q=q[fields].dropna(); q.index=pd.DatetimeIndex(q.index).tz_localize(None)
                    if len(q)>200: prices[s]=q
                    else: failed.append(s)
                except Exception: failed.append(s)
        except Exception: failed.extend(batch)
        print(f'Attempted {min(i+25,len(symbols))}/{len(symbols)}; usable {len(prices)}',flush=True)
    if not prices: raise RuntimeError('No historical prices downloaded; no results generated.')
    summary,e,t,o=run(prices,membership,fund); summary['requested_symbols']=len(symbols); summary['failed_or_short_history']=len(failed)
    pd.DataFrame([summary]).to_csv('summary.csv',index=False); e.to_csv('equity.csv'); t.to_csv('trades.csv',index=False); o.to_csv('open_positions.csv',index=False); pd.DataFrame({'symbol':failed}).to_csv('missing_symbols.csv',index=False)
    print(pd.Series(summary).to_string()); return summary,e,t,o
