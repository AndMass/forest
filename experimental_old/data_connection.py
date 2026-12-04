import pandas as pd
import time
import requests

class DataConnection:
    def __init__(self):
        pass

    def read_daily_data(self, datafile):  # sourcery skip: class-extract-method
        df = pd.read_csv(datafile, index_col=False)
        df.day = pd.to_datetime(df.day)

        for col in ['open','high','low','close']:
            df[col] = df[col].astype(float)
        
        df.volume = df.volume.astype(int)
        
        return df

    def get_full_daily_data(self, symbols, apikey):
        dts = pd.DataFrame()
        k=0
        for symbol in symbols:
            if k==5:
                    time.sleep(60)
                    k = 0
            else:
                url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={apikey}&outputsize=full'
                r = requests.get(url)
                data = r.json()
                df = pd.DataFrame(data['Time Series (Daily)']).transpose()
                df['symbol'] = symbol
                dts = pd.concat(
                    [dts, df], axis=0
                )
                
                print(f'DAILY DATA FOR {symbol}: {df.shape[0]} ROWS – TOTAL DATA: {dts.shape[0]} ROWS FOR {dts.symbol.nunique()} SYMBOLS')
                k += 1
                
        dts.reset_index(inplace=True)
        dts.columns = [
            'day',
            'open',
            'high',
            'low',
            'close',
            'volume',
            'symbol'
        ]

        dts.day = pd.to_datetime(dts.day)

        for col in ['open','high','low','close']:
            dts[col] = dts[col].astype(float)
        
        dts.volume = dts.volume.astype(int)
        
        dts.sort_values(['symbol', 'day'], inplace=True)
        print("DONE!")
        return dts

    def save_daily_data(self, df, datafile):
        df.to_csv(datafile, header=True, index=False)
        print(f"DATA SAVED TO: {datafile}")
        
    
    def symbol_search(self, symbol, apikey):
        if isinstance(symbol, str):
            url = f'https://www.alphavantage.co/query?function=SYMBOL_SEARCH&keywords={symbol}&apikey={apikey}'
            r = requests.get(url)
            data = r.json()
            res =  pd.DataFrame(data['bestMatches'])
            
        elif isinstance(symbol, list):
            
            cols = [
                'symbol',
                'name',
                'type',
                'region',
                'marketOpen',
                'marketClose', 
                'timezone',
                'currency',
                'matchScore'
            ]
            res = pd.DataFrame(columns=cols)
            k = 0
            for s in symbol:
                if k==5:
                    time.sleep(60)
                    k = 0
                else:
                    url = f'https://www.alphavantage.co/query?function=SYMBOL_SEARCH&keywords={s}&apikey={apikey}'
                    r = requests.get(url)
                    data = r.json()
                    bm = pd.DataFrame(data['bestMatches'])
                    bm.columns = cols
                    res = pd.concat([res, bm.iloc[0]], axis=0)
        return res
    
    
        